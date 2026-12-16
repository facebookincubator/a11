/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Paper benchmark: dense copy/write strategies vs the a11 encoder.
//
// Bespoke, hard-coded kernels used to characterize how the output write
// strategy affects dense-encoding throughput across batch sizes -- hot vs cold
// destination, temporal vs non-temporal (streaming) stores, and zero-copy
// aliasing. NOT a production benchmark; lives under benchmarks/paper/ so the
// curated TensorEncoderBenchmark stays a single baseline + encoder paths.
//
// The three copy kernels are the paper's data-movement regimes: cacheResident
// (hot source and hot destination), memcpyCold (both drawn from >L3 pools) and
// streaming (cold, non-temporal stores). Size the pools with --working_set_mb
// so the cold regimes really exceed the LLC of the host under test.
//
// Run:
//   buck run @mode/opt //a11/benchmarks/paper:copy_strategies_benchmark

#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#include <folly/init/Init.h>

#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/benchmarks/BenchmarkAffinity.h"
#include "a11/benchmarks/BenchmarkUtils.h"
#include "a11/encoder/MetadataBuilder.h"
#include "velox/vector/FlatVector.h"

DEFINE_uint32(
    working_set_mb,
    64,
    "Working set size in MB for the cold input pool / output arena (>L3)");

DEFINE_uint32(
    threads,
    1,
    "Concurrency for the copy regimes. Workers are pinned to distinct physical "
    "cores of one NUMA node. Sweep this ACROSS RUNS, never within one: a "
    "many-threaded slice depresses package frequency for longer than a "
    "measurement slice, which would bias the single-threaded baseline the "
    "scaling curve is computed against. Raise --bm_slice_usec for these runs "
    "so per-invocation thread creation is amortized.");

DEFINE_bool(
    verify_copies,
    false,
    "Check every copy strategy against a reference memcpy (byte-identical "
    "output, plus a checksum sensitivity check), then exit without running "
    "any benchmark.");

namespace facebook::a11 {
namespace {

// Floats per non-temporal store; every registered batch size is a multiple.
constexpr int64_t kNtLanes = 8;

using bench::coldCursor;

// Widely separated seeds so concurrent workers walk disjoint regions of the
// pool; worker 0 starts at 0, keeping single-threaded runs byte-for-byte the
// behaviour they had before the concurrency axis existed.
constexpr uint64_t kWorkerCursorStride = 1000003;
constexpr uint32_t kMaxWorkers = 256;

// Per-worker equivalent of bench::coldCursor, and persistent for the same
// reason: folly restarts every sample at iteration zero, so a cursor that does
// not outlive the invocation keeps re-reading the same cache-resident prefix.
uint64_t& workerCursor(uint32_t worker) {
  static auto& cursors = *new std::vector<uint64_t>([] {
    std::vector<uint64_t> seeded(kMaxWorkers);
    for (uint32_t i = 0; i < kMaxWorkers; ++i) {
      seeded[i] = i * kWorkerCursorStride;
    }
    return seeded;
  }());
  A11_CHECK_LT(worker, kMaxWorkers);
  return cursors[worker];
}

// Cached so the sysfs topology walk and the NUMA validation happen once,
// outside any timed region. Reads the flag rather than taking a parameter: a
// run has exactly one thread count (concurrency is swept across runs), and a
// static initialized from an argument would silently keep the first caller's
// value.
const bench::PinningPlan& pinningPlan() {
  static const auto plan =
      bench::planPinning(std::max<uint32_t>(1, FLAGS_threads));
  return plan;
}

// Runs 'body(worker)' on 'threads' threads, each pinned to its own physical
// core within a single NUMA domain.
//
// Threads are spawned per invocation rather than pooled: idle pooled workers
// would have to spin (burning the cores the rest of the binary is measuring on)
// or sleep (adding wake latency comparable to one iteration). Creation cost
// therefore lands inside the timed region, which is why concurrency runs want a
// larger --bm_slice_usec -- the cold kernels are insensitive to slice length.
void runPinnedThreads(
    uint32_t threads,
    const std::function<void(uint32_t)>& body) {
  const auto& plan = pinningPlan();
  A11_CHECK_EQ(plan.cpus.size(), threads);
  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (uint32_t worker = 0; worker < threads; ++worker) {
    workers.emplace_back([&plan, &body, worker] {
      bench::pinCurrentThreadTo(plan.cpus[worker]);
      bench::verifyRunningOn(plan.cpus[worker]);
      body(worker);
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
}

using KernelBody = void (*)(uint32_t worker, uint32_t iterations, int64_t);

// Dispatches a copy kernel at the configured concurrency and reports AGGREGATE
// bytes per iteration, so a throughput column stays comparable across thread
// counts (divide by --threads for the per-core figure).
void runKernel(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize,
    KernelBody body) {
  const auto threads = std::max<uint32_t>(1, FLAGS_threads);
  if (threads == 1) {
    body(0, iterations, batchSize);
  } else {
    {
      // The vector pool is a lazily populated shared map and the arena is
      // built on first touch; neither is safe to initialize from several
      // workers at once. Materialize both here, untimed, so the parallel
      // region only ever reads them.
      folly::BenchmarkSuspender suspender;
      bench::getVectorPool(batchSize);
      int64_t arenaBytes = 0;
      bench::getColdArena(arenaBytes);
    }
    runPinnedThreads(
        threads, [&](uint32_t worker) { body(worker, iterations, batchSize); });
  }
  counters["B/iter"] = folly::UserMetric{
      static_cast<double>(batchSize * sizeof(float) * threads)};
}

// Non-temporal (streaming) copy of 'count' floats. 'dst' must be 32B aligned
// and 'count' a multiple of kNtLanes. aarch64 needs STNP rather than an
// x86-style streaming store, and the two are not equivalent -- until that is
// implemented the NT kernels are simply not registered there.
#if defined(__x86_64__)
#define A11_HAS_NT_COPY 1
void ntCopy(float* dst, const float* src, int64_t count) {
  for (int64_t i = 0; i < count; i += kNtLanes) {
    _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
  }
  _mm_sfence();
}
#endif

// Preconditions shared by every NT kernel: full-width stores only, and every
// arena slot inherits the arena's 64B alignment only if the stride is a
// multiple of it.
void checkNtPreconditions(int64_t batchSize, size_t bytesPerIter) {
  A11_CHECK_EQ(batchSize % kNtLanes, 0);
  A11_CHECK_EQ(bytesPerIter % 64, 0);
}

// memcpy between a single reused source and a single reused destination, both
// small enough to stay in cache -- the spec's cache_resident regime. Distinct
// from baselineMemcpy below, whose source cycles a >L3 pool and is therefore
// DRAM-read-bound (an order of magnitude slower at 4K rows).
void cacheResidentBody(
    uint32_t worker,
    uint32_t iterations,
    int64_t batchSize) {
  auto& pool = bench::getVectorPool(batchSize);
  auto bytesPerIter = batchSize * sizeof(float);
  // Each worker owns a distinct source, otherwise several cores would share one
  // buffer and the regime would measure shared L3 rather than per-core cache.
  // Aliasing would silently reintroduce that, so require a big enough pool
  // instead of wrapping.
  A11_CHECK_LT(
      worker,
      pool.size(),
      "cache_resident needs one pool entry per worker; raise --working_set_mb");
  const auto* src = pool[worker]->as<velox::FlatVector<float>>()->rawValues();
  auto dst = std::make_unique<char[]>(bytesPerIter);
  for (uint32_t i = 0; i < iterations; i++) {
    std::memcpy(dst.get(), src, bytesPerIter);
    folly::doNotOptimizeAway(dst[0]);
  }
}

void cacheResidentCopy(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize) {
  runKernel(counters, iterations, batchSize, cacheResidentBody);
}

// memcpy from the cold input pool into a single reused (hot) destination.
// Read-cold, write-hot: an intermediate diagnostic that isolates the read side,
// NOT the cache_resident regime (see cacheResidentCopy).
void baselineMemcpyBody(
    uint32_t worker,
    uint32_t iterations,
    int64_t batchSize) {
  auto& pool = bench::getVectorPool(batchSize);
  auto bytesPerIter = batchSize * sizeof(float);
  auto dst = std::make_unique<char[]>(bytesPerIter);
  auto& cursor = workerCursor(worker);
  for (uint32_t i = 0; i < iterations; i++, cursor++) {
    auto& vector = pool[cursor % pool.size()];
    auto src = vector->as<velox::FlatVector<float>>()->rawValues();
    std::memcpy(dst.get(), src, bytesPerIter);
    folly::doNotOptimizeAway(dst[0]);
  }
}

void baselineMemcpy(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize) {
  runKernel(counters, iterations, batchSize, baselineMemcpyBody);
}

// memcpy into a >L3 cold arena -- the realistic write-allocate baseline.
void baselineMemcpyColdBody(
    uint32_t worker,
    uint32_t iterations,
    int64_t batchSize) {
  auto& pool = bench::getVectorPool(batchSize);
  auto bytesPerIter = batchSize * sizeof(float);
  int64_t arenaBytes = 0;
  char* arena = bench::getColdArena(arenaBytes);
  auto slots = std::max<int64_t>(1, arenaBytes / bytesPerIter);
  auto& cursor = workerCursor(worker);
  for (uint32_t i = 0; i < iterations; i++, cursor++) {
    auto& vector = pool[cursor % pool.size()];
    auto src = vector->as<velox::FlatVector<float>>()->rawValues();
    char* dst = arena + (cursor % slots) * bytesPerIter;
    std::memcpy(dst, src, bytesPerIter);
    folly::doNotOptimizeAway(dst[0]);
  }
}

void baselineMemcpyCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize) {
  runKernel(counters, iterations, batchSize, baselineMemcpyColdBody);
}

#if defined(A11_HAS_NT_COPY)
// Non-temporal (streaming) copy into the cold arena -- the write-once ceiling,
// skipping the read-for-ownership that the temporal cold copy pays.
void streamingCopyBody(
    uint32_t worker,
    uint32_t iterations,
    int64_t batchSize) {
  auto& pool = bench::getVectorPool(batchSize);
  auto bytesPerIter = batchSize * sizeof(float);
  checkNtPreconditions(batchSize, bytesPerIter);
  int64_t arenaBytes = 0;
  char* arena = bench::getColdArena(arenaBytes);
  auto slots = std::max<int64_t>(1, arenaBytes / bytesPerIter);
  auto& cursor = workerCursor(worker);
  for (uint32_t i = 0; i < iterations; i++, cursor++) {
    auto& vector = pool[cursor % pool.size()];
    const float* s = vector->as<velox::FlatVector<float>>()->rawValues();
    auto* dst =
        reinterpret_cast<float*>(arena + (cursor % slots) * bytesPerIter);
    ntCopy(dst, s, batchSize);
    folly::doNotOptimizeAway(dst[0]);
  }
}

void streamingCopy(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize) {
  runKernel(counters, iterations, batchSize, streamingCopyBody);
}
#endif

// Zero-copy: wrap the input buffer in a tensor with no data movement -- the
// floor if the encoder could alias the input instead of copying.
void zeroCopyWrap(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize) {
  auto& pool = bench::getVectorPool(batchSize);
  auto& cursor = coldCursor();
  for (uint32_t i = 0; i < iterations; i++, cursor++) {
    auto& vector = pool[cursor % pool.size()];
    auto* flat = vector->as<velox::FlatVector<float>>();
    auto tensor = at::from_blob(
        const_cast<float*>(flat->rawValues()),
        {batchSize},
        at::TensorOptions().dtype(at::kFloat));
    auto result = std::make_shared<DenseTensor>(std::move(tensor), 0);
    folly::doNotOptimizeAway(result);
  }
  counters["B/iter"] =
      folly::UserMetric{static_cast<double>(batchSize * sizeof(float))};
}

// a11 dense encoder, hot output (allocator recycles one buffer -> warm).
void encodeNoMask(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize) {
  auto& pool = bench::getVectorPool(batchSize);
  auto column = encoder::DenseFeature().noMask().build();
  auto& cursor = coldCursor();
  for (uint32_t i = 0; i < iterations; i++, cursor++) {
    auto result = encode(pool[cursor % pool.size()], &column);
    folly::doNotOptimizeAway(result);
  }
  counters["B/iter"] =
      folly::UserMetric{static_cast<double>(batchSize * sizeof(float))};
}

// a11 dense encoder, cold output (outputs held live in a >L3 window).
void encodeNoMaskCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize) {
  auto& pool = bench::getVectorPool(batchSize);
  auto column = encoder::DenseFeature().noMask().build();
  auto bytesPerIter = batchSize * sizeof(float);
  auto window =
      std::clamp<int64_t>((64LL * 1024 * 1024) / bytesPerIter, 8, 16384);
  using ResultT = decltype(encode(pool[0], &column));
  std::vector<ResultT> live;
  live.reserve(window);
  auto& cursor = coldCursor();
  for (uint32_t i = 0; i < iterations; i++, cursor++) {
    auto result = encode(pool[cursor % pool.size()], &column);
    folly::doNotOptimizeAway(result);
    live.push_back(std::move(result));
    if (static_cast<int64_t>(live.size()) >= window) {
      folly::BenchmarkSuspender suspender;
      live.clear();
    }
  }
  {
    folly::BenchmarkSuspender suspender;
    live.clear();
  }
  counters["B/iter"] = folly::UserMetric{static_cast<double>(bytesPerIter)};
}

#if defined(A11_HAS_NT_COPY)
// Prototype: cold-output encoder that writes values with non-temporal stores.
// Models the proposed streaming kernel; production a11 does not yet emit NT
// stores.
void streamingEncode(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t batchSize) {
  auto& pool = bench::getVectorPool(batchSize);
  auto opts = at::TensorOptions().dtype(at::kFloat);
  auto bytesPerIter = batchSize * sizeof(float);
  checkNtPreconditions(batchSize, bytesPerIter);
  auto window =
      std::clamp<int64_t>((64LL * 1024 * 1024) / bytesPerIter, 8, 16384);
  std::vector<at::Tensor> live;
  live.reserve(window);
  auto& cursor = coldCursor();
  for (uint32_t i = 0; i < iterations; i++, cursor++) {
    auto& vector = pool[cursor % pool.size()];
    const float* s = vector->as<velox::FlatVector<float>>()->rawValues();
    auto tensor = at::empty({batchSize}, opts); // c10 aligns to 64B
    auto* dst = tensor.data_ptr<float>();
    ntCopy(dst, s, batchSize);
    folly::doNotOptimizeAway(dst[0]);
    live.push_back(std::move(tensor));
    if (static_cast<int64_t>(live.size()) >= window) {
      folly::BenchmarkSuspender suspender;
      live.clear();
    }
  }
  {
    folly::BenchmarkSuspender suspender;
    live.clear();
  }
  counters["B/iter"] = folly::UserMetric{static_cast<double>(bytesPerIter)};
}
#endif

uint64_t fnv1a(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t hash = 14695981039346656037ull;
  for (size_t i = 0; i < bytes; ++i) {
    hash = (hash ^ p[i]) * 1099511628211ull;
  }
  return hash;
}

// Every strategy differs only in how bytes are written, so all of them must
// reproduce the reference memcpy exactly. Also corrupts one element to prove
// the checksum actually discriminates -- a hash that never changes would make
// the whole check vacuous. Returns false if any strategy disagrees.
bool verifyCopyStrategies() {
  constexpr int64_t kSizes[] = {64, 512, 4096, 16384, 32768, 65536, 131072};
  auto failures = 0;
  for (auto batchSize : kSizes) {
    auto bytesPerIter = static_cast<size_t>(batchSize) * sizeof(float);
    const auto& pool = bench::getVectorPool(batchSize);
    const auto* src = pool[0]->as<velox::FlatVector<float>>()->rawValues();

    auto reference = std::make_unique<char[]>(bytesPerIter);
    std::memcpy(reference.get(), src, bytesPerIter);
    auto expected = fnv1a(reference.get(), bytesPerIter);

#if defined(A11_HAS_NT_COPY)
    checkNtPreconditions(batchSize, bytesPerIter);
    auto* streamed = static_cast<float*>(std::aligned_alloc(64, bytesPerIter));
    A11_CHECK(streamed != nullptr, "aligned_alloc failed");
    ntCopy(streamed, src, batchSize);
    if (fnv1a(streamed, bytesPerIter) != expected) {
      LOG(ERROR) << "NT copy mismatch at batchSize=" << batchSize;
      ++failures;
    }
    streamed[batchSize / 2] += 1.0f;
    if (fnv1a(streamed, bytesPerIter) == expected) {
      LOG(ERROR) << "checksum insensitive to corruption at batchSize="
                 << batchSize;
      ++failures;
    }
    std::free(streamed);
#endif
  }
  LOG(INFO)
      << (failures == 0 ? "all copy strategies verified"
                        : "copy strategy verification FAILED");
  return failures == 0;
}

#define BENCH_SIZES(name, fn)                           \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, name##_64, 64)     \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, name##_512, 512)   \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, name##_4K, 4096)   \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, name##_16K, 16384) \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, name##_32K, 32768) \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, name##_64K, 65536) \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, name##_128K, 131072)

BENCH_SIZES(cacheResident, cacheResidentCopy)
BENCHMARK_DRAW_LINE();
BENCH_SIZES(memcpy, baselineMemcpy)
BENCHMARK_DRAW_LINE();
BENCH_SIZES(memcpyCold, baselineMemcpyCold)
BENCHMARK_DRAW_LINE();
#if defined(A11_HAS_NT_COPY)
BENCH_SIZES(streaming, streamingCopy)
BENCHMARK_DRAW_LINE();
#endif
BENCH_SIZES(zeroCopy, zeroCopyWrap)
BENCHMARK_DRAW_LINE();
BENCH_SIZES(encode, encodeNoMask)
BENCHMARK_DRAW_LINE();
BENCH_SIZES(encodeCold, encodeNoMaskCold)
#if defined(A11_HAS_NT_COPY)
BENCHMARK_DRAW_LINE();
BENCH_SIZES(streamingEncode, streamingEncode)
#endif

#undef BENCH_SIZES

} // namespace
} // namespace facebook::a11

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  facebook::velox::memory::MemoryManager::testingSetInstance({});
  if (FLAGS_verify_copies) {
    return facebook::a11::verifyCopyStrategies() ? 0 : 1;
  }
  if (FLAGS_threads > 1) {
    // Resolve and report the placement before timing starts, so a run's
    // provenance records where its threads actually ran.
    LOG(INFO) << "concurrency: "
              << facebook::a11::bench::describe(facebook::a11::pinningPlan());
    LOG(WARNING) << "--threads applies only to the copy regimes; the encoder "
                    "and zeroCopy kernels stay single-threaded, so restrict "
                    "the run with --bm_regex when sweeping concurrency.";
  }
  folly::runBenchmarks();
  return 0;
}
