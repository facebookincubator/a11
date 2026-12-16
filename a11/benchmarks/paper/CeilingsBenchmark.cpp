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

// Paper benchmark: the copy ceilings every encoding kernel is reported against.
//
// One copy per iteration, swept across buffer sizes, in the two regimes of the
// paper: cache-resident (one source and one destination reused every iteration
// -- the inference regime) and cold (both drawn from pools larger than the LLC
// -- the training regime). Each regime runs two copy instructions with opposite
// trade-offs, plus glibc's memcpy as a diagnostic:
//   - stringCopy: `rep movsb`. Takes ownership of each destination line without
//     reading it, so a cold copy moves two lines per line copied, but nothing
//     prefetches that ownership ahead of the stores.
//   - avxCopy: an AVX loop with ordinary stores. Every destination line is read
//     first (read-for-ownership), three lines per line copied, but the L2
//     prefetcher fetches destination lines ahead of the stores.
//   - memcpy: glibc picks `rep movsb` between its rep_movsb_threshold and
//     rep_movsb_stop_threshold (4 KB and 912 KB on platform010) and a vector
//     loop elsewhere, so it switches between the two above with size.
// Cold read-only and write-only sweeps bound the kernels that only read or
// only write cold memory.
//
// On one core the cold regime is bound by the misses the core keeps in flight,
// not by the memory bus, which favors avxCopy; with every core of a socket
// copying, the bus saturates and the copy moving fewer bytes should win. Sweep
// --threads across runs to measure both.
//
// glibc switches memcpy and memset to non-temporal stores above
// x86_non_temporal_threshold (912 KB on platform010). Run with
// GLIBC_TUNABLES=glibc.cpu.x86_non_temporal_threshold=0xffffffffffff to keep
// every size on ordinary stores, as run_paper_benchmarks.sh does.
//
// Run:
//   run_paper_benchmarks.sh run ceilings_benchmark 1core
//   run_paper_benchmarks.sh run ceilings_benchmark 20cores --threads=20

#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#include <folly/Benchmark.h>
#include <folly/init/Init.h>

#include "a11/benchmarks/paper/PaperBenchUtils.h"

namespace facebook::a11::bench::paper {
namespace {

enum class CopyKind { kMemcpy, kString, kAvx };

struct HotPair {
  AlignedBuffer<char> src;
  AlignedBuffer<char> dst;
};

struct ColdPools {
  std::vector<AlignedBuffer<char>> srcs;
  std::vector<AlignedBuffer<char>> dsts;
};

// `rep movsb`.
void stringCopy(char* dst, const char* src, size_t bytes) {
  asm volatile("rep movsb" : "+D"(dst), "+S"(src), "+c"(bytes) : : "memory");
}

// AVX loop with ordinary stores, four vectors per iteration. 'dst' must be
// 32-byte aligned and 'bytes' a multiple of 128, which every swept size is.
void avxCopy(char* dst, const char* src, size_t bytes) {
  for (size_t i = 0; i < bytes; i += 128) {
    const auto a =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const auto b =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    const auto c =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
    const auto d =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), a);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), b);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 64), c);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 96), d);
  }
}

template <CopyKind kKind>
void copyBytes(char* dst, const char* src, size_t bytes) {
  if constexpr (kKind == CopyKind::kString) {
    stringCopy(dst, src, bytes);
  } else if constexpr (kKind == CopyKind::kAvx) {
    avxCopy(dst, src, bytes);
  } else {
    std::memcpy(dst, src, bytes);
  }
}

// A source and a destination of 'bytes' owned by 'worker', reused by every
// iteration.
const HotPair& getHotPair(int64_t bytes, uint32_t worker) {
  static auto& pairs = *new std::map<std::pair<int64_t, uint32_t>, HotPair>();
  const auto key = std::make_pair(bytes, worker);
  auto it = pairs.find(key);
  if (it == pairs.end()) {
    it = pairs
             .emplace(
                 key,
                 HotPair{allocAligned<char>(bytes), allocAligned<char>(bytes)})
             .first;
  }
  return it->second;
}

// Source and destination pools of 'bytes' buffers private to 'worker'. Workers
// must not share lines: one walking right behind another would hit what the
// leader just pulled into the shared L3, catch up, and settle into a convoy in
// which only the leader reaches DRAM -- reporting more than the socket's DRAM
// bandwidth. --working_set_mb is split across the workers, so the combined
// footprint stays the same at any thread count; size it well beyond the LLC
// plus every worker's L2.
const ColdPools& getColdPools(int64_t bytes, uint32_t worker) {
  static auto& pools = *new std::map<std::pair<int64_t, uint32_t>, ColdPools>();
  const auto key = std::make_pair(bytes, worker);
  auto it = pools.find(key);
  if (it == pools.end()) {
    const auto count = std::max<int64_t>(2, workerPoolCount(bytes));
    ColdPools pool;
    for (int64_t i = 0; i < count; ++i) {
      pool.srcs.push_back(allocAligned<char>(bytes));
      pool.dsts.push_back(allocAligned<char>(bytes));
    }
    it = pools.emplace(key, std::move(pool)).first;
  }
  return it->second;
}

// Builds every worker's pools outside the timer.
void buildColdPools(int64_t bytes) {
  folly::BenchmarkSuspender suspender;
  for (uint32_t worker = 0; worker < numThreads(); ++worker) {
    getColdPools(bytes, worker);
  }
}

template <CopyKind kKind>
void copyHot(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t bytes) {
  // Build every worker's buffers outside the timer.
  {
    folly::BenchmarkSuspender suspender;
    for (uint32_t worker = 0; worker < numThreads(); ++worker) {
      getHotPair(bytes, worker);
    }
  }

  // Copy between the worker's same two buffers, so both stay in its caches.
  runWorkers(counters, bytes, [&](uint32_t worker) {
    const auto& pair = getHotPair(bytes, worker);
    for (uint32_t i = 0; i < iterations; ++i) {
      copyBytes<kKind>(pair.dst.get(), pair.src.get(), bytes);
      folly::doNotOptimizeAway(pair.dst[0]);
    }
  });
}

template <CopyKind kKind>
void copyCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t bytes) {
  buildColdPools(bytes);

  // Copy between fresh pool slots, so neither side is cache-resident.
  runWorkers(counters, bytes, [&](uint32_t worker) {
    const auto& pools = getColdPools(bytes, worker);
    for (uint32_t i = 0; i < iterations; ++i) {
      const auto slot = nextColdSlot(pools.srcs.size(), worker);
      copyBytes<kKind>(pools.dsts[slot].get(), pools.srcs[slot].get(), bytes);
      folly::doNotOptimizeAway(pools.dsts[slot][0]);
    }
  });
}

// Concrete wrappers: the registration macro pastes the function name into an
// identifier, so it cannot take a template instantiation directly.
void memcpyHot(folly::UserCounters& counters, uint32_t iters, int64_t bytes) {
  copyHot<CopyKind::kMemcpy>(counters, iters, bytes);
}

void stringCopyHot(
    folly::UserCounters& counters,
    uint32_t iters,
    int64_t bytes) {
  copyHot<CopyKind::kString>(counters, iters, bytes);
}

void avxCopyHot(folly::UserCounters& counters, uint32_t iters, int64_t bytes) {
  copyHot<CopyKind::kAvx>(counters, iters, bytes);
}

void memcpyCold(folly::UserCounters& counters, uint32_t iters, int64_t bytes) {
  copyCold<CopyKind::kMemcpy>(counters, iters, bytes);
}

void stringCopyCold(
    folly::UserCounters& counters,
    uint32_t iters,
    int64_t bytes) {
  copyCold<CopyKind::kString>(counters, iters, bytes);
}

void avxCopyCold(folly::UserCounters& counters, uint32_t iters, int64_t bytes) {
  copyCold<CopyKind::kAvx>(counters, iters, bytes);
}

void readCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t bytes) {
  buildColdPools(bytes);

  // Sum every word of a fresh source slot; nothing is written back.
  const auto words = bytes / static_cast<int64_t>(sizeof(uint64_t));
  runWorkers(counters, bytes, [&](uint32_t worker) {
    const auto& pools = getColdPools(bytes, worker);
    for (uint32_t i = 0; i < iterations; ++i) {
      const auto slot = nextColdSlot(pools.srcs.size(), worker);
      const auto* src =
          reinterpret_cast<const uint64_t*>(pools.srcs[slot].get());
      uint64_t sum = 0;
      for (int64_t w = 0; w < words; ++w) {
        sum += src[w];
      }
      folly::doNotOptimizeAway(sum);
    }
  });
}

void writeCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t bytes) {
  buildColdPools(bytes);

  // Fill a fresh destination slot; nothing is read.
  runWorkers(counters, bytes, [&](uint32_t worker) {
    const auto& pools = getColdPools(bytes, worker);
    for (uint32_t i = 0; i < iterations; ++i) {
      const auto slot = nextColdSlot(pools.dsts.size(), worker);
      std::memset(pools.dsts[slot].get(), static_cast<int>(i), bytes);
      folly::doNotOptimizeAway(pools.dsts[slot][0]);
    }
  });
}

// Sizes span L1 (32 KB per core), L2 (1 MB per core) and the LLC on the
// paper's host, so the cache-resident sweep traces the whole hierarchy.
#define BENCH_SIZES(fn)                                         \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, 4KB, int64_t{4} << 10)     \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, 16KB, int64_t{16} << 10)   \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, 64KB, int64_t{64} << 10)   \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, 256KB, int64_t{256} << 10) \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, 1MB, int64_t{1} << 20)     \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, 4MB, int64_t{4} << 20)     \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, 16MB, int64_t{16} << 20)   \
  BENCHMARK_COUNTERS_NAMED_PARAM(fn, 64MB, int64_t{64} << 20)   \
  BENCHMARK_DRAW_LINE();

BENCH_SIZES(memcpyHot)
BENCH_SIZES(stringCopyHot)
BENCH_SIZES(avxCopyHot)
BENCH_SIZES(memcpyCold)
BENCH_SIZES(stringCopyCold)
BENCH_SIZES(avxCopyCold)
BENCH_SIZES(readCold)
BENCH_SIZES(writeCold)

#undef BENCH_SIZES

} // namespace
} // namespace facebook::a11::bench::paper

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  if (facebook::a11::bench::paper::numThreads() > 1) {
    // Resolve and report the placement before timing starts, so a run's
    // provenance records where its threads actually ran.
    LOG(INFO) << "concurrency: "
              << facebook::a11::bench::describe(
                     facebook::a11::bench::paper::pinningPlan());
  }
  folly::runBenchmarks();
  return 0;
}
