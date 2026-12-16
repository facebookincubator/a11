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

// Shared plumbing for the hand-written paper kernels: cold buffer pools, the
// persistent pool cursors, the throughput counter, and pinned worker threads
// for the multi-core runs. Free of Velox and the a11 encoder, so each binary
// measures only the kernels it defines.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
#include <vector>

#include <folly/Benchmark.h>
#include <gflags/gflags.h>

#include "a11/Exceptions.h"
#include "a11/benchmarks/BenchmarkAffinity.h"

DECLARE_uint32(working_set_mb);
DECLARE_uint32(threads);

namespace facebook::a11::bench::paper {

// Next slot of a cold pool. The cursor MUST persist across benchmark
// invocations: folly calls each benchmark afresh with a calibrated iteration
// count, so a loop indexed from zero only ever touches the first
// (iterations * bufBytes) of the pool. Adaptive mode sizes a slice at ~1ms,
// making that footprint roughly 1ms * throughput -- tens of MB, independent of
// the buffer size -- which fits in L3 and silently turns the kernel into a
// cache benchmark. One cursor is shared by every kernel of a binary, so
// interleaved kernels also walk different regions of their pools.
//
// Diagnostic: a correct cold kernel is insensitive to --bm_slice_usec.
inline size_t nextColdSlot(size_t poolSize) {
  static uint64_t cursor = 0;
  return static_cast<size_t>(cursor++ % poolSize);
}

struct FreeDeleter {
  void operator()(void* ptr) const {
    std::free(ptr);
  }
};

template <typename T>
using AlignedBuffer = std::unique_ptr<T[], FreeDeleter>;

// Allocates 'elems' elements 64-byte aligned (cache line, AVX), zeroed so every
// page is faulted in before timing starts.
template <typename T>
AlignedBuffer<T> allocAligned(int64_t elems) {
  const auto bytes =
      std::max<size_t>(64, static_cast<size_t>(elems) * sizeof(T));
  const auto rounded = (bytes + 63) & ~size_t{63};
  auto* ptr = static_cast<T*>(std::aligned_alloc(64, rounded));
  if (ptr == nullptr) {
    throw std::bad_alloc();
  }
  std::memset(ptr, 0, rounded);
  return AlignedBuffer<T>(ptr);
}

// Number of 'bytesPerBuffer' buffers a cold pool needs for its working set to
// reach --working_set_mb. A buffer that alone exceeds it is already cold, so
// the pool collapses to a single entry.
inline int64_t coldPoolCount(int64_t bytesPerBuffer) {
  const auto workingSetBytes = static_cast<int64_t>(FLAGS_working_set_mb) << 20;
  return std::max<int64_t>(1, workingSetBytes / bytesPerBuffer);
}

// A pool of equally sized, zeroed buffers whose combined size reaches
// --working_set_mb, so cycling it with nextColdSlot() keeps every access cold.
template <typename T>
std::vector<AlignedBuffer<T>> makeColdPool(int64_t elemsPerBuffer) {
  const auto count =
      coldPoolCount(elemsPerBuffer * static_cast<int64_t>(sizeof(T)));
  std::vector<AlignedBuffer<T>> pool;
  pool.reserve(count);
  for (int64_t i = 0; i < count; ++i) {
    pool.push_back(allocAligned<T>(elemsPerBuffer));
  }
  return pool;
}

// Upper bound on --threads.
constexpr uint32_t kMaxWorkers = 256;

inline uint32_t numThreads() {
  return std::max<uint32_t>(1, FLAGS_threads);
}

// Per-worker equivalent of nextColdSlot(), persistent across invocations for
// the same reason. Each worker must cycle its own private pool: workers walking
// one shared pool convoy behind each other through the shared L3 and report
// more than the socket's DRAM bandwidth.
inline size_t nextColdSlot(size_t poolSize, uint32_t worker) {
  static auto& cursors = *new std::vector<uint64_t>(kMaxWorkers);
  A11_CHECK_LT(worker, kMaxWorkers);
  return static_cast<size_t>(cursors[worker]++ % poolSize);
}

// Buffers per private pool, so the pools of all --threads workers together
// reach --working_set_mb.
inline int64_t workerPoolCount(int64_t bytesPerBuffer) {
  return std::max<int64_t>(1, coldPoolCount(bytesPerBuffer) / numThreads());
}

// Placement of the --threads workers: one physical core each, within the NUMA
// node the launcher bound the process to. Cached so the sysfs topology walk
// happens once, outside any timed region.
inline const PinningPlan& pinningPlan() {
  static const auto plan = planPinning(numThreads());
  return plan;
}

// Every paper kernel reports the bytes of the value tensor it produces per
// iteration as "B/iter", excluding side outputs such as masks. A side output
// therefore shows up as lower throughput instead of inflating it, and every
// kernel is directly comparable to the copy ceilings.
inline void setBytesPerIter(folly::UserCounters& counters, int64_t bytes) {
  counters["B/iter"] = folly::UserMetric{static_cast<double>(bytes)};
}

// Runs 'body(worker)' on --threads workers and reports the AGGREGATE bytes per
// iteration ('bytes' per worker), so throughput stays comparable across thread
// counts. One worker runs inline on the thread the launcher pinned; more are
// spawned per invocation, each pinned to its own physical core, so multi-core
// runs want a larger --bm_slice_usec to amortize thread creation.
template <typename TBody>
void runWorkers(folly::UserCounters& counters, int64_t bytes, TBody&& body) {
  const auto threads = numThreads();
  if (threads == 1) {
    body(0);
  } else {
    const auto& plan = pinningPlan();
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (uint32_t worker = 0; worker < threads; ++worker) {
      workers.emplace_back([&plan, &body, worker] {
        pinCurrentThreadTo(plan.cpus[worker]);
        verifyRunningOn(plan.cpus[worker]);
        body(worker);
      });
    }
    for (auto& worker : workers) {
      worker.join();
    }
  }
  setBytesPerIter(counters, bytes * threads);
}

} // namespace facebook::a11::bench::paper
