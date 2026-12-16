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

// Explores map-pivot (dense-feature-from-MAP) scatter strategies on raw arrays,
// isolating the pivot algorithm from Velox decode overhead. Models the shape
// a11 hits in `populateDenseFromMap`: N rows, each with D (feature_id, value)
// pairs drawn from F features, pivoted into a dense [N, F] (row-major) or [F,
// N] (column-major) tensor.
//
// Strategies:
//   scatterHash      single scan, per-entry F14 feature_id->column lookup,
//                    scatter (the current a11 path).
//   scatterCheapHash single scan, purpose-built multiply-shift table, scatter.
//   scatterIndex     single scan, pre-normalized 0..F-1 indices, scatter
//                    (isolates the hash-lookup cost from the write pattern).
//   partition        radix-partition entries into per-feature buckets in one
//                    scan, then write each feature's column sequentially.
//   bufferedNT       single scan, per-feature software write-combine buffers
//                    flushed with non-temporal stores (a cache-tiled transpose
//                    for the column-major case).
//
// Inputs and outputs are pooled beyond the LLC, so every kernel reads and
// writes cold memory; the lookup tables stay cache-resident.
//
// Run (see run_paper_benchmarks.sh for the measurement setup):
//   buck run @//mode/opt
//   //a11/benchmarks/paper:map_scatter_strategies_benchmark \
//       -- --bm_mode=adaptive --bm_max_secs=25 --rows=910 --features=89 \
//       --entries_per_row=141

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <folly/Benchmark.h>
#include <folly/container/F14Map.h>
#include <folly/init/Init.h>
#include <gflags/gflags.h>

#include "a11/benchmarks/paper/PaperBenchUtils.h"

DEFINE_uint32(rows, 910, "Number of batch rows (N)");
DEFINE_uint32(features, 89, "Number of output features (F)");
DEFINE_uint32(
    entries_per_row,
    141,
    "Map entries per row (D); capped at features (distinct per row)");

namespace facebook::a11::bench::paper {
namespace {

void streamingStoreFence() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_sfence();
#else
  std::atomic_thread_fence(std::memory_order_release);
#endif
}

// Non-temporal store of a contiguous float run (cache-bypassing). Caller issues
// a single store fence after all streaming stores for visibility.
void streamFloats(float* dst, const float* src, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    __builtin_nontemporal_store(src[i], dst + i);
  }
}

// One input batch. Batches are pooled beyond the LLC, so every kernel reads
// its input cold.
struct MapBatch {
  std::vector<int64_t> keyIds; // sparse feature ids, size rows*perRow
  std::vector<int32_t> keyIdx; // pre-normalized 0..F-1, size rows*perRow
  std::vector<float> values; // size rows*perRow
  std::vector<float> dense; // dense [rows, features] row-major, for transpose
};

// Batch shape and the feature-id lookup tables, shared by every batch. The
// tables stay cache-resident, as a production encoder's would.
struct MapData {
  uint32_t rows;
  uint32_t features;
  uint32_t perRow; // distinct features present per row (D <= F)
  folly::F14FastMap<int64_t, int32_t> idToIdx; // sparse id -> column

  // Purpose-built open-addressing table (multiply-shift hash + linear probe),
  // sized to F and built once. Slot i holds tabKey[i]==id and
  // tabIdx[i]==column; empty slots hold kEmptyKey.
  std::vector<int64_t> tabKey;
  std::vector<int32_t> tabIdx;
  uint64_t tabMask = 0;
  uint32_t tabShift = 0;
};

constexpr int64_t kEmptyKey = INT64_MIN;
constexpr uint64_t kHashMul = 0x9E3779B97F4A7C15ULL; // Fibonacci

inline uint64_t cheapSlot(int64_t key, uint32_t shift) {
  return (static_cast<uint64_t>(key) * kHashMul) >> shift;
}

// Sparse feature id of column 'col' (production keys are large, hashed).
int64_t featureId(uint32_t col) {
  return static_cast<int64_t>(col) * 7919 + 100003;
}

// Builds the batch shape and the lookup tables from feature id to column.
MapData makeData(uint32_t rows, uint32_t features, uint32_t perRow) {
  MapData d;
  d.rows = rows;
  d.features = features;
  d.perRow = std::min(perRow, features);
  for (uint32_t f = 0; f < features; ++f) {
    d.idToIdx[featureId(f)] = static_cast<int32_t>(f);
  }

  // Build the purpose-built lookup table once (load factor ~0.5).
  uint32_t M = 1;
  while (M < features * 2) {
    M <<= 1;
  }
  d.tabMask = M - 1;
  d.tabShift = 64 - static_cast<uint32_t>(__builtin_ctz(M));
  d.tabKey.assign(M, kEmptyKey);
  d.tabIdx.assign(M, -1);
  for (uint32_t f = 0; f < features; ++f) {
    auto key = featureId(f);
    auto h = cheapSlot(key, d.tabShift);
    while (d.tabKey[h] != kEmptyKey) {
      h = (h + 1) & d.tabMask;
    }
    d.tabKey[h] = key;
    d.tabIdx[h] = static_cast<int32_t>(f);
  }
  return d;
}

// Builds one input batch. Row r's entries cover a contiguous, wrapping window
// of `perRow` feature columns starting at r%F, so each feature appears in a
// burst of consecutive rows -- a realistic "dense but shifting" occupancy that
// gives the write-combining path contiguous column runs to stream.
MapBatch makeBatch(const MapData& d, uint32_t seed) {
  MapBatch b;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const auto entries = static_cast<size_t>(d.rows) * d.perRow;
  b.keyIds.resize(entries);
  b.keyIdx.resize(entries);
  b.values.resize(entries);
  size_t k = 0;
  for (uint32_t r = 0; r < d.rows; ++r) {
    for (uint32_t j = 0; j < d.perRow; ++j) {
      auto col = (r + j) % d.features;
      b.keyIdx[k] = static_cast<int32_t>(col);
      b.keyIds[k] = featureId(col);
      b.values[k] = dist(rng);
      ++k;
    }
  }

  // Dense row-major [rows, features] input for the transpose strategies.
  b.dense.resize(static_cast<size_t>(d.rows) * d.features);
  for (auto& v : b.dense) {
    v = dist(rng);
  }
  return b;
}

// ---- Strategies ------------------------------------------------------------

// Single scan, F14 lookup, direct scatter.
void scatterHash(
    const MapData& d,
    const MapBatch& b,
    float* out,
    bool columnMajor) {
  const auto N = d.rows, F = d.features, D = d.perRow;
  size_t k = 0;
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t j = 0; j < D; ++j, ++k) {
      auto it = d.idToIdx.find(b.keyIds[k]);
      auto col = static_cast<uint32_t>(it->second);
      out[columnMajor ? static_cast<size_t>(col) * N + r
                      : static_cast<size_t>(r) * F + col] = b.values[k];
    }
  }
}

// Single scan, pre-normalized index, direct scatter (no hash).
void scatterIndex(
    const MapData& d,
    const MapBatch& b,
    float* out,
    bool columnMajor) {
  const auto N = d.rows, F = d.features, D = d.perRow;
  size_t k = 0;
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t j = 0; j < D; ++j, ++k) {
      auto col = static_cast<uint32_t>(b.keyIdx[k]);
      out[columnMajor ? static_cast<size_t>(col) * N + r
                      : static_cast<size_t>(r) * F + col] = b.values[k];
    }
  }
}

// Single scan, purpose-built table lookup (multiply-shift + linear probe),
// direct scatter. All keys are present, so the probe always terminates on
// match.
void scatterCheapHash(
    const MapData& d,
    const MapBatch& b,
    float* out,
    bool columnMajor) {
  const auto N = d.rows, F = d.features, D = d.perRow;
  const int64_t* tabKey = d.tabKey.data();
  const int32_t* tabIdx = d.tabIdx.data();
  const auto mask = d.tabMask;
  const auto shift = d.tabShift;
  size_t k = 0;
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t j = 0; j < D; ++j, ++k) {
      auto key = b.keyIds[k];
      auto h = cheapSlot(key, shift);
      while (tabKey[h] != key) {
        h = (h + 1) & mask;
      }
      auto col = static_cast<uint32_t>(tabIdx[h]);
      out[columnMajor ? static_cast<size_t>(col) * N + r
                      : static_cast<size_t>(r) * F + col] = b.values[k];
    }
  }
}

// Approach (a): one scan to radix-partition entries into per-feature buckets
// (row + value), then write each feature's column. Sequential writes per column
// (ideal for column-major); costs a full extra pass of temp traffic.
void partition(
    const MapData& d,
    const MapBatch& b,
    float* out,
    bool columnMajor,
    std::vector<int32_t>& bucketRow,
    std::vector<float>& bucketVal,
    std::vector<uint32_t>& start) {
  const auto N = d.rows, F = d.features, D = d.perRow;
  const size_t total = static_cast<size_t>(N) * D;
  start.assign(F + 1, 0);
  for (size_t k = 0; k < total; ++k) {
    ++start[b.keyIdx[k] + 1];
  }
  for (uint32_t f = 0; f < F; ++f) {
    start[f + 1] += start[f];
  }
  bucketRow.resize(total);
  bucketVal.resize(total);
  std::vector<uint32_t> cursor(start.begin(), start.end() - 1);
  size_t k = 0;
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t j = 0; j < D; ++j, ++k) {
      auto f = b.keyIdx[k];
      auto pos = cursor[f]++;
      bucketRow[pos] = static_cast<int32_t>(r);
      bucketVal[pos] = b.values[k];
    }
  }
  for (uint32_t f = 0; f < F; ++f) {
    for (uint32_t p = start[f]; p < start[f + 1]; ++p) {
      auto r = static_cast<uint32_t>(bucketRow[p]);
      out[columnMajor ? static_cast<size_t>(f) * N + r
                      : static_cast<size_t>(r) * F + f] = bucketVal[p];
    }
  }
}

// Approach (b): single scan, per-feature write-combine buffers flushed with
// non-temporal stores. For column-major, each feature's cells are contiguous in
// output, so a filled buffer streams as one run (a cache-tiled transpose). Only
// meaningful for column-major; row-major degenerates to a scattered flush.
constexpr uint32_t kBufFloats = 16; // one buffer ~ 64B (1 cache line)

void bufferedNT(
    const MapData& d,
    const MapBatch& b,
    float* out,
    std::vector<float>& buf, // F * kBufFloats
    std::vector<uint32_t>& count, // per-feature fill count
    std::vector<uint32_t>& base) { // per-feature first row of current buffer
  const auto N = d.rows, F = d.features, D = d.perRow;
  std::fill(count.begin(), count.end(), 0u);

  auto flush = [&](uint32_t f) {
    streamFloats(
        out + static_cast<size_t>(f) * N + base[f],
        &buf[static_cast<size_t>(f) * kBufFloats],
        count[f]);
    count[f] = 0;
  };

  size_t k = 0;
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t j = 0; j < D; ++j, ++k) {
      auto f = static_cast<uint32_t>(b.keyIdx[k]);
      // A feature's cells are contiguous in its column only across consecutive
      // rows; flush the accumulated run on any row gap so streamed writes stay
      // sequential (and correct). Consecutive-row bursts coalesce into one
      // streaming store; isolated cells flush as 1-element runs.
      if (count[f] != 0 && r != base[f] + count[f]) {
        flush(f);
      }
      if (count[f] == 0) {
        base[f] = r;
      }
      buf[static_cast<size_t>(f) * kBufFloats + count[f]] = b.values[k];
      if (++count[f] == kBufFloats) {
        flush(f);
      }
    }
  }
  for (uint32_t f = 0; f < F; ++f) {
    if (count[f] != 0) {
      flush(f);
    }
  }
  streamingStoreFence();
}

// ---- Dense transpose ([N,F] row-major -> [F,N]) ----------------------------
// A pure dense transpose: no lookup, full occupancy. The write side is strided
// (out[f*N + r]), so this is the operation where cache-blocking + NT stores are
// expected to win at scale -- the control case that reproduces the classic
// "tiled-NT transpose beats naive" result and isolates it from the pivot's
// hash-lookup cost.
constexpr uint32_t kTile = 16;

// Naive: element-at-a-time, strided output writes (thrashes past cache).
void transposeNaive(const float* in, float* out, uint32_t N, uint32_t F) {
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t f = 0; f < F; ++f) {
      out[static_cast<size_t>(f) * N + r] = in[static_cast<size_t>(r) * F + f];
    }
  }
}

// Cache-blocked: process kTile x kTile tiles so the working set stays resident;
// temporal stores (writes go through cache).
void transposeTiled(const float* in, float* out, uint32_t N, uint32_t F) {
  for (uint32_t r0 = 0; r0 < N; r0 += kTile) {
    uint32_t rEnd = std::min(r0 + kTile, N);
    for (uint32_t f0 = 0; f0 < F; f0 += kTile) {
      uint32_t fEnd = std::min(f0 + kTile, F);
      for (uint32_t f = f0; f < fEnd; ++f) {
        for (uint32_t r = r0; r < rEnd; ++r) {
          out[static_cast<size_t>(f) * N + r] =
              in[static_cast<size_t>(r) * F + f];
        }
      }
    }
  }
}

// Cache-blocked + non-temporal: each output row of a tile is a contiguous run,
// gathered into a small buffer then streamed with NT stores (no RFO, no cache
// pollution). One store fence at the end.
void transposeTiledNT(const float* in, float* out, uint32_t N, uint32_t F) {
  float buf[kTile];
  for (uint32_t r0 = 0; r0 < N; r0 += kTile) {
    uint32_t rEnd = std::min(r0 + kTile, N);
    uint32_t run = rEnd - r0;
    for (uint32_t f0 = 0; f0 < F; f0 += kTile) {
      uint32_t fEnd = std::min(f0 + kTile, F);
      for (uint32_t f = f0; f < fEnd; ++f) {
        for (uint32_t r = r0; r < rEnd; ++r) {
          buf[r - r0] = in[static_cast<size_t>(r) * F + f];
        }
        streamFloats(out + static_cast<size_t>(f) * N + r0, buf, run);
      }
    }
  }
  streamingStoreFence();
}

// ---- Harness ---------------------------------------------------------------

const MapData& data() {
  static const MapData d =
      makeData(FLAGS_rows, FLAGS_features, FLAGS_entries_per_row);
  return d;
}

// Input batches, pooled beyond the LLC.
const std::vector<MapBatch>& batches() {
  static const auto pool = [] {
    const auto& d = data();
    const auto entries = static_cast<int64_t>(d.rows) * d.perRow;
    const auto bytes = entries *
            static_cast<int64_t>(
                           sizeof(int64_t) + sizeof(int32_t) + sizeof(float)) +
        static_cast<int64_t>(d.rows) * d.features * sizeof(float);
    std::vector<MapBatch> batches;
    for (int64_t i = 0; i < coldPoolCount(bytes); ++i) {
      batches.push_back(makeBatch(d, 42 + static_cast<uint32_t>(i)));
    }
    return batches;
  }();
  return pool;
}

// Output [N, F] tensors, pooled beyond the LLC.
const std::vector<AlignedBuffer<float>>& outputs() {
  static const auto pool =
      makeColdPool<float>(static_cast<int64_t>(FLAGS_rows) * FLAGS_features);
  return pool;
}

// Runs 'kernel' on a fresh input batch and output tensor every iteration. The
// throughput counter is the [N, F] output tensor; absent cells are not zeroed,
// so it overstates the bytes written when entries_per_row < features.
template <typename TKernel>
void runCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    TKernel&& kernel) {
  const auto& d = data();
  const auto& inputs = batches();
  const auto& outs = outputs();
  for (uint32_t i = 0; i < iterations; ++i) {
    const auto slot = nextColdSlot(inputs.size() * outs.size());
    float* out = outs[slot % outs.size()].get();
    kernel(d, inputs[slot % inputs.size()], out);
    folly::doNotOptimizeAway(out[0]);
  }
  setBytesPerIter(
      counters,
      static_cast<int64_t>(d.rows) * d.features *
          static_cast<int64_t>(sizeof(float)));
}

BENCHMARK_COUNTERS(rowMajor_scatterHash, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    scatterHash(d, b, out, /*columnMajor=*/false);
  });
}
BENCHMARK_COUNTERS_RELATIVE(rowMajor_scatterCheapHash, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    scatterCheapHash(d, b, out, /*columnMajor=*/false);
  });
}
BENCHMARK_COUNTERS_RELATIVE(rowMajor_scatterIndex, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    scatterIndex(d, b, out, /*columnMajor=*/false);
  });
}
BENCHMARK_DRAW_LINE();

BENCHMARK_COUNTERS(colMajor_scatterHash, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    scatterHash(d, b, out, /*columnMajor=*/true);
  });
}
BENCHMARK_COUNTERS_RELATIVE(colMajor_scatterCheapHash, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    scatterCheapHash(d, b, out, /*columnMajor=*/true);
  });
}
BENCHMARK_COUNTERS_RELATIVE(colMajor_scatterIndex, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    scatterIndex(d, b, out, /*columnMajor=*/true);
  });
}
BENCHMARK_COUNTERS_RELATIVE(colMajor_partition, counters, iters) {
  static std::vector<int32_t> br;
  static std::vector<float> bv;
  static std::vector<uint32_t> st;
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    partition(d, b, out, /*columnMajor=*/true, br, bv, st);
  });
}
BENCHMARK_COUNTERS_RELATIVE(colMajor_bufferedNT, counters, iters) {
  static std::vector<float> buf(
      static_cast<size_t>(data().features) * kBufFloats, 0.0f);
  static std::vector<uint32_t> count(data().features), base(data().features);
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    bufferedNT(d, b, out, buf, count, base);
  });
}
BENCHMARK_DRAW_LINE();

// Dense transpose control: no lookup, full occupancy, strided writes.
BENCHMARK_COUNTERS(transpose_naive, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    transposeNaive(b.dense.data(), out, d.rows, d.features);
  });
}
BENCHMARK_COUNTERS_RELATIVE(transpose_tiled, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    transposeTiled(b.dense.data(), out, d.rows, d.features);
  });
}
BENCHMARK_COUNTERS_RELATIVE(transpose_tiledNT, counters, iters) {
  runCold(counters, iters, [](const auto& d, const auto& b, float* out) {
    transposeTiledNT(b.dense.data(), out, d.rows, d.features);
  });
}

// Confirms every strategy produces identical output before benchmarking.
void verify() {
  const auto& d = data();
  const auto& b = batches()[0];
  const size_t sz = static_cast<size_t>(d.rows) * d.features;
  std::vector<float> ref(sz, 0.0f), got(sz, 0.0f);

  // Row-major scatter strategies.
  scatterHash(d, b, ref.data(), /*columnMajor=*/false);
  scatterIndex(d, b, got.data(), /*columnMajor=*/false);
  if (ref != got) {
    fprintf(stderr, "MISMATCH: rowMajor scatterIndex\n");
    std::abort();
  }
  std::fill(got.begin(), got.end(), 0.0f);
  scatterCheapHash(d, b, got.data(), /*columnMajor=*/false);
  if (ref != got) {
    fprintf(stderr, "MISMATCH: rowMajor scatterCheapHash\n");
    std::abort();
  }

  // Column-major scatter strategies.
  std::fill(ref.begin(), ref.end(), 0.0f);
  scatterIndex(d, b, ref.data(), /*columnMajor=*/true);
  std::fill(got.begin(), got.end(), 0.0f);
  {
    std::vector<int32_t> br;
    std::vector<float> bv;
    std::vector<uint32_t> st;
    partition(d, b, got.data(), /*columnMajor=*/true, br, bv, st);
  }
  if (ref != got) {
    fprintf(stderr, "MISMATCH: colMajor partition\n");
    std::abort();
  }
  std::fill(got.begin(), got.end(), 0.0f);
  {
    std::vector<float> buf(static_cast<size_t>(d.features) * kBufFloats, 0.0f);
    std::vector<uint32_t> count(d.features), base(d.features);
    bufferedNT(d, b, got.data(), buf, count, base);
  }
  if (ref != got) {
    fprintf(stderr, "MISMATCH: colMajor bufferedNT\n");
    std::abort();
  }

  // Transpose strategies.
  std::fill(ref.begin(), ref.end(), 0.0f);
  transposeNaive(b.dense.data(), ref.data(), d.rows, d.features);
  std::fill(got.begin(), got.end(), 0.0f);
  transposeTiled(b.dense.data(), got.data(), d.rows, d.features);
  if (ref != got) {
    fprintf(stderr, "MISMATCH: transpose_tiled\n");
    std::abort();
  }
  std::fill(got.begin(), got.end(), 0.0f);
  transposeTiledNT(b.dense.data(), got.data(), d.rows, d.features);
  if (ref != got) {
    fprintf(stderr, "MISMATCH: transpose_tiledNT\n");
    std::abort();
  }

  fprintf(
      stderr,
      "verify: all strategies agree (N=%u F=%u D=%u)\n",
      d.rows,
      d.features,
      d.perRow);
}

} // namespace
} // namespace facebook::a11::bench::paper

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};

  // Verify, then build the pools before any benchmark is timed.
  facebook::a11::bench::paper::verify();
  facebook::a11::bench::paper::outputs();
  folly::runBenchmarks();
  return 0;
}
