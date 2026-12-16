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

// Standalone microbenchmark of the cache-blocked transpose that backs
// row-major multi-feature dense encoding: column-major inputs (one contiguous
// column per feature) to a row-major output, swept across feature counts F up
// to production-scale widths (10K features).
//
// All buffers are cold by construction: inputs and outputs are drawn from pools
// whose working set exceeds L3, so every iteration reads and writes memory that
// is not cache-resident -- the realistic encoder regime.
//
// The ladder: each rung adds one idea to the one before. The last three are
// the production kernel itself, a11's transposeRunsWith(), with the strategies
// it is built from, so the figure measures exactly what ships.
//   naive        strided writes, no staging
//   tile1d       K-row tiles of every feature staged, then written row by row
//   tile2d       64 x 64 tiles staged in L1, written one element at a time
//   prodScalar   production's kernel -- adaptive tile shape, prefetch, an L1
//                band per block of rows -- with element-at-a-time transposes
//                and ordinary stores (its ScalarTile strategy)
//   prodSimdOrd  + 8x8 in-register block transposes (Avx2Tile's blocks, still
//                ordinary stores)
//   prod         + whole output lines streamed past the cache: production
// Every rung writes the same unpadded output, F floats per row, and splits the
// batch into calls of --rows_per_call rows. Production fixes its tile shape and
// prefetch at compile time, so side panels sweep them on the tile2d rung
// instead: the prefetch distance and cache level, and the tile budget of
// production's adaptive shape; a third sweeps 1D's tile height. --threads runs
// every kernel on that many pinned workers, each with a private pool.
//
// The two-level and skinny-tall kernels further down are exploration: they
// write padded rows and transpose the whole batch per call.
//
// Run (see run_paper_benchmarks.sh for the measurement setup):
//   buck run @//mode/opt //a11/benchmarks/paper:tiled_transpose_benchmark \
//       -- --bm_mode=adaptive --bm_max_secs=25 --rows_per_call=128

#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include <folly/Benchmark.h>
#include <folly/init/Init.h>

#include "a11/benchmarks/paper/PaperBenchUtils.h"
#include "a11/encoder/TiledTranspose.h"

DEFINE_uint32(transpose_batch, 4096, "Batch size (rows)");
DEFINE_uint32(
    rows_per_call,
    0,
    "Rows each ladder call transposes; the batch is split into calls of "
    "this many rows (0: the whole batch in one call)");
DEFINE_bool(verify, false, "Run correctness checks on all kernels and exit");

namespace facebook::a11::bench::paper {
namespace {

// Output buffers are 64-byte aligned (cache-line / AVX granularity) so the
// streaming variant can issue non-temporal stores, which require a 32-byte
// aligned destination.
struct TransposePool {
  std::vector<AlignedBuffer<float>> ins; // column-major: feature c at [c*B ..]
  std::vector<AlignedBuffer<float>> outs; // row-major: row r at [r*F ..]
};

// Output row stride used by the 2D-blocked kernels: features padded up to a
// multiple of 64 (one AVX cache line is 16 floats; 64 also divides every tile
// width we sweep) so every row segment starts cache-line aligned and aligned
// NT bursts never cross a row boundary. Other kernels write a stride-F row and
// simply ignore the trailing padding.
constexpr int64_t paddedStride(int64_t numFeatures) {
  return (numFeatures + 63) & ~static_cast<int64_t>(63);
}

// How a kernel writes finished output rows (and how the copy controls copy).
enum WriteMode : int64_t {
  // Ordinary AVX stores: every destination line is read first (RFO).
  kWriteTemporal = 0,
  // `rep movsb`: takes ownership of whole lines without reading them.
  kWriteStringCopy = 1,
  // Non-temporal AVX stores: bypass the cache without reading the line.
  kWriteNonTemporal = 2,
};

// Writes 'bytes' from cache-resident 'src' to 'dst' with 'mode'. 'dst' must be
// 32-byte aligned; a tail shorter than one vector is copied with memcpy.
void writeRow(float* dst, const float* src, int64_t bytes, int64_t mode) {
  if (mode == kWriteStringCopy) {
    auto* d = reinterpret_cast<char*>(dst);
    auto* s = reinterpret_cast<const char*>(src);
    auto n = static_cast<size_t>(bytes);
    asm volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
    return;
  }

  // Whole vectors with the requested store, then the tail.
  const auto vectors = bytes / 32;
  for (int64_t v = 0; v < vectors; v++) {
    const auto x = _mm256_loadu_ps(src + v * 8);
    if (mode == kWriteNonTemporal) {
      _mm256_stream_ps(dst + v * 8, x);
    } else {
      _mm256_store_ps(dst + v * 8, x);
    }
  }
  std::memcpy(dst + vectors * 8, src + vectors * 8, bytes - vectors * 32);
}

// Cold pool of one worker's column-major inputs (F x B) and row-major outputs
// (B x F). The pools of all --threads workers together reach --working_set_mb;
// for very wide features a single buffer already exceeds the LLC and each
// worker's pool collapses to one entry.
const TransposePool&
getTransposePool(int64_t batch, int64_t numFeatures, uint32_t worker) {
  static auto& pools =
      *new std::map<std::tuple<int64_t, int64_t, uint32_t>, TransposePool>();
  auto key = std::make_tuple(batch, numFeatures, worker);
  auto it = pools.find(key);
  if (it != pools.end()) {
    return it->second;
  }
  auto elems = batch * numFeatures;
  auto count = workerPoolCount(elems * static_cast<int64_t>(sizeof(float)));
  auto& pool = pools[key];
  pool.ins.reserve(count);
  pool.outs.reserve(count);
  for (int64_t n = 0; n < count; n++) {
    auto in = allocAligned<float>(elems);
    for (int64_t i = 0; i < elems; i++) {
      in[i] = static_cast<float>(i);
    }
    pool.ins.push_back(std::move(in));
    // Output buffers use the padded row stride so the 2D-blocked kernels can
    // issue aligned NT bursts; stride-F kernels touch only the leading B*F.
    pool.outs.push_back(allocAligned<float>(batch * paddedStride(numFeatures)));
  }
  return pool;
}

// Runs 'kernel(in, out, scratch)' on --threads workers, each cycling its own
// private cold pool with its own scratch from 'makeScratch()'. Pools and
// scratch are built outside the timer; the throughput counter is the B x F
// output tensor per worker.
template <typename TMakeScratch, typename TKernel>
void runTranspose(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    TMakeScratch&& makeScratch,
    TKernel&& kernel) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  std::vector<decltype(makeScratch())> scratch;
  {
    folly::BenchmarkSuspender suspender;
    for (uint32_t worker = 0; worker < numThreads(); ++worker) {
      getTransposePool(batch, numFeatures, worker);
      scratch.push_back(makeScratch());
    }
  }
  runWorkers(
      counters,
      batch * numFeatures * static_cast<int64_t>(sizeof(float)),
      [&](uint32_t worker) {
        const auto& pool = getTransposePool(batch, numFeatures, worker);
        auto& workerScratch = scratch[worker];
        for (uint32_t i = 0; i < iterations; i++) {
          const auto slot = nextColdSlot(pool.ins.size(), worker);
          float* out = pool.outs[slot].get();
          kernel(pool.ins[slot].get(), out, workerScratch);
          folly::doNotOptimizeAway(out[0]);
        }
      });
}

// No scratch.
struct NoScratch {};

// No-transpose copy of the same bytes, one contiguous copy of the whole batch
// with 'mode': the copy ceiling every transpose is measured against, as an
// in-run control. The AVX loop (kWriteTemporal) is the ceiling the paper plots;
// `rep movsb` (kWriteStringCopy) is the RFO-free ceiling.
void benchColMajor(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t mode) {
  const auto bytes = static_cast<int64_t>(FLAGS_transpose_batch) * numFeatures *
      static_cast<int64_t>(sizeof(float));
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [] { return NoScratch{}; },
      [&](const float* in, float* out, NoScratch&) {
        writeRow(out, in, bytes, mode);
        if (mode == kWriteNonTemporal) {
          _mm_sfence();
        }
      });
}

// In-register transpose of an 8x8 float tile held in eight AVX vectors. On
// entry r[k] holds column k (8 rows); on exit r[i] holds output row i (8 cols).
// Canonical unpack / shuffle / permute sequence (no memory round-trip).
inline void transpose8x8(__m256* r) {
  __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]);
  __m256 t1 = _mm256_unpackhi_ps(r[0], r[1]);
  __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]);
  __m256 t3 = _mm256_unpackhi_ps(r[2], r[3]);
  __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]);
  __m256 t5 = _mm256_unpackhi_ps(r[4], r[5]);
  __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]);
  __m256 t7 = _mm256_unpackhi_ps(r[6], r[7]);
  __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
  r[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
  r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
  r[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
  r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
  r[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
  r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
  r[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
  r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// ---- The ladder -------------------------------------------------------------
//
// Every rung transposes rows [firstRow, firstRow + numRows) of a column-major
// input whose columns are 'inStride' floats apart into the same rows of a
// row-major output of F floats per row.

// Calls 'fn(firstRow, rows)' for each call a batch of 'batch' rows is split
// into: 'rowsPerCall' rows at a time, the whole batch when 0.
template <typename TFn>
void forEachCall(int64_t batch, int64_t rowsPerCall, TFn&& fn) {
  const auto perCall = rowsPerCall > 0 ? rowsPerCall : batch;
  for (int64_t first = 0; first < batch; first += perCall) {
    fn(first, std::min(perCall, batch - first));
  }
}

// Naive strided transpose: each column written straight to its scattered
// output positions.
void naiveTranspose(
    const float* in,
    int64_t inStride,
    float* out,
    int64_t numFeatures,
    int64_t firstRow,
    int64_t numRows) {
  for (int64_t c = 0; c < numFeatures; c++) {
    const float* col = in + c * inStride + firstRow;
    for (int64_t r = 0; r < numRows; r++) {
      out[(firstRow + r) * numFeatures + c] = col[r];
    }
  }
}

// 1D tiling: 'tileRows' rows of every feature staged at once, then written out
// as contiguous rows. The staging block is tileRows x F floats, so it outgrows
// L1 as F grows.
void tile1DTranspose(
    const float* in,
    int64_t inStride,
    float* out,
    int64_t numFeatures,
    int64_t firstRow,
    int64_t numRows,
    int64_t tileRows,
    float* tile) {
  for (int64_t r0 = 0; r0 < numRows; r0 += tileRows) {
    const auto rows = std::min(tileRows, numRows - r0);

    // Stage every feature's rows.
    for (int64_t c = 0; c < numFeatures; c++) {
      std::memcpy(
          tile + c * tileRows,
          in + c * inStride + firstRow + r0,
          static_cast<size_t>(rows) * sizeof(float));
    }

    // Write the staged rows.
    for (int64_t r = 0; r < rows; r++) {
      float* row = out + (firstRow + r0 + r) * numFeatures;
      for (int64_t c = 0; c < numFeatures; c++) {
        row[c] = tile[c * tileRows + r];
      }
    }
  }
}

// Cache level a 2D rung prefetches into.
enum PrefetchLevel : int64_t {
  kPrefetchL1 = 1,
  kPrefetchL2 = 2,
};

// Prefetches every line of 'floats' floats from 'p' into 'level'.
void prefetchLines(const float* p, int64_t floats, int64_t level) {
  const auto first = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{63};
  const auto end = reinterpret_cast<uintptr_t>(p + floats);
  if (level == kPrefetchL1) {
    for (auto line = first; line < end; line += 64) {
      _mm_prefetch(reinterpret_cast<const char*>(line), _MM_HINT_T0);
    }
  } else {
    for (auto line = first; line < end; line += 64) {
      _mm_prefetch(reinterpret_cast<const char*>(line), _MM_HINT_T1);
    }
  }
}

// How a 2D rung tiles and prefetches.
struct TileConfig {
  // A fixed tile of 'rows' x 'cols' floats, or, with budgetBytes > 0,
  // production's adaptive shape in that many bytes.
  int64_t rows{64};
  int64_t cols{64};
  int64_t budgetBytes{0};

  // Columns ahead to prefetch while staging (0: none), and into which level.
  int64_t prefetchCols{0};
  int64_t prefetchLevel{kPrefetchL2};

  // Floats of staging the tile needs.
  int64_t stagingFloats() const {
    return budgetBytes > 0 ? budgetBytes / static_cast<int64_t>(sizeof(float))
                           : rows * cols;
  }
};

// Production's tile shape, tileShape(), for a call of 'callRows' rows in a
// 'budgetBytes' tile of floats: the rows rounded up to 16 and capped at 128,
// by as many columns as then fit, rounded down to 16.
std::pair<int64_t, int64_t> adaptiveShape(
    int64_t callRows,
    int64_t budgetBytes) {
  const auto rows = std::clamp<int64_t>((callRows + 15) / 16 * 16, 16, 128);
  const auto floats = budgetBytes / static_cast<int64_t>(sizeof(float));
  return {rows, floats / rows / 16 * 16};
}

// Writes a staged tile of 'rows' x 'cols', column-major with 'tileRows' floats
// per column, to 'dst', the output position of its first element: one element
// at a time, each output row front to back.
void writeTile(
    const float* sub,
    int64_t tileRows,
    int64_t rows,
    int64_t cols,
    float* dst,
    int64_t outStride) {
  for (int64_t r = 0; r < rows; r++) {
    for (int64_t c = 0; c < cols; c++) {
      dst[r * outStride + c] = sub[c * tileRows + r];
    }
  }
}

// 2D tiling: tiles of a bounded size staged column by column, then written
// out. With prefetch, staging a column prefetches the one 'prefetchCols' ahead
// in staging order, which past a row tile's last column is the next row tile's
// first, as production does.
void tile2DTranspose(
    const float* in,
    int64_t inStride,
    float* out,
    int64_t numFeatures,
    int64_t firstRow,
    int64_t numRows,
    const TileConfig& config,
    float* sub) {
  // The tile's shape: fixed, or production's for this call.
  const auto [tileRows, tileCols] = config.budgetBytes > 0
      ? adaptiveShape(numRows, config.budgetBytes)
      : std::make_pair(config.rows, config.cols);

  for (int64_t r0 = 0; r0 < numRows; r0 += tileRows) {
    const auto rows = std::min(tileRows, numRows - r0);
    for (int64_t c0 = 0; c0 < numFeatures; c0 += tileCols) {
      const auto cols = std::min(tileCols, numFeatures - c0);

      // Stage the tile, prefetching ahead in staging order.
      for (int64_t cc = 0; cc < cols; cc++) {
        if (config.prefetchCols > 0) {
          auto aheadCol = c0 + cc + config.prefetchCols;
          auto aheadRow = r0;
          if (aheadCol >= numFeatures) {
            aheadCol -= numFeatures;
            aheadRow += tileRows;
          }
          if (aheadRow < numRows && aheadCol < numFeatures) {
            prefetchLines(
                in + aheadCol * inStride + firstRow + aheadRow,
                std::min(tileRows, numRows - aheadRow),
                config.prefetchLevel);
          }
        }
        std::memcpy(
            sub + cc * tileRows,
            in + (c0 + cc) * inStride + firstRow + r0,
            static_cast<size_t>(rows) * sizeof(float));
      }

      // Write it out.
      writeTile(
          sub,
          tileRows,
          rows,
          cols,
          out + (firstRow + r0) * numFeatures + c0,
          numFeatures);
    }
  }
}

// Avx2Tile's block transposes with ordinary stores: the production kernel
// without its streamed write-out.
struct Avx2TileOrdinaryStores : facebook::a11::detail::Avx2Tile {
  static void storeLine(uint8_t* dst, const uint8_t* src) {
    std::memcpy(dst, src, 64);
  }

  static void fenceStores() {}
};

// Which strategy a production-kernel rung runs.
enum ProdStrategy : int64_t {
  // Element-at-a-time transposes, ordinary stores.
  kProdScalar = 0,
  // 8x8 block transposes, ordinary stores.
  kProdSimdOrdinary = 1,
  // 8x8 block transposes, streamed whole lines: what production runs.
  kProdBest = 2,
};

// The production kernel over one call with 'TStrategy', reading each input
// column through a SourceView as production does.
template <typename TStrategy>
void prodTranspose(
    std::span<const facebook::a11::detail::SourceView<float>> columns,
    float* out,
    int64_t numFeatures,
    int64_t firstRow,
    int64_t numRows) {
  facebook::a11::detail::transposeRunsWith<TStrategy, float>(
      columns,
      out + firstRow * numFeatures,
      /*mask=*/nullptr,
      numFeatures,
      firstRow,
      numRows);
}

void prodTransposeWith(
    int64_t strategy,
    std::span<const facebook::a11::detail::SourceView<float>> columns,
    float* out,
    int64_t numFeatures,
    int64_t firstRow,
    int64_t numRows) {
  switch (strategy) {
    case kProdScalar:
      prodTranspose<facebook::a11::detail::ScalarTile>(
          columns, out, numFeatures, firstRow, numRows);
      break;
    case kProdSimdOrdinary:
      prodTranspose<Avx2TileOrdinaryStores>(
          columns, out, numFeatures, firstRow, numRows);
      break;
    default:
      prodTranspose<facebook::a11::detail::BestTile>(
          columns, out, numFeatures, firstRow, numRows);
      break;
  }
}

int64_t rowsPerCall() {
  return static_cast<int64_t>(FLAGS_rows_per_call);
}

void benchNaive(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [] { return NoScratch{}; },
      [&](const float* in, float* out, NoScratch&) {
        forEachCall(batch, rowsPerCall(), [&](int64_t first, int64_t rows) {
          naiveTranspose(in, batch, out, numFeatures, first, rows);
        });
      });
}

void benchTiled(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tileRows) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [&] { return std::vector<float>(tileRows * numFeatures); },
      [&](const float* in, float* out, std::vector<float>& tile) {
        forEachCall(batch, rowsPerCall(), [&](int64_t first, int64_t rows) {
          tile1DTranspose(
              in, batch, out, numFeatures, first, rows, tileRows, tile.data());
        });
      });
}

// A tile2d rung: the TileConfig fields.
void bench2D(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,

    int64_t tileRows,
    int64_t tileCols,
    int64_t budgetKb,
    int64_t prefetchCols,
    int64_t prefetchLevel) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  const TileConfig config{
      .rows = tileRows,
      .cols = tileCols,
      .budgetBytes = budgetKb * 1024,
      .prefetchCols = prefetchCols,
      .prefetchLevel = prefetchLevel};
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [&] { return std::vector<float>(config.stagingFloats()); },
      [&](const float* in, float* out, std::vector<float>& sub) {
        forEachCall(batch, rowsPerCall(), [&](int64_t first, int64_t rows) {
          tile2DTranspose(
              in, batch, out, numFeatures, first, rows, config, sub.data());
        });
      });
}

void benchProd(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t strategy) {
  using facebook::a11::detail::SourceView;
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [&] { return std::vector<SourceView<float>>(numFeatures); },
      [&](const float* in, float* out, std::vector<SourceView<float>>& views) {
        // One view per input column, as production builds them per input.
        for (int64_t c = 0; c < numFeatures; c++) {
          views[c] = SourceView<float>::clean(in + c * batch);
        }

        forEachCall(batch, rowsPerCall(), [&](int64_t first, int64_t rows) {
          prodTransposeWith(strategy, views, out, numFeatures, first, rows);
        });
      });
}

// Checks every rung against the expected output at a few shapes, including
// partial tiles and blocks and calls shorter than a tile.
void verifyLadder() {
  using facebook::a11::detail::SourceView;
  const int64_t batch = 128;
  for (const int64_t numFeatures : {7, 80, 83}) {
    std::vector<float> in(static_cast<size_t>(batch * numFeatures));
    for (int64_t i = 0; i < batch * numFeatures; i++) {
      in[i] = static_cast<float>(i);
    }
    std::vector<float> out(in.size());
    std::vector<SourceView<float>> views(numFeatures);
    for (int64_t c = 0; c < numFeatures; c++) {
      views[c] = SourceView<float>::clean(in.data() + c * batch);
    }

    for (const int64_t perCall : {0, 16, 37}) {
      auto check = [&](const char* name, auto&& transposeCall) {
        std::fill(out.begin(), out.end(), -1.0f);
        forEachCall(batch, perCall, transposeCall);
        int bad = 0;
        for (int64_t r = 0; r < batch && bad < 5; r++) {
          for (int64_t c = 0; c < numFeatures && bad < 5; c++) {
            const auto got = out[r * numFeatures + c];
            const auto want = in[c * batch + r];
            if (got != want) {
              printf(
                  "  %s MISMATCH (%ld,%ld): got %g want %g\n",
                  name,
                  r,
                  c,
                  got,
                  want);
              bad++;
            }
          }
        }
        printf(
            "%-16s F=%-4ld call=%-3ld %s\n",
            name,
            numFeatures,
            perCall,
            bad ? "FAIL" : "PASS");
      };

      check("naive", [&](int64_t first, int64_t rows) {
        naiveTranspose(in.data(), batch, out.data(), numFeatures, first, rows);
      });
      std::vector<float> tile(64 * numFeatures);
      check("tile1d", [&](int64_t first, int64_t rows) {
        tile1DTranspose(
            in.data(),
            batch,
            out.data(),
            numFeatures,
            first,
            rows,
            64,
            tile.data());
      });
      for (const auto& [name, config] :
           {std::make_pair("tile2d", TileConfig{}),
            std::make_pair(
                "prefetch L1",
                TileConfig{.prefetchCols = 8, .prefetchLevel = kPrefetchL1}),
            std::make_pair("prefetch L2", TileConfig{.prefetchCols = 8}),
            std::make_pair(
                "adaptive 16k",
                TileConfig{.budgetBytes = 16 << 10, .prefetchCols = 8}),
            std::make_pair(
                "adaptive 64k",
                TileConfig{.budgetBytes = 64 << 10, .prefetchCols = 8})}) {
        std::vector<float> sub(config.stagingFloats());
        check(name, [&](int64_t first, int64_t rows) {
          tile2DTranspose(
              in.data(),
              batch,
              out.data(),
              numFeatures,
              first,
              rows,
              config,
              sub.data());
        });
      }
      for (const auto& [name, strategy] :
           {std::make_pair("prod scalar", kProdScalar),
            std::make_pair("prod simd ord", kProdSimdOrdinary),
            std::make_pair("prod", kProdBest)}) {
        check(name, [&](int64_t first, int64_t rows) {
          prodTransposeWith(
              strategy, views, out.data(), numFeatures, first, rows);
        });
      }
    }
  }
}

// 2D cache-blocked transpose using an in-register 8x8 microkernel. Reads a
// tileRows x tileCols sub-block of the column-major input into an L1-resident
// staging buffer, transposes each 8x8 sub-tile entirely in registers, and
// writes tileCols-wide output-row segments back. Because the staging block fits
// L1, the strided transpose reads never leave cache (the pathology that caps
// the 1D kernel at large F). Each output cache line is written by exactly one
// tile, so with Stream=true the NT bursts hit the ideal write-once,
// no-write-allocate pattern.
//
// outStride must be a multiple of tileCols (and of 16) so each tileCols-wide
// burst stays cache-line aligned; the final column block spills into the row
// padding rather than the next row.
template <bool Stream>
void tiledTranspose2DReg(
    const float* in,
    float* out,
    int64_t batch,
    int64_t numFeatures,
    int64_t outStride,
    int64_t tileRows,
    int64_t tileCols,
    float* sub) {
  for (int64_t r0 = 0; r0 < batch; r0 += tileRows) {
    auto rows = std::min(tileRows, batch - r0);
    for (int64_t c0 = 0; c0 < numFeatures; c0 += tileCols) {
      auto cols = std::min(tileCols, numFeatures - c0);
      for (int64_t cc = 0; cc < cols; cc++) {
        std::memcpy(
            sub + cc * tileRows,
            in + (c0 + cc) * batch + r0,
            static_cast<size_t>(rows) * sizeof(float));
      }
      // tileRows and tileCols are multiples of 8 for every K we sweep, so the
      // block divides into whole 8x8 micro-tiles. The last block covers only
      // its real columns, rounded up to 8; the extra columns read stale
      // staging and land in the row padding.
      const auto cols8 = (cols + 7) & ~int64_t{7};
      for (int64_t r8 = 0; r8 + 8 <= rows; r8 += 8) {
        for (int64_t c8 = 0; c8 < cols8; c8 += 8) {
          __m256 v[8];
          for (int j = 0; j < 8; j++) {
            v[j] = _mm256_loadu_ps(sub + (c8 + j) * tileRows + r8);
          }
          transpose8x8(v);
          for (int i = 0; i < 8; i++) {
            float* dst = out + (r0 + r8 + i) * outStride + c0 + c8;
            if constexpr (Stream) {
              _mm256_stream_ps(dst, v[i]);
            } else {
              _mm256_storeu_ps(dst, v[i]);
            }
          }
        }
      }
    }
  }
  if constexpr (Stream) {
    _mm_sfence();
  }
}

// Same as tiledTranspose2DReg, plus software prefetch of upcoming input
// columns. The staging load reads tileCols columns that are batch*4 bytes apart
// -- too many independent strided streams for the hardware prefetcher to track
// -- so at large F it stalls on cold read misses well below DRAM bandwidth.
// Issuing _mm_prefetch `prefetchCols` columns ahead converts those demand
// misses into overlapped fetches, raising memory-level parallelism.
template <bool Stream>
void tiledTranspose2DRegPf(
    const float* in,
    float* out,
    int64_t batch,
    int64_t numFeatures,
    int64_t outStride,
    int64_t tileRows,
    int64_t tileCols,
    float* sub,
    int64_t prefetchCols) {
  for (int64_t r0 = 0; r0 < batch; r0 += tileRows) {
    auto rows = std::min(tileRows, batch - r0);
    for (int64_t c0 = 0; c0 < numFeatures; c0 += tileCols) {
      auto cols = std::min(tileCols, numFeatures - c0);
      for (int64_t cc = 0; cc < cols; cc++) {
        int64_t pfCol = c0 + cc + prefetchCols;
        if (pfCol < numFeatures) {
          // Prefetch every cache line of the upcoming column chunk into L1.
          const char* p =
              reinterpret_cast<const char*>(in + pfCol * batch + r0);
          for (int64_t b = 0; b < rows * static_cast<int64_t>(sizeof(float));
               b += 64) {
            _mm_prefetch(p + b, _MM_HINT_T0);
          }
        }
        std::memcpy(
            sub + cc * tileRows,
            in + (c0 + cc) * batch + r0,
            static_cast<size_t>(rows) * sizeof(float));
      }
      const auto cols8 = (cols + 7) & ~int64_t{7};
      for (int64_t r8 = 0; r8 + 8 <= rows; r8 += 8) {
        for (int64_t c8 = 0; c8 < cols8; c8 += 8) {
          __m256 v[8];
          for (int j = 0; j < 8; j++) {
            v[j] = _mm256_loadu_ps(sub + (c8 + j) * tileRows + r8);
          }
          transpose8x8(v);
          for (int i = 0; i < 8; i++) {
            float* dst = out + (r0 + r8 + i) * outStride + c0 + c8;
            if constexpr (Stream) {
              _mm256_stream_ps(dst, v[i]);
            } else {
              _mm256_storeu_ps(dst, v[i]);
            }
          }
        }
      }
    }
  }
  if constexpr (Stream) {
    _mm_sfence();
  }
}

// Banded register transpose: bands of `bandRows` rows spanning every feature,
// with no staging buffer. Each 8x8 block is loaded straight from 8 input
// columns, transposed in registers and stored to 8 output rows, so a band
// writes its `bandRows` output rows front to back -- `bandRows` sequential
// write streams, against the 64 interleaved ones of a 64-row 2D tile -- and
// reads bandRows*4 bytes of every column (one full line at 16 rows). Columns
// past the last feature are loaded from the last feature and land in the row
// padding. 'batch' and 'bandRows' must be multiples of 8. With Stream, every
// output line is finished by two consecutive column blocks, so a band keeps
// `bandRows` lines open in the write-combining buffers at a time.
template <bool Stream>
void bandTranspose(
    const float* in,
    float* out,
    int64_t batch,
    int64_t numFeatures,
    int64_t outStride,
    int64_t bandRows) {
  const auto cols8 = (numFeatures + 7) & ~int64_t{7};
  for (int64_t r0 = 0; r0 < batch; r0 += bandRows) {
    const auto rows = std::min(bandRows, batch - r0);
    for (int64_t c8 = 0; c8 < cols8; c8 += 8) {
      for (int64_t r8 = r0; r8 < r0 + rows; r8 += 8) {
        __m256 v[8];
        for (int64_t j = 0; j < 8; j++) {
          const auto col = std::min(c8 + j, numFeatures - 1);
          v[j] = _mm256_loadu_ps(in + col * batch + r8);
        }
        transpose8x8(v);
        for (int64_t i = 0; i < 8; i++) {
          float* dst = out + (r8 + i) * outStride + c8;
          if constexpr (Stream) {
            _mm256_stream_ps(dst, v[i]);
          } else {
            _mm256_storeu_ps(dst, v[i]);
          }
        }
      }
    }
  }
  if constexpr (Stream) {
    _mm_sfence();
  }
}

template <bool Stream>
void benchBandImpl(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t bandRows) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  const auto outStride = paddedStride(numFeatures);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [] { return NoScratch{}; },
      [&](const float* in, float* out, NoScratch&) {
        bandTranspose<Stream>(in, out, batch, numFeatures, outStride, bandRows);
      });
}

void benchBand(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t bandRows) {
  benchBandImpl<false>(counters, iterations, numFeatures, bandRows);
}

void benchBandStr(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t bandRows) {
  benchBandImpl<true>(counters, iterations, numFeatures, bandRows);
}

// Staged 1D transpose: transposes a band of `tileRows` rows into a
// cache-resident row-major staging block with 8x8 register transposes, then
// writes each finished output row in one run with 'mode'. Reads take
// tileRows*4 contiguous bytes per column, 8 columns at a time, while the
// destination is written in long sequential runs, which `rep movsb` and
// non-temporal stores can write without reading the destination first. The
// staging block is tileRows x numFeatures8 floats, so it fits L2 only while
// that stays under ~1 MB. 'batch' and 'tileRows' must be multiples of 8;
// columns past the last feature are loaded from the last feature and never
// written out.
void tiledTransposeStaged(
    const float* in,
    float* out,
    int64_t batch,
    int64_t numFeatures,
    int64_t outStride,
    int64_t tileRows,
    float* stage,
    int64_t mode) {
  const auto cols8 = (numFeatures + 7) & ~int64_t{7};
  const auto rowBytes = numFeatures * static_cast<int64_t>(sizeof(float));
  for (int64_t r0 = 0; r0 < batch; r0 += tileRows) {
    const auto rows = std::min(tileRows, batch - r0);

    // Transpose the band into the staging block, 8 columns at a time.
    for (int64_t c8 = 0; c8 < cols8; c8 += 8) {
      for (int64_t r8 = 0; r8 < rows; r8 += 8) {
        __m256 v[8];
        for (int64_t j = 0; j < 8; j++) {
          const auto col = std::min(c8 + j, numFeatures - 1);
          v[j] = _mm256_loadu_ps(in + col * batch + r0 + r8);
        }
        transpose8x8(v);
        for (int64_t i = 0; i < 8; i++) {
          _mm256_storeu_ps(stage + (r8 + i) * cols8 + c8, v[i]);
        }
      }
    }

    // Write the finished rows.
    for (int64_t r = 0; r < rows; r++) {
      writeRow(out + (r0 + r) * outStride, stage + r * cols8, rowBytes, mode);
    }
  }
  if (mode == kWriteNonTemporal) {
    _mm_sfence();
  }
}

void benchTiledStaged(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tileRows,
    int64_t mode) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  const auto outStride = paddedStride(numFeatures);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [&] { return std::vector<float>(tileRows * ((numFeatures + 7) & ~7)); },
      [&](const float* in, float* out, std::vector<float>& stage) {
        tiledTransposeStaged(
            in,
            out,
            batch,
            numFeatures,
            outStride,
            tileRows,
            stage.data(),
            mode);
      });
}

// Gathered staged transpose: the 2D tile's read side with the staged kernel's
// write side. For each band of `tileRows` rows and each group of
// `kGatherCols` features, copies every feature's tileRows-row chunk into an
// L1-resident column-major buffer, one feature at a time (a single read stream,
// as in the 1D tile), then transposes that buffer with 8x8 register transposes
// into a cache-resident row-major band. Once the band holds every feature, its
// rows are written out in full with 'mode'. With prefetchCols > 0, copying a
// feature first prefetches the chunk of the feature `prefetchCols` ahead: the
// chunks are too short for the hardware prefetcher to detect, but every address
// is known in advance. 'batch' and 'tileRows' must be multiples of 8; columns
// past the last feature land in the band's padding and are never written out.
constexpr int64_t kGatherCols = 64;

void tiledTransposeGathered(
    const float* in,
    float* out,
    int64_t batch,
    int64_t numFeatures,
    int64_t outStride,
    int64_t tileRows,
    float* gather,
    float* band,
    int64_t mode,
    int64_t prefetchCols) {
  const auto bandStride = (numFeatures + 7) & ~int64_t{7};
  const auto rowBytes = numFeatures * static_cast<int64_t>(sizeof(float));
  for (int64_t r0 = 0; r0 < batch; r0 += tileRows) {
    const auto rows = std::min(tileRows, batch - r0);
    for (int64_t c0 = 0; c0 < numFeatures; c0 += kGatherCols) {
      const auto cols = std::min(kGatherCols, numFeatures - c0);

      // Gather each feature's chunk, one feature at a time, prefetching the
      // chunk of the feature prefetchCols ahead.
      for (int64_t cc = 0; cc < cols; cc++) {
        const auto ahead = c0 + cc + prefetchCols;
        if (prefetchCols > 0 && ahead < numFeatures) {
          const auto* chunk =
              reinterpret_cast<const char*>(in + ahead * batch + r0);
          for (int64_t b = 0; b < rows * static_cast<int64_t>(sizeof(float));
               b += 64) {
            _mm_prefetch(chunk + b, _MM_HINT_T0);
          }
        }
        std::memcpy(
            gather + cc * tileRows,
            in + (c0 + cc) * batch + r0,
            static_cast<size_t>(rows) * sizeof(float));
      }

      // Transpose the gathered features into the band.
      const auto cols8 = (cols + 7) & ~int64_t{7};
      for (int64_t r8 = 0; r8 < rows; r8 += 8) {
        for (int64_t c8 = 0; c8 < cols8; c8 += 8) {
          __m256 v[8];
          for (int64_t j = 0; j < 8; j++) {
            v[j] = _mm256_loadu_ps(gather + (c8 + j) * tileRows + r8);
          }
          transpose8x8(v);
          for (int64_t i = 0; i < 8; i++) {
            _mm256_storeu_ps(band + (r8 + i) * bandStride + c0 + c8, v[i]);
          }
        }
      }
    }

    // Write the finished rows.
    for (int64_t r = 0; r < rows; r++) {
      writeRow(
          out + (r0 + r) * outStride, band + r * bandStride, rowBytes, mode);
    }
  }
  if (mode == kWriteNonTemporal) {
    _mm_sfence();
  }
}

// Scratch of the gathered kernels: the L1 gather buffer and two bands.
struct GatherScratch {
  std::vector<float> gather;
  std::vector<float> band0;
  std::vector<float> band1;
};

GatherScratch makeGatherScratch(int64_t tileRows, int64_t numFeatures) {
  const auto bandFloats = tileRows * ((numFeatures + 7) & ~int64_t{7});
  return GatherScratch{
      .gather = std::vector<float>(tileRows * kGatherCols),
      .band0 = std::vector<float>(bandFloats),
      .band1 = std::vector<float>(bandFloats)};
}

void benchGathered(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tileRows,
    int64_t mode,
    int64_t prefetchCols) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  const auto outStride = paddedStride(numFeatures);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [&] { return makeGatherScratch(tileRows, numFeatures); },
      [&](const float* in, float* out, GatherScratch& scratch) {
        tiledTransposeGathered(
            in,
            out,
            batch,
            numFeatures,
            outStride,
            tileRows,
            scratch.gather.data(),
            scratch.band0.data(),
            mode,
            prefetchCols);
      });
}

// Writes a finished band's rows to the output a piece at a time, so the
// write-out can be spread across the gather of the next band.
struct BandWriter {
  float* out{nullptr};
  const float* band{nullptr};
  int64_t outStride{0};
  int64_t bandStride{0};
  int64_t rowFloats{0};
  int64_t rows{0};
  int64_t mode{kWriteTemporal};
  // Floats written so far, counted row after row.
  int64_t pos{0};

  int64_t total() const {
    return rows * rowFloats;
  }

  // Writes up to 'floats' floats with 'mode', stopping at the end of the
  // current row so every piece starts at an aligned offset.
  void write(int64_t floats) {
    if (floats <= 0 || pos >= total()) {
      return;
    }
    const auto row = pos / rowFloats;
    const auto off = pos % rowFloats;
    const auto n = std::min(floats, rowFloats - off);
    writeRow(
        out + row * outStride + off,
        band + row * bandStride + off,
        n * static_cast<int64_t>(sizeof(float)),
        mode);
    pos += n;
  }

  // Writes everything still pending.
  void flush() {
    while (pos < total()) {
      write(total() - pos);
    }
  }

  // Requests ownership of the output lines 'aheadFloats' past the write
  // position, 'floats' of them, so the stores find them already owned.
  void prefetchForWrite(int64_t aheadFloats, int64_t floats) const {
    const auto target = pos + aheadFloats;
    if (target >= total()) {
      return;
    }
    const auto row = target / rowFloats;
    const auto off = target % rowFloats;
    const auto n = std::min(floats, rowFloats - off);
    const auto* line =
        reinterpret_cast<const char*>(out + row * outStride + off);
    for (int64_t b = 0; b < n * static_cast<int64_t>(sizeof(float)); b += 64) {
      asm volatile("prefetchw %0" : : "m"(line[b]));
    }
  }
};

// Pipelined gathered transpose: the gathered staged kernel with its two phases
// overlapped. While a band is gathered and transposed (reads), the previous
// band's rows are written out with 'mode' (writes), one piece of
// writeEvery*tileRows floats after every writeEvery features gathered, so
// reads and writes stay in flight together as in a plain copy. Two bands
// alternate in the staging buffers. With prefetchWriteChunks > 0 (ordinary
// stores only: prefetchw itself reads the line), each piece first requests
// ownership of the output lines that many pieces ahead. `rep movsb` skips the
// read-for-ownership only for pieces above ~512 bytes, so it wants a larger
// writeEvery. Same preconditions as tiledTransposeGathered.
void tiledTransposePipelined(
    const float* in,
    float* out,
    int64_t batch,
    int64_t numFeatures,
    int64_t outStride,
    int64_t tileRows,
    float* gather,
    float* band0,
    float* band1,
    int64_t prefetchCols,
    int64_t prefetchWriteChunks,
    int64_t mode,
    int64_t writeEvery) {
  const auto bandStride = (numFeatures + 7) & ~int64_t{7};
  const auto piece = writeEvery * tileRows;
  float* bands[2] = {band0, band1};
  BandWriter pending;
  for (int64_t r0 = 0, b = 0; r0 < batch; r0 += tileRows, b++) {
    const auto rows = std::min(tileRows, batch - r0);
    float* band = bands[b % 2];
    for (int64_t c0 = 0; c0 < numFeatures; c0 += kGatherCols) {
      const auto cols = std::min(kGatherCols, numFeatures - c0);

      // Gather each feature's chunk, prefetching the chunk prefetchCols ahead,
      // and write as many bytes of the previous band.
      for (int64_t cc = 0; cc < cols; cc++) {
        const auto ahead = c0 + cc + prefetchCols;
        if (prefetchCols > 0 && ahead < numFeatures) {
          const auto* chunk =
              reinterpret_cast<const char*>(in + ahead * batch + r0);
          for (int64_t b8 = 0; b8 < rows * static_cast<int64_t>(sizeof(float));
               b8 += 64) {
            _mm_prefetch(chunk + b8, _MM_HINT_T0);
          }
        }
        std::memcpy(
            gather + cc * tileRows,
            in + (c0 + cc) * batch + r0,
            static_cast<size_t>(rows) * sizeof(float));
        if ((c0 + cc + 1) % writeEvery == 0) {
          if (prefetchWriteChunks > 0) {
            pending.prefetchForWrite(prefetchWriteChunks * piece, piece);
          }
          pending.write(piece);
        }
      }

      // Transpose the gathered features into the band.
      const auto cols8 = (cols + 7) & ~int64_t{7};
      for (int64_t r8 = 0; r8 < rows; r8 += 8) {
        for (int64_t c8 = 0; c8 < cols8; c8 += 8) {
          __m256 v[8];
          for (int64_t j = 0; j < 8; j++) {
            v[j] = _mm256_loadu_ps(gather + (c8 + j) * tileRows + r8);
          }
          transpose8x8(v);
          for (int64_t i = 0; i < 8; i++) {
            _mm256_storeu_ps(band + (r8 + i) * bandStride + c0 + c8, v[i]);
          }
        }
      }
    }

    // Finish the previous band; this one becomes the band being written.
    pending.flush();
    pending = BandWriter{
        .out = out + r0 * outStride,
        .band = band,
        .outStride = outStride,
        .bandStride = bandStride,
        .rowFloats = numFeatures,
        .rows = rows,
        .mode = mode};
  }
  pending.flush();
  if (mode == kWriteNonTemporal) {
    _mm_sfence();
  }
}

void benchPipelined(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tileRows,
    int64_t prefetchCols,
    int64_t prefetchWriteChunks,
    int64_t mode,
    int64_t writeEvery) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  const auto outStride = paddedStride(numFeatures);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [&] { return makeGatherScratch(tileRows, numFeatures); },
      [&](const float* in, float* out, GatherScratch& scratch) {
        tiledTransposePipelined(
            in,
            out,
            batch,
            numFeatures,
            outStride,
            tileRows,
            scratch.gather.data(),
            scratch.band0.data(),
            scratch.band1.data(),
            prefetchCols,
            prefetchWriteChunks,
            mode,
            writeEvery);
      });
}

template <bool Stream>
void benchTiled2DRegImpl(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tile) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  const auto outStride = paddedStride(numFeatures);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [&] { return std::vector<float>(tile * tile); },
      [&](const float* in, float* out, std::vector<float>& sub) {
        tiledTranspose2DReg<Stream>(
            in, out, batch, numFeatures, outStride, tile, tile, sub.data());
      });
}

// Concrete wrappers: the benchmark-registration macro pastes the function name
// into an identifier, so it cannot take a template instantiation directly.
void benchTiled2DRegStr(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tile) {
  benchTiled2DRegImpl<true>(counters, iterations, numFeatures, tile);
}

// Rectangular-tile register transpose with optional software prefetch, over
// ordinary (Stream=false) or non-temporal (Stream=true) stores, for the NT and
// skinny-tall exploration below; the ladder's rungs above supersede it.
// Narrower tiles test the "skinny + tall" hypothesis: few columns and many rows
// cut the concurrent input read streams to `tileCols` -- so the hardware L2
// streamer (which tracks only ~16 streams) can cover them without software
// prefetch -- and lengthen each column read to tileRows*4 bytes. tileCols must
// be a multiple of 16 (one cache line) so writes stay full-line. prefetchCols=0
// disables software prefetch.
template <bool Stream>
void benchRectImpl(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tileRows,
    int64_t tileCols,
    int64_t prefetchCols) {
  const auto batch = static_cast<int64_t>(FLAGS_transpose_batch);
  const auto outStride = paddedStride(numFeatures);
  runTranspose(
      counters,
      iterations,
      numFeatures,
      [&] { return std::vector<float>(tileRows * tileCols); },
      [&](const float* in, float* out, std::vector<float>& sub) {
        if (prefetchCols > 0) {
          tiledTranspose2DRegPf<Stream>(
              in,
              out,
              batch,
              numFeatures,
              outStride,
              tileRows,
              tileCols,
              sub.data(),
              prefetchCols);
        } else {
          tiledTranspose2DReg<Stream>(
              in,
              out,
              batch,
              numFeatures,
              outStride,
              tileRows,
              tileCols,
              sub.data());
        }
      });
}

void benchRectOrd(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tileRows,
    int64_t tileCols,
    int64_t prefetchCols) {
  benchRectImpl<false>(
      counters, iterations, numFeatures, tileRows, tileCols, prefetchCols);
}

void benchRectStr(
    folly::UserCounters& counters,
    uint32_t iterations,
    int64_t numFeatures,
    int64_t tileRows,
    int64_t tileCols,
    int64_t prefetchCols) {
  benchRectImpl<true>(
      counters, iterations, numFeatures, tileRows, tileCols, prefetchCols);
}

// Correctness check for the 2D kernels, exercising a partial last column block
// and the row padding (F not a multiple of the tile width).
void verifyKernelsAt(int64_t numFeatures) {
  const int64_t batch = 128;
  const int64_t outStride = paddedStride(numFeatures);
  const int64_t tile = 64;
  std::vector<float> in(static_cast<size_t>(batch) * numFeatures);
  for (int64_t c = 0; c < numFeatures; c++) {
    for (int64_t r = 0; r < batch; r++) {
      in[c * batch + r] = static_cast<float>(c * batch + r);
    }
  }
  std::vector<float> sub(static_cast<size_t>(tile) * tile);
  auto* out = static_cast<float*>(
      std::aligned_alloc(64, sizeof(float) * batch * outStride));

  auto check = [&](const char* name, auto&& run) {
    std::fill(out, out + batch * outStride, -1.0f);
    run(out);
    int bad = 0;
    for (int64_t r = 0; r < batch && bad < 5; r++) {
      for (int64_t c = 0; c < numFeatures; c++) {
        float got = out[r * outStride + c];
        float want = in[c * batch + r];
        if (got != want) {
          printf(
              "  %s MISMATCH (%ld,%ld): got %g want %g\n",
              name,
              r,
              c,
              got,
              want);
          bad++;
        }
      }
    }
    printf("%-16s F=%-4ld %s\n", name, numFeatures, bad ? "FAIL" : "PASS");
  };

  check("2D reg ord", [&](float* o) {
    tiledTranspose2DReg<false>(
        in.data(), o, batch, numFeatures, outStride, tile, tile, sub.data());
  });
  check("2D reg stream", [&](float* o) {
    tiledTranspose2DReg<true>(
        in.data(), o, batch, numFeatures, outStride, tile, tile, sub.data());
  });
  check("reg pf ord", [&](float* o) {
    tiledTranspose2DRegPf<false>(
        in.data(), o, batch, numFeatures, outStride, tile, tile, sub.data(), 4);
  });
  check("reg pf stream", [&](float* o) {
    tiledTranspose2DRegPf<true>(
        in.data(), o, batch, numFeatures, outStride, tile, tile, sub.data(), 4);
  });
  for (const int64_t bandRows : {8, 16, 32}) {
    check("band", [&](float* o) {
      bandTranspose<false>(
          in.data(), o, batch, numFeatures, outStride, bandRows);
    });
    check("band stream", [&](float* o) {
      bandTranspose<true>(
          in.data(), o, batch, numFeatures, outStride, bandRows);
    });
  }
  std::vector<float> stage(
      static_cast<size_t>(tile) * ((numFeatures + 7) & ~7));
  for (const int64_t mode :
       {kWriteTemporal, kWriteStringCopy, kWriteNonTemporal}) {
    check("staged 1D", [&](float* o) {
      tiledTransposeStaged(
          in.data(),
          o,
          batch,
          numFeatures,
          outStride,
          tile,
          stage.data(),
          mode);
    });
  }
  std::vector<float> gather(static_cast<size_t>(tile) * kGatherCols);
  for (const int64_t mode : {kWriteTemporal, kWriteStringCopy}) {
    check("gathered staged", [&](float* o) {
      tiledTransposeGathered(
          in.data(),
          o,
          batch,
          numFeatures,
          outStride,
          tile,
          gather.data(),
          stage.data(),
          mode,
          /*prefetchCols=*/4);
    });
  }
  std::vector<float> band1(stage.size());
  struct PipelinedCase {
    int64_t prefetchWrite;
    int64_t mode;
    int64_t writeEvery;
  };
  for (const auto& c :
       {PipelinedCase{0, kWriteTemporal, 1},
        PipelinedCase{2, kWriteTemporal, 1},
        PipelinedCase{0, kWriteNonTemporal, 1},
        PipelinedCase{0, kWriteStringCopy, 16}}) {
    check("pipelined", [&](float* o) {
      tiledTransposePipelined(
          in.data(),
          o,
          batch,
          numFeatures,
          outStride,
          tile,
          gather.data(),
          stage.data(),
          band1.data(),
          /*prefetchCols=*/4,
          c.prefetchWrite,
          c.mode,
          c.writeEvery);
    });
  }
  std::free(out);
}

void verifyKernels() {
  verifyLadder();
  for (const int64_t numFeatures : {80, 83}) {
    verifyKernelsAt(numFeatures);
  }
}

// The ladder per feature count, with the column-major copies as in-run
// ceilings. Args after F for bench2D: tile rows, tile cols, tile budget in KB
// (0: fixed), prefetch distance in columns (0: none), prefetch level.
#define BENCH_LADDER(flabel, fval)                                          \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                           \
      benchColMajor, colmaj_##flabel, fval, kWriteTemporal)                 \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                           \
      benchColMajor, colmajMovsb_##flabel, fval, kWriteStringCopy)          \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchNaive, naive_##flabel, fval)          \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchTiled, tile1d_##flabel, fval, 64)     \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                           \
      bench2D, tile2d_##flabel, fval, 64, 64, 0, 0, 0)                      \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                           \
      benchProd, prodScalar_##flabel, fval, kProdScalar)                    \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                           \
      benchProd, prodSimdOrd_##flabel, fval, kProdSimdOrdinary)             \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchProd, prod_##flabel, fval, kProdBest) \
  BENCHMARK_DRAW_LINE();

BENCH_LADDER(10f, 10)
BENCH_LADDER(50f, 50)
BENCH_LADDER(100f, 100)
BENCH_LADDER(500f, 500)
BENCH_LADDER(1000f, 1000)
BENCH_LADDER(5000f, 5000)
BENCH_LADDER(10000f, 10000)

#undef BENCH_LADDER

// Side panel: the 1D tile height K, which must shrink as F grows for the
// K x F staging block to stay in L1.
#define BENCH_K_SWEEP(flabel, fval)                                    \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchTiled, K8_##flabel, fval, 8)     \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchTiled, K16_##flabel, fval, 16)   \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchTiled, K32_##flabel, fval, 32)   \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchTiled, K64_##flabel, fval, 64)   \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchTiled, K128_##flabel, fval, 128) \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchTiled, K256_##flabel, fval, 256) \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchTiled, K512_##flabel, fval, 512) \
  BENCHMARK_DRAW_LINE();

BENCH_K_SWEEP(10f, 10)
BENCH_K_SWEEP(50f, 50)
BENCH_K_SWEEP(100f, 100)
BENCH_K_SWEEP(500f, 500)
BENCH_K_SWEEP(1000f, 1000)
BENCH_K_SWEEP(5000f, 5000)
BENCH_K_SWEEP(10000f, 10000)

#undef BENCH_K_SWEEP

// Side panel: tile2d's prefetch distance in columns and cache level.
#define BENCH_PREFETCH_AT(flabel, fval, dist)                              \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                          \
      bench2D, pfL1d##dist##_##flabel, fval, 64, 64, 0, dist, kPrefetchL1) \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                          \
      bench2D, pfL2d##dist##_##flabel, fval, 64, 64, 0, dist, kPrefetchL2)

#define BENCH_PREFETCH(flabel, fval)  \
  BENCH_PREFETCH_AT(flabel, fval, 2)  \
  BENCH_PREFETCH_AT(flabel, fval, 4)  \
  BENCH_PREFETCH_AT(flabel, fval, 8)  \
  BENCH_PREFETCH_AT(flabel, fval, 16) \
  BENCH_PREFETCH_AT(flabel, fval, 32) \
  BENCHMARK_DRAW_LINE();

BENCH_PREFETCH(100f, 100)
BENCH_PREFETCH(1000f, 1000)
BENCH_PREFETCH(10000f, 10000)

#undef BENCH_PREFETCH
#undef BENCH_PREFETCH_AT

// Side panel: tile2d with production's adaptive shape, by tile budget, and
// production's prefetch.
#define BENCH_BUDGET(flabel, fval)                                 \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                  \
      bench2D, budget16k_##flabel, fval, 0, 0, 16, 8, kPrefetchL2) \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                  \
      bench2D, budget32k_##flabel, fval, 0, 0, 32, 8, kPrefetchL2) \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                  \
      bench2D, budget64k_##flabel, fval, 0, 0, 64, 8, kPrefetchL2) \
  BENCHMARK_DRAW_LINE();

BENCH_BUDGET(100f, 100)
BENCH_BUDGET(1000f, 1000)
BENCH_BUDGET(10000f, 10000)

#undef BENCH_BUDGET

// ---- Exploration
// --------------------------------------------------------------
//
// The kernels below write padded rows and transpose the whole batch per call,
// whatever --rows_per_call says.

// Staged 1D transpose per write mode (0 ordinary stores, 1 `rep movsb`, 2
// non-temporal stores) across band heights, to compare RFO-free write-outs.
#define BENCH_STAGED(flabel, fval, klabel, kval)                              \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                             \
      benchTiledStaged, klabel##ord_##flabel, fval, kval, kWriteTemporal)     \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                             \
      benchTiledStaged, klabel##movsb_##flabel, fval, kval, kWriteStringCopy) \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                             \
      benchTiledStaged, klabel##nt_##flabel, fval, kval, kWriteNonTemporal)

#define BENCH_STAGED_K(flabel, fval)                                         \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK32nt_##flabel, fval, 32, 8, 0, kWriteNonTemporal, 1) \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined,                                                        \
      pK32movsb_##flabel,                                                    \
      fval,                                                                  \
      32,                                                                    \
      8,                                                                     \
      0,                                                                     \
      kWriteStringCopy,                                                      \
      16)                                                                    \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK64nt_##flabel, fval, 64, 8, 0, kWriteNonTemporal, 1) \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined,                                                        \
      pK64movsb_##flabel,                                                    \
      fval,                                                                  \
      64,                                                                    \
      8,                                                                     \
      0,                                                                     \
      kWriteStringCopy,                                                      \
      16)                                                                    \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK32w0_##flabel, fval, 32, 8, 0, kWriteTemporal, 1)    \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK32w2_##flabel, fval, 32, 8, 2, kWriteTemporal, 1)    \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK64w0_##flabel, fval, 64, 8, 0, kWriteTemporal, 1)    \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK64w2_##flabel, fval, 64, 8, 2, kWriteTemporal, 1)    \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK64w4_##flabel, fval, 64, 8, 4, kWriteTemporal, 1)    \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK128w0_##flabel, fval, 128, 8, 0, kWriteTemporal, 1)  \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchPipelined, pK128w2_##flabel, fval, 128, 8, 2, kWriteTemporal, 1)  \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK32pf4_##flabel, fval, 32, kWriteTemporal, 4)          \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK32pf8_##flabel, fval, 32, kWriteTemporal, 8)          \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK32pf16_##flabel, fval, 32, kWriteTemporal, 16)        \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK64pf4_##flabel, fval, 64, kWriteTemporal, 4)          \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK64pf8_##flabel, fval, 64, kWriteTemporal, 8)          \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK64pf16_##flabel, fval, 64, kWriteTemporal, 16)        \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK128pf4_##flabel, fval, 128, kWriteTemporal, 4)        \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK128pf8_##flabel, fval, 128, kWriteTemporal, 8)        \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK128pf16_##flabel, fval, 128, kWriteTemporal, 16)      \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK32_##flabel, fval, 32, kWriteTemporal, 0)             \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK64_##flabel, fval, 64, kWriteTemporal, 0)             \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK128_##flabel, fval, 128, kWriteTemporal, 0)           \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK256_##flabel, fval, 256, kWriteTemporal, 0)           \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                            \
      benchGathered, gK128movsb_##flabel, fval, 128, kWriteStringCopy, 0)    \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchBand, band8_##flabel, fval, 8)         \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchBand, band16_##flabel, fval, 16)       \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchBand, band32_##flabel, fval, 32)       \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchBand, band64_##flabel, fval, 64)       \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchBandStr, band8_##flabel, fval, 8)      \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchBandStr, band16_##flabel, fval, 16)    \
  BENCH_STAGED(flabel, fval, K8, 8)                                          \
  BENCH_STAGED(flabel, fval, K16, 16)                                        \
  BENCH_STAGED(flabel, fval, K32, 32)                                        \
  BENCH_STAGED(flabel, fval, K64, 64)                                        \
  BENCH_STAGED(flabel, fval, K128, 128)                                      \
  BENCHMARK_DRAW_LINE();

BENCH_STAGED_K(10f, 10)
BENCH_STAGED_K(50f, 50)
BENCH_STAGED_K(100f, 100)
BENCH_STAGED_K(500f, 500)
BENCH_STAGED_K(1000f, 1000)
BENCH_STAGED_K(5000f, 5000)
BENCH_STAGED_K(10000f, 10000)

#undef BENCH_STAGED_K
#undef BENCH_STAGED

// Non-temporal counterparts of the 2D kernels, kept as a reference for the
// ordinary-store ladder above. Select or exclude them with --bm_regex='Str\('.
#define BENCH_NT(flabel, fval)                                                \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                             \
      benchTiled2DRegStr, tile2dK32_##flabel, fval, 32)                       \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                             \
      benchTiled2DRegStr, tile2dK64_##flabel, fval, 64)                       \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchRectStr, pf4_##flabel, fval, 64, 64, 4) \
  BENCHMARK_DRAW_LINE();

BENCH_NT(1000f, 1000)
BENCH_NT(5000f, 5000)
BENCH_NT(10000f, 10000)

#undef BENCH_NT

// Skinny-tall vs wide+prefetch experiment, over both store types. The wide
// control is 64x64 + pf4; the skinny-tall variants (tileCols=16, taller rows,
// NO software prefetch) test whether limiting input read streams to the L2
// streamer's budget (~16) lets hardware prefetch cover the reads on its own.
// The 256x16 + pf4 case checks whether cutting streams still helps even with
// prefetch on. Args: numFeatures, tileRows, tileCols, prefetchCols (0 = none).
#define BENCH_RECT(label, F, R, C, PF)                             \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchRectOrd, label, F, R, C, PF) \
  BENCHMARK_COUNTERS_NAMED_PARAM(benchRectStr, label, F, R, C, PF)

BENCH_RECT(rect64x64_pf4_5k, 4992, 64, 64, 4) // wide control
BENCH_RECT(rect128x16_nopf_5k, 4992, 128, 16, 0)
BENCH_RECT(rect256x16_nopf_5k, 4992, 256, 16, 0)
BENCH_RECT(rect512x16_nopf_5k, 4992, 512, 16, 0)
BENCH_RECT(rect256x16_pf4_5k, 4992, 256, 16, 4) // skinny + SW prefetch
BENCHMARK_DRAW_LINE();
BENCH_RECT(rect64x64_pf4_10k, 9984, 64, 64, 4) // wide control
BENCH_RECT(rect128x16_nopf_10k, 9984, 128, 16, 0)
BENCH_RECT(rect256x16_nopf_10k, 9984, 256, 16, 0)
BENCH_RECT(rect512x16_nopf_10k, 9984, 512, 16, 0)
BENCH_RECT(rect256x16_pf4_10k, 9984, 256, 16, 4) // skinny + SW prefetch

#undef BENCH_RECT

} // namespace
} // namespace facebook::a11::bench::paper

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  if (FLAGS_verify) {
    facebook::a11::bench::paper::verifyKernels();
    return 0;
  }
  folly::runBenchmarks();
  return 0;
}
