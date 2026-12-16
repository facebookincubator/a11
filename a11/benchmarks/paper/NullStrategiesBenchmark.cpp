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

// Paper benchmark: null-handling strategies for dense encoding (dense null
// patch and mask, Figure 2(b)).
//
// Bespoke, hand-coded kernels on raw float buffers (not the production encoder)
// so the null-handling strategies can be compared in isolation:
//   - baseline:  memcpy, no nulls (reference)
//   - naive:     single pass, branch-per-element, write value-or-zero
//   - sparse:    bulk memcpy, then patch only null positions via a branch-less
//                ctz-based bitmap scan (velox::bits::forEachUnsetBit)
//   - stream:    single-pass branch-less select with non-temporal (NT) stores
// each with and without a side presence mask, across three regimes, prefixed
// hot / cold / stream in the benchmark names:
//   - cache-resident (the inference regime)
//   - cold caches, temporal writes (the training regime)
//   - cold caches, non-temporal writes (reference only)
//
// Null positions follow row % 100 < nullPercent; nulls use the Velox convention
// (clear bit = null). Throughput counters are on value-tensor (input) bytes, so
// a side mask shows up as reduced throughput rather than inflating it.
//
// Run (see run_paper_benchmarks.sh for the measurement setup):
//   buck run @//mode/opt //a11/benchmarks/paper:null_strategies_benchmark \
//       -- --bm_mode=adaptive --bm_max_secs=25 --null_batch=4096

#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include <folly/Benchmark.h>
#include <folly/init/Init.h>

#include "a11/benchmarks/paper/PaperBenchUtils.h"
#include "velox/common/base/BitUtil.h"

DEFINE_uint32(
    null_batch,
    4096,
    "Rows per buffer. Must be a multiple of 16, since the streaming kernels "
    "issue 64B-aligned, full-line non-temporal writes.");

namespace facebook::a11::bench::paper {
namespace {

// Pools of source, destination, and mask buffers + a shared null bitmap. Each
// pool spans a working set larger than L3 so every iteration reads AND writes
// cache-cold memory, matching production where the encoder streams over freshly
// arrived batches into freshly allocated output tensors (cold dst incurs the
// write-allocate penalty). The null pattern (row % 100 < nullPercent) is
// identical across batches, so a single bitmap is shared. Each iteration pairs
// srcs[k], dsts[k], masks[k] so neither side stays cache-resident.
struct NullPool {
  int64_t batchSize;
  std::vector<std::vector<float>> srcs;
  // Scratch output buffers, mutable so benchmarks can write through the const
  // pool reference. Pooled (working set > L3) so writes hit cold memory.
  mutable std::vector<std::vector<float>> dsts;
  mutable std::vector<std::vector<uint8_t>> masks;
  // 64B-aligned output buffers for the non-temporal (streaming) store variant,
  // which requires alignment and full-line writes.
  mutable std::vector<float*> streamDsts;
  std::vector<uint64_t> nullBitmap;
  bool mayHaveNulls;
};

const NullPool& getNullPool(int nullPercent) {
  static auto& pools = *new std::map<int, NullPool>();
  auto it = pools.find(nullPercent);
  if (it != pools.end()) {
    return it->second;
  }

  CHECK_EQ(FLAGS_null_batch % 16, 0) << "--null_batch must be a multiple of 16";
  auto& pool = pools[nullPercent];
  pool.batchSize = FLAGS_null_batch;
  pool.mayHaveNulls = nullPercent > 0;

  auto numWords = (pool.batchSize + 63) / 64;
  pool.nullBitmap.assign(numWords, ~0ULL);
  for (int64_t i = 0; i < pool.batchSize; i++) {
    if (nullPercent > 0 && (i % 100) < nullPercent) {
      // Clear bit = null in Velox convention.
      pool.nullBitmap[i / 64] &= ~(1ULL << (i % 64));
    }
  }

  auto count = coldPoolCount(pool.batchSize * sizeof(float));
  pool.srcs.reserve(count);
  pool.dsts.reserve(count);
  pool.masks.reserve(count);
  pool.streamDsts.reserve(count);
  for (int64_t n = 0; n < count; n++) {
    std::vector<float> src(pool.batchSize);
    for (int64_t i = 0; i < pool.batchSize; i++) {
      src[i] = static_cast<float>(n * pool.batchSize + i);
    }
    pool.srcs.push_back(std::move(src));
    pool.dsts.emplace_back(pool.batchSize);
    pool.masks.emplace_back(pool.batchSize);
    // aligned_alloc requires size to be a multiple of the alignment, which
    // --null_batch guarantees.
    auto* aligned = static_cast<float*>(
        std::aligned_alloc(64, pool.batchSize * sizeof(float)));
    std::memset(aligned, 0, pool.batchSize * sizeof(float)); // fault in pages
    pool.streamDsts.push_back(aligned);
  }
  return pool;
}

// ============================================================================
// Cold caches, temporal writes (the training regime).
// Each timed iteration sweeps the full >L3 pool so every buffer is cold.
// ============================================================================

// memcpy, no nulls -- the cold copy reference.
void nullBaseline(folly::UserCounters& counters, uint32_t iterations, int) {
  auto& pool = getNullPool(0);
  auto n = pool.srcs.size();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      std::memcpy(
          pool.dsts[k].data(),
          pool.srcs[k].data(),
          pool.batchSize * sizeof(float));
    }
    folly::doNotOptimizeAway(pool.dsts[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Naive single-pass -- check each element, copy or zero.
void nullNaiveNoMask(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      auto& src = pool.srcs[k];
      auto& dst = pool.dsts[k];
      for (int64_t j = 0; j < pool.batchSize; j++) {
        bool isNull = !(pool.nullBitmap[j / 64] & (1ULL << (j % 64)));
        dst[j] = isNull ? 0.0f : src[j];
      }
    }
    folly::doNotOptimizeAway(pool.dsts[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Naive single-pass with mask -- check each element, copy or zero, write mask.
void nullNaiveMask(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      auto& src = pool.srcs[k];
      auto& dst = pool.dsts[k];
      auto& mask = pool.masks[k];
      for (int64_t j = 0; j < pool.batchSize; j++) {
        bool isNull = !(pool.nullBitmap[j / 64] & (1ULL << (j % 64)));
        dst[j] = isNull ? 0.0f : src[j];
        mask[j] = isNull ? 0 : 1;
      }
    }
    folly::doNotOptimizeAway(pool.dsts[0][0]);
    folly::doNotOptimizeAway(pool.masks[0][0]);
  }
  // Throughput on INPUT bytes (value tensor) only, so the mask output shows up
  // as reduced throughput rather than inflating it.
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Sparse patching, no mask -- bulk memcpy then patch only null positions via a
// branch-less ctz-based bitmap scan. Skips the scan entirely when there are no
// nulls (matching the encoder's DecodedVector::mayHaveNulls() fast path).
void nullSparseNoMask(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      auto& src = pool.srcs[k];
      auto& dst = pool.dsts[k];
      std::memcpy(dst.data(), src.data(), pool.batchSize * sizeof(float));
      if (pool.mayHaveNulls) {
        velox::bits::forEachUnsetBit(
            pool.nullBitmap.data(), 0, pool.batchSize, [&](int32_t idx) {
              dst[idx] = 0.0f;
            });
      }
    }
    folly::doNotOptimizeAway(pool.dsts[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Sparse patching with mask -- bulk memcpy + mask fill, then patch nulls. A
// nullable column always materializes the mask (all-valid when there are no
// nulls this batch); only the patch is conditional.
void nullSparseMask(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      auto& src = pool.srcs[k];
      auto& dst = pool.dsts[k];
      auto& mask = pool.masks[k];
      std::memcpy(dst.data(), src.data(), pool.batchSize * sizeof(float));
      std::memset(mask.data(), 1, pool.batchSize);
      if (pool.mayHaveNulls) {
        velox::bits::forEachUnsetBit(
            pool.nullBitmap.data(), 0, pool.batchSize, [&](int32_t idx) {
              dst[idx] = 0.0f;
              mask[idx] = 0;
            });
      }
    }
    folly::doNotOptimizeAway(pool.dsts[0][0]);
    folly::doNotOptimizeAway(pool.masks[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Streaming single-pass, no mask -- read src, branch-less-zero null lanes, and
// non-temporal-store the result. NT (movnt) stores write through
// write-combining buffers straight to memory, bypassing the read-for-ownership
// ordinary cold writes pay. One read stream + one write stream, no second pass.
// Shown in the temporal group as the streaming reference; the full streaming
// sweep is below.
void nullStreamNoMask(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  const __m256i laneBits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const uint64_t* bitmap = pool.nullBitmap.data();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      const float* s = pool.srcs[k].data();
      float* dst = pool.streamDsts[k];
      if (!pool.mayHaveNulls) {
        for (int64_t j = 0; j < pool.batchSize; j += 8) {
          _mm256_stream_ps(dst + j, _mm256_loadu_ps(s + j));
        }
      } else {
        for (int64_t j = 0; j < pool.batchSize; j += 8) {
          // 8 elements always fall within one 64-bit bitmap word (64 % 8 == 0).
          auto validByte =
              static_cast<int>((bitmap[j / 64] >> (j % 64)) & 0xFFu);
          __m256i laneMask =
              _mm256_and_si256(_mm256_set1_epi32(validByte), laneBits);
          laneMask = _mm256_cmpeq_epi32(laneMask, laneBits);
          __m256 v = _mm256_loadu_ps(s + j);
          v = _mm256_and_ps(
              v, _mm256_castsi256_ps(laneMask)); // zero null lanes
          _mm256_stream_ps(dst + j, v);
        }
      }
    }
    _mm_sfence(); // make NT stores visible before the buffer is handed off
    folly::doNotOptimizeAway(pool.streamDsts[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// ============================================================================
// Cold caches, non-temporal (streaming) writes (reference only).
// Mirror the temporal kernels but write the value buffer with movnt stores. NT
// stores bypass the read-for-ownership the temporal cold writes pay (2N vs 3N
// traffic), so the no-null copy is faster -- but NT also evicts the
// destination, so the bulk-copy-then-patch strategy loses the warm second pass
// it relied on: its patch becomes a cold scattered RFO.
// ============================================================================

// Streaming copy baseline -- NT store, no nulls.
void nullStreamCopyCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int) {
  auto& pool = getNullPool(0);
  auto n = pool.srcs.size();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      const float* s = pool.srcs[k].data();
      float* dst = pool.streamDsts[k];
      for (int64_t j = 0; j < pool.batchSize; j += 8) {
        _mm256_stream_ps(dst + j, _mm256_loadu_ps(s + j));
      }
    }
    _mm_sfence();
    folly::doNotOptimizeAway(pool.streamDsts[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Streaming single-pass select -- branch-less-zero null lanes, NT store. One
// read stream + one write stream, write-once: the natural streaming kernel.
void nullStreamSelectCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  const __m256i laneBits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const uint64_t* bitmap = pool.nullBitmap.data();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      const float* s = pool.srcs[k].data();
      float* dst = pool.streamDsts[k];
      if (!pool.mayHaveNulls) {
        for (int64_t j = 0; j < pool.batchSize; j += 8) {
          _mm256_stream_ps(dst + j, _mm256_loadu_ps(s + j));
        }
      } else {
        for (int64_t j = 0; j < pool.batchSize; j += 8) {
          auto validByte =
              static_cast<int>((bitmap[j / 64] >> (j % 64)) & 0xFFu);
          __m256i laneMask =
              _mm256_and_si256(_mm256_set1_epi32(validByte), laneBits);
          laneMask = _mm256_cmpeq_epi32(laneMask, laneBits);
          __m256 v = _mm256_loadu_ps(s + j);
          v = _mm256_and_ps(v, _mm256_castsi256_ps(laneMask));
          _mm256_stream_ps(dst + j, v);
        }
      }
    }
    _mm_sfence();
    folly::doNotOptimizeAway(pool.streamDsts[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Streaming single-pass select WITH mask -- same fused pass as above, but also
// emits the presence mask inline (NT value store + per-element mask byte). The
// single pass produces the mask alongside the value -- the natural way to add a
// mask under streaming -- contrast with the patch + separate mask variant.
void nullStreamSelectMaskCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  const __m256i laneBits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const uint64_t* bitmap = pool.nullBitmap.data();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      const float* s = pool.srcs[k].data();
      float* dst = pool.streamDsts[k];
      uint8_t* mask = pool.masks[k].data();
      if (!pool.mayHaveNulls) {
        for (int64_t j = 0; j < pool.batchSize; j += 8) {
          _mm256_stream_ps(dst + j, _mm256_loadu_ps(s + j));
        }
        std::memset(mask, 1, pool.batchSize);
      } else {
        for (int64_t j = 0; j < pool.batchSize; j += 8) {
          auto validByte =
              static_cast<int>((bitmap[j / 64] >> (j % 64)) & 0xFFu);
          __m256i laneMask =
              _mm256_and_si256(_mm256_set1_epi32(validByte), laneBits);
          laneMask = _mm256_cmpeq_epi32(laneMask, laneBits);
          __m256 v = _mm256_loadu_ps(s + j);
          v = _mm256_and_ps(v, _mm256_castsi256_ps(laneMask));
          _mm256_stream_ps(dst + j, v);
          for (int b = 0; b < 8; b++) {
            mask[j + b] = static_cast<uint8_t>((validByte >> b) & 1);
          }
        }
      }
    }
    _mm_sfence();
    folly::doNotOptimizeAway(pool.streamDsts[0][0]);
    folly::doNotOptimizeAway(pool.masks[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Streaming bulk copy then patch -- NT copy evicts dst, so the patch pass
// writes cold (RFO) scattered stores; the two-pass trick loses its warm second
// pass under NT, and an sfence is required between the passes.
void nullStreamPatchCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      const float* s = pool.srcs[k].data();
      float* dst = pool.streamDsts[k];
      for (int64_t j = 0; j < pool.batchSize; j += 8) {
        _mm256_stream_ps(dst + j, _mm256_loadu_ps(s + j));
      }
      _mm_sfence(); // NT copy must land before the same buffer is patched
      if (pool.mayHaveNulls) {
        velox::bits::forEachUnsetBit(
            pool.nullBitmap.data(), 0, pool.batchSize, [&](int32_t idx) {
              dst[idx] = 0.0f;
            });
      }
    }
    folly::doNotOptimizeAway(pool.streamDsts[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// Streaming bulk copy + mask, then patch -- as above plus a separate cold mask
// output (memset + patch). The mask is excluded from the throughput metric
// (input bytes only) so it shows up as reduced throughput.
void nullStreamPatchMaskCold(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  auto n = pool.srcs.size();
  for (uint32_t it = 0; it < iterations; it++) {
    for (size_t k = 0; k < n; k++) {
      const float* s = pool.srcs[k].data();
      float* dst = pool.streamDsts[k];
      auto& mask = pool.masks[k];
      for (int64_t j = 0; j < pool.batchSize; j += 8) {
        _mm256_stream_ps(dst + j, _mm256_loadu_ps(s + j));
      }
      _mm_sfence();
      std::memset(mask.data(), 1, pool.batchSize);
      if (pool.mayHaveNulls) {
        velox::bits::forEachUnsetBit(
            pool.nullBitmap.data(), 0, pool.batchSize, [&](int32_t idx) {
              dst[idx] = 0.0f;
              mask[idx] = 0;
            });
      }
    }
    folly::doNotOptimizeAway(pool.streamDsts[0][0]);
    folly::doNotOptimizeAway(pool.masks[0][0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float) * n);
}

// ============================================================================
// Cache-resident / hot (the inference regime).
// Pin a single source/destination/mask buffer and repeat the strategy, so all
// data stays in cache. In cache the work is compute-bound, so the choice of
// null-handling algorithm dominates -- exposing the branch-misprediction cost
// the cold regime hides behind memory stalls.
// ============================================================================

void nullBaselineHot(folly::UserCounters& counters, uint32_t iterations, int) {
  auto& pool = getNullPool(0);
  const float* src = pool.srcs[0].data();
  float* dst = pool.dsts[0].data();
  for (uint32_t i = 0; i < iterations; i++) {
    std::memcpy(dst, src, pool.batchSize * sizeof(float));
    folly::doNotOptimizeAway(dst[0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float));
}

void nullNaiveHot(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  const float* src = pool.srcs[0].data();
  float* dst = pool.dsts[0].data();
  for (uint32_t i = 0; i < iterations; i++) {
    for (int64_t j = 0; j < pool.batchSize; j++) {
      bool isNull = !(pool.nullBitmap[j / 64] & (1ULL << (j % 64)));
      dst[j] = isNull ? 0.0f : src[j];
    }
    folly::doNotOptimizeAway(dst[0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float));
}

void nullNaiveMaskHot(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  const float* src = pool.srcs[0].data();
  float* dst = pool.dsts[0].data();
  uint8_t* mask = pool.masks[0].data();
  for (uint32_t i = 0; i < iterations; i++) {
    for (int64_t j = 0; j < pool.batchSize; j++) {
      bool isNull = !(pool.nullBitmap[j / 64] & (1ULL << (j % 64)));
      dst[j] = isNull ? 0.0f : src[j];
      mask[j] = isNull ? 0 : 1;
    }
    folly::doNotOptimizeAway(dst[0]);
    folly::doNotOptimizeAway(mask[0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float));
}

void nullSparseHot(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  const float* src = pool.srcs[0].data();
  float* dst = pool.dsts[0].data();
  for (uint32_t i = 0; i < iterations; i++) {
    std::memcpy(dst, src, pool.batchSize * sizeof(float));
    if (pool.mayHaveNulls) {
      velox::bits::forEachUnsetBit(
          pool.nullBitmap.data(), 0, pool.batchSize, [&](int32_t idx) {
            dst[idx] = 0.0f;
          });
    }
    folly::doNotOptimizeAway(dst[0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float));
}

void nullSparseMaskHot(
    folly::UserCounters& counters,
    uint32_t iterations,
    int nullPercent) {
  auto& pool = getNullPool(nullPercent);
  const float* src = pool.srcs[0].data();
  float* dst = pool.dsts[0].data();
  uint8_t* mask = pool.masks[0].data();
  for (uint32_t i = 0; i < iterations; i++) {
    std::memcpy(dst, src, pool.batchSize * sizeof(float));
    std::memset(mask, 1, pool.batchSize);
    if (pool.mayHaveNulls) {
      velox::bits::forEachUnsetBit(
          pool.nullBitmap.data(), 0, pool.batchSize, [&](int32_t idx) {
            dst[idx] = 0.0f;
            mask[idx] = 0;
          });
    }
    folly::doNotOptimizeAway(dst[0]);
    folly::doNotOptimizeAway(mask[0]);
  }
  setBytesPerIter(counters, pool.batchSize * sizeof(float));
}

// ----------------------------------------------------------------------------
// Registration: each strategy across null ratios 0/1/5/20/50%.
//
// Each regime's baseline (the copy ceiling at that ratio) is registered as an
// absolute BENCHMARK_COUNTERS_NAMED_PARAM, and the strategy kernels that follow
// it are registered relative to it, so folly populates the "relative" column
// with each strategy's throughput as a percentage of the baseline copy (e.g. a
// naive loop ~25x slower shows ~4%). folly ships BENCHMARK_COUNTERS_NAMED_PARAM
// and BENCHMARK_RELATIVE_NAMED_PARAM but no macro that is both counters and
// relative; the macro below composes them by giving the counters registration a
// "%"-prefixed display name, which folly's printer treats as relative to the
// preceding absolute (baseline) entry while still printing the B/iter counter.
// ----------------------------------------------------------------------------

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(name, param_name, ...)     \
  BENCHMARK_IMPL_COUNTERS(                                                 \
      FB_CONCATENATE(name, FB_CONCATENATE(_, param_name)),                 \
      "%" FOLLY_PP_STRINGIZE(name) "(" FOLLY_PP_STRINGIZE(param_name) ")", \
      counters,                                                            \
      iters,                                                               \
      unsigned,                                                            \
      iters) {                                                             \
    name(counters, iters, ##__VA_ARGS__);                                  \
  }

// Cache-resident (hot). Baseline absolute; strategies relative to it.
#define BENCH_NULL_HOT(nullLabel, nullVal)                   \
  BENCHMARK_COUNTERS_NAMED_PARAM(                            \
      nullBaselineHot, hotBaseline_##nullLabel, nullVal)     \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                   \
      nullNaiveHot, hotNaive_##nullLabel, nullVal)           \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                   \
      nullNaiveMaskHot, hotNaiveMask_##nullLabel, nullVal)   \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                   \
      nullSparseHot, hotSparse_##nullLabel, nullVal)         \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                   \
      nullSparseMaskHot, hotSparseMask_##nullLabel, nullVal) \
  BENCHMARK_DRAW_LINE();

BENCH_NULL_HOT(0pct, 0)
BENCH_NULL_HOT(1pct, 1)
BENCH_NULL_HOT(5pct, 5)
BENCH_NULL_HOT(20pct, 20)
BENCH_NULL_HOT(50pct, 50)

#undef BENCH_NULL_HOT

BENCHMARK_DRAW_LINE();
BENCHMARK_DRAW_LINE();

// Cold caches, temporal writes. Labels are cold-prefixed so the
// regime group is explicit in the output (folly drops BENCHMARK_DRAW_LINE
// separators when all benchmarks carry counters, so the prefix is what
// visually groups the three regimes: hot* / cold* / stream*).
#define BENCH_NULL(nullLabel, nullVal)                         \
  BENCHMARK_COUNTERS_NAMED_PARAM(                              \
      nullBaseline, coldBaseline_##nullLabel, nullVal)         \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                     \
      nullNaiveNoMask, coldNaiveNoMask_##nullLabel, nullVal)   \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                     \
      nullNaiveMask, coldNaiveMask_##nullLabel, nullVal)       \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                     \
      nullSparseNoMask, coldSparseNoMask_##nullLabel, nullVal) \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                     \
      nullSparseMask, coldSparseMask_##nullLabel, nullVal)     \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                     \
      nullStreamNoMask, coldStreamNoMask_##nullLabel, nullVal) \
  BENCHMARK_DRAW_LINE();

BENCH_NULL(0pct, 0)
BENCH_NULL(1pct, 1)
BENCH_NULL(5pct, 5)
BENCH_NULL(20pct, 20)
BENCH_NULL(50pct, 50)

#undef BENCH_NULL

BENCHMARK_DRAW_LINE();
BENCHMARK_DRAW_LINE();

// Cold caches, non-temporal (streaming) writes (reference only).
#define BENCH_NULL_STREAM(nullLabel, nullVal)                          \
  BENCHMARK_COUNTERS_NAMED_PARAM(                                      \
      nullStreamCopyCold, streamCopy_##nullLabel, nullVal)             \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                             \
      nullStreamSelectCold, streamSelect_##nullLabel, nullVal)         \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                             \
      nullStreamSelectMaskCold, streamSelectMask_##nullLabel, nullVal) \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                             \
      nullStreamPatchCold, streamPatch_##nullLabel, nullVal)           \
  BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM(                             \
      nullStreamPatchMaskCold, streamPatchMask_##nullLabel, nullVal)   \
  BENCHMARK_DRAW_LINE();

BENCH_NULL_STREAM(0pct, 0)
BENCH_NULL_STREAM(1pct, 1)
BENCH_NULL_STREAM(5pct, 5)
BENCH_NULL_STREAM(20pct, 20)
BENCH_NULL_STREAM(50pct, 50)

#undef BENCH_NULL_STREAM
#undef BENCHMARK_COUNTERS_RELATIVE_NAMED_PARAM

} // namespace
} // namespace facebook::a11::bench::paper

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  folly::runBenchmarks();
  return 0;
}
