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

// Shared utilities for a11 encoder benchmarks.
//
// Provides null mode helpers, memory pool/VectorMaker singletons, feature ID
// generation, data vector generators, and the a11 encoder runner. Used by
// the encoder benchmarks.

#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <ATen/core/ivalue.h>
#include <folly/Benchmark.h>
#include <folly/CPortability.h>
#include <gflags/gflags.h>

#include "a11/Exceptions.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/VectorTestUtils.h"
#include "velox/common/memory/Memory.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/tests/utils/VectorMaker.h"

// Working-set size (MB) for the cold input pool / output arena; each benchmark
// binary that uses getVectorPool/getColdArena defines it. Should exceed L3.
DECLARE_uint32(working_set_mb);

namespace facebook::a11::bench {

using velox::vector_size_t;

// ---------------------------------------------------------------------------
// Null modes.
// ---------------------------------------------------------------------------

// NONE/SOME/MOST apply to any index (outer rows or inner values). SOME_CLUMPY
// clusters nulls at event boundaries and is only valid for inner event-value
// nulls -- it needs the event length (see nullFuncFor /
// makeSequenceEventVector).
enum class NullMode { NONE, SOME, MOST, ALL, SOME_CLUMPY };

// Multi-feature dense input vector kind.
enum class DenseInput { Row, RowDouble, RowDict, RowDictDict, Map };

using NullFunc = std::function<bool(vector_size_t)>;

// 'rowLength' is only used by SOME_CLUMPY (the event length); other modes
// ignore it. SOME_CLUMPY nulls element 0 of every 10th event, leaving most
// events fully clean -- unlike SOME, which spreads nulls uniformly so nearly
// every event is dirty.
inline NullFunc nullFuncFor(NullMode mode, uint32_t rowLength = 0) {
  switch (mode) {
    case NullMode::NONE:
      return nullptr;
    case NullMode::SOME:
      return velox::test::VectorMaker::nullEvery(7);
    case NullMode::MOST:
      return [](vector_size_t row) { return row % 10 != 0; };
    case NullMode::ALL:
      // Entirely-null columns are the majority shape on a captured session,
      // and they are the one the adapter answers without reading anything:
      // no values buffer, no bitmap, and a memset rather than a copy.
      return [](vector_size_t) { return true; };
    case NullMode::SOME_CLUMPY:
      A11_CHECK_GT(rowLength, 0u);
      return [rowLength](vector_size_t i) {
        auto idx = static_cast<uint32_t>(i);
        return (idx / rowLength) % 10 == 0 && idx % rowLength == 0;
      };
  }
  return nullptr;
}

inline bool isNullRow(vector_size_t row, NullMode mode) {
  switch (mode) {
    case NullMode::NONE:
      return false;
    case NullMode::SOME:
      return row % 7 == 0;
    case NullMode::MOST:
      return row % 10 != 0;
    case NullMode::ALL:
      return true;
    case NullMode::SOME_CLUMPY:
      A11_FAIL("SOME_CLUMPY is only valid for inner event-value nulls");
  }
  return false;
}

inline std::vector<vector_size_t> getNullRows(
    uint32_t batchSize,
    NullMode mode) {
  std::vector<vector_size_t> rows;
  if (mode == NullMode::NONE) {
    return rows;
  }
  for (uint32_t i = 0; i < batchSize; ++i) {
    if (isNullRow(i, mode)) {
      rows.push_back(i);
    }
  }
  return rows;
}

inline uint32_t nonNullCount(uint32_t batchSize, NullMode mode) {
  if (mode == NullMode::NONE) {
    return batchSize;
  }
  uint32_t count = 0;
  for (uint32_t i = 0; i < batchSize; ++i) {
    if (!isNullRow(i, mode)) {
      ++count;
    }
  }
  return count;
}

// ---------------------------------------------------------------------------
// Pool, VectorMaker, feature IDs.
// ---------------------------------------------------------------------------

// FOLLY_EXPORT puts these singletons on the dynamic symbol table so the
// dynamic linker dedups the static locals across DSOs (avoids multiple pools /
// makers in dev mode under -fvisibility-inlines-hidden).
FOLLY_EXPORT inline std::shared_ptr<velox::memory::MemoryPool> getPool() {
  static auto pool = velox::memory::memoryManager()->addLeafPool("bench");
  return pool;
}

FOLLY_EXPORT inline velox::test::VectorMaker& getMaker() {
  static velox::test::VectorMaker maker(getPool().get());
  return maker;
}

inline std::vector<int64_t> featureIds(uint32_t numFeatures) {
  std::vector<int64_t> ids(numFeatures);
  std::iota(ids.begin(), ids.end(), 1);
  return ids;
}

// Dictionary indices that scramble `size` rows: a permutation, so every base
// row stays reachable and the gather is not cache-friendly by accident.
inline velox::BufferPtr scrambledIndices(vector_size_t size) {
  auto indices =
      velox::AlignedBuffer::allocate<vector_size_t>(size, getPool().get());
  auto* rawIndices = indices->asMutable<vector_size_t>();
  for (vector_size_t i = 0; i < size; ++i) {
    rawIndices[i] = static_cast<vector_size_t>(
        (static_cast<uint64_t>(i) * 2654435761ull) %
        static_cast<uint64_t>(size));
  }
  return indices;
}

// A null buffer of `size` rows with every `n`th row null.
inline velox::BufferPtr nullsEvery(vector_size_t size, vector_size_t n) {
  auto nulls = velox::allocateNulls(size, getPool().get());
  auto* rawNulls = nulls->asMutable<uint64_t>();
  for (vector_size_t i = 0; i < size; i += n) {
    velox::bits::setNull(rawNulls, i, true);
  }
  return nulls;
}

// ---------------------------------------------------------------------------
// Cold input pools and output arena. Every cold input pool builds distinct
// vectors until the retained footprint exceeds working_set_mb (so reads hit
// cold memory), and is intentionally leaked to avoid static destruction order
// issues.
// ---------------------------------------------------------------------------

// Shared build loop: append vectors from 'gen' to 'pool' until the retained
// footprint exceeds working_set_mb (always at least one). All cold input pools
// are built through this, so they share a single sizing policy.
inline void fillColdPool(
    std::vector<velox::VectorPtr>& pool,
    const std::function<velox::VectorPtr()>& gen) {
  auto workingSetBytes =
      static_cast<int64_t>(FLAGS_working_set_mb) * 1024 * 1024;
  int64_t total = 0;
  do {
    auto vector = gen();
    total += static_cast<int64_t>(vector->estimateFlatSize());
    pool.push_back(std::move(vector));
  } while (total < workingSetBytes);
}

// Shared flat<float> vector pool per (batchSize, nullPercent). All benchmarks
// at the same parameters read from identical addresses, eliminating
// cache/alignment variance.
FOLLY_EXPORT inline const std::vector<velox::VectorPtr>& getVectorPool(
    int64_t batchSize,
    int nullPercent = 0) {
  using PoolKey = std::pair<int64_t, int>;
  static auto& pools = *new std::map<PoolKey, std::vector<velox::VectorPtr>>();
  auto key = PoolKey{batchSize, nullPercent};
  auto it = pools.find(key);
  if (it != pools.end()) {
    return it->second;
  }
  std::function<bool(vector_size_t)> isNullAt = nullptr;
  if (nullPercent > 0) {
    isNullAt = [nullPercent](vector_size_t row) {
      return (row % 100) < nullPercent;
    };
  }
  auto& pool = pools[key];
  fillColdPool(pool, [&] {
    return getMaker().flatVector<float>(
        static_cast<vector_size_t>(batchSize),
        [](auto row) { return static_cast<float>(row); },
        isNullAt);
  });
  return pool;
}

// Builds (and caches per variant + batchSize) a cold pool of dictionary-wrapped
// flat<float> vectors with 'batchSize' rows. 'makeNulls' supplies the
// dictionary wrapper's null buffer for a given row count (return nullptr for no
// buffer); the dense-dict pools differ only in it.
FOLLY_EXPORT inline const std::vector<velox::VectorPtr>&
getDensePrimitiveDictPoolImpl(
    const std::string& variant,
    int64_t batchSize,
    const std::function<velox::BufferPtr(vector_size_t)>& makeNulls) {
  using Key = std::pair<std::string, int64_t>;
  static auto& pools = *new std::map<Key, std::vector<velox::VectorPtr>>();
  auto key = Key{variant, batchSize};
  auto it = pools.find(key);
  if (it != pools.end()) {
    return it->second;
  }
  auto& pool = pools[key];
  fillColdPool(pool, [&] {
    auto flat = getMaker().flatVector<float>(
        static_cast<vector_size_t>(batchSize),
        [](auto row) { return static_cast<float>(row); });
    auto size = flat->size();
    return velox::BaseVector::wrapInDictionary(
        makeNulls(size), scrambledIndices(size), size, flat);
  });
  return pool;
}

// No null buffer.
FOLLY_EXPORT inline const std::vector<velox::VectorPtr>&
getDensePrimitiveDictPool(int64_t batchSize) {
  return getDensePrimitiveDictPoolImpl(
      "dict", batchSize, [](vector_size_t) -> velox::BufferPtr {
        return nullptr;
      });
}

// Every 8th row null.
FOLLY_EXPORT inline const std::vector<velox::VectorPtr>&
getDensePrimitiveDictNullsPool(int64_t batchSize) {
  return getDensePrimitiveDictPoolImpl(
      "dictNulls", batchSize, [](vector_size_t size) {
        return nullsEvery(size, 8);
      });
}

// Null buffer present but no bit set.
FOLLY_EXPORT inline const std::vector<velox::VectorPtr>&
getDensePrimitiveDictEmptyNullsPool(int64_t batchSize) {
  return getDensePrimitiveDictPoolImpl(
      "dictEmptyNulls", batchSize, [](vector_size_t size) {
        return velox::allocateNulls(size, getPool().get());
      });
}

// Position in the cold pools, shared by every kernel that cycles them.
//
// This MUST persist across benchmark invocations. folly calls each benchmark
// afresh with a calibrated iteration count, so a loop indexed from zero only
// ever touches the first (iterations * bytesPerIter) of a pool. Adaptive mode
// sizes a slice at ~1ms, making that footprint roughly 1ms * throughput --
// tens of MB, independent of batch size -- which fits in L3 and silently turns
// a "cold" kernel into a cache benchmark. Advancing a shared cursor instead
// keeps walking the pool, so data is revisited only after a full wrap.
//
// Diagnostic: a correct cold kernel is insensitive to --bm_slice_usec; a broken
// one speeds up markedly at the default 1ms.
FOLLY_EXPORT inline uint64_t& coldCursor() {
  static uint64_t cursor = 0;
  return cursor;
}

// A single pre-faulted destination arena larger than L3, built once. Cycling
// writes through it makes every write hit cold memory. 64B-aligned so streaming
// (NT-store) variants can write full lines. Intentionally leaked.
FOLLY_EXPORT inline char* getColdArena(int64_t& sizeOut) {
  static auto arenaBytes =
      static_cast<int64_t>(FLAGS_working_set_mb) * 1024 * 1024;
  static char* arena = [] {
    auto* p = static_cast<char*>(std::aligned_alloc(64, arenaBytes));
    A11_CHECK(p != nullptr, "cold arena allocation failed");
    std::memset(p, 0, arenaBytes); // fault in pages once
    return p;
  }();
  sizeOut = arenaBytes;
  return arena;
}

// Process-lifetime pool of distinct input vectors for 'label', built once via
// 'gen'. Keyed by 'label' (not by generator) so callers with arbitrary vector
// types reuse it; the a11 and legacy sides of a comparison pass the same label
// to share one pool.
FOLLY_EXPORT inline const std::vector<velox::VectorPtr>& getColdPool(
    const std::string& label,
    const std::function<velox::VectorPtr()>& gen) {
  static auto& pools =
      *new std::map<std::string, std::vector<velox::VectorPtr>>();
  auto it = pools.find(label);
  if (it != pools.end()) {
    return it->second;
  }
  auto& pool = pools[label];
  fillColdPool(pool, gen);
  return pool;
}

// ---------------------------------------------------------------------------
// A11 encoder runner.
// ---------------------------------------------------------------------------

inline void runA11(
    const velox::VectorPtr& vector,
    const encoder::ColumnMetadata& columnMetadata) {
  auto result = encode(vector, &columnMetadata);
  folly::doNotOptimizeAway(result);
}

// Number of output tensors to hold live before draining, sized from
// working_set_mb so the retained cold output exceeds L3. Uniform across the
// encoder-path kernels (one window policy, derived from the cold-data flag).
inline int64_t coldOutputWindow(int64_t bytesPerOutput) {
  auto workingSetBytes =
      static_cast<int64_t>(FLAGS_working_set_mb) * 1024 * 1024;
  return std::clamp<int64_t>(
      workingSetBytes / std::max<int64_t>(1, bytesPerOutput), 1, 16384);
}

// Cold-output driver: cycles the (cold) input pool and holds every produced
// output live in a >L3 window (sized by coldOutputWindow), draining in batches
// under a suspender (excluded from the timer). 'produce(vector)' returns the
// output to retain -- an a11 tensor, an IValue, etc.; its return type sets the
// live-window element type. This keeps both the per-call allocation and the
// output write on cold memory -- the produce-many-then-consume regime.
// Index-addressed form: 'produce(idx)' receives the pool index to convert,
// cycling 0..poolSize-1. Use when the per-input state is pre-built outside the
// timed loop and addressed positionally (e.g. the legacy converters' hoisted
// RowSlices); runColdRegime below is the vector-addressed wrapper.
template <typename Produce>
void runColdRegimeIndexed(
    uint32_t iterations,
    size_t poolSize,
    int64_t bytesPerOutput,
    Produce&& produce) {
  auto window = coldOutputWindow(bytesPerOutput);
  std::vector<decltype(produce(size_t{0}))> live;
  live.reserve(window);
  auto& cursor = coldCursor();
  for (uint32_t i = 0; i < iterations; ++i, ++cursor) {
    auto result = produce(cursor % poolSize);
    folly::doNotOptimizeAway(result);
    live.push_back(std::move(result));
    if (static_cast<int64_t>(live.size()) >= window) {
      folly::BenchmarkSuspender suspender;
      live.clear();
    }
  }
  folly::BenchmarkSuspender suspender;
  live.clear();
}

template <typename Produce>
void runColdRegime(
    uint32_t iterations,
    const std::vector<velox::VectorPtr>& pool,
    int64_t bytesPerOutput,
    Produce&& produce) {
  runColdRegimeIndexed(
      iterations, pool.size(), bytesPerOutput, [&](size_t idx) {
        return produce(pool[idx]);
      });
}

// Cold encode driver: runColdRegime specialized to the a11 encode path, plus a
// value-tensor B/iter counter (so a presence mask shows up as reduced
// throughput rather than inflating the metric).
inline void runColdEncode(
    folly::UserCounters& counters,
    uint32_t iterations,
    const std::vector<velox::VectorPtr>& pool,
    const encoder::ColumnMetadata& column,
    int64_t bytesPerOutput) {
  runColdRegime(
      iterations, pool, bytesPerOutput, [&](const velox::VectorPtr& vector) {
        return encode(vector, &column);
      });
  counters["B/iter"] = folly::UserMetric{static_cast<double>(bytesPerOutput)};
}

// The same, encoding only [inputOffset, inputOffset + inputLength) of each
// input rather than all of it.
//
// The public API takes a range, and a caller using one pays for what the
// adapter has to build over the window -- which is not always the window's
// worth. Nothing else here exercises that, since every other case encodes the
// whole vector.
inline void runColdEncodeRange(
    folly::UserCounters& counters,
    uint32_t iterations,
    const std::vector<velox::VectorPtr>& pool,
    const encoder::ColumnMetadata& column,
    int64_t bytesPerOutput,
    velox::vector_size_t inputOffset,
    velox::vector_size_t inputLength) {
  runColdRegime(
      iterations, pool, bytesPerOutput, [&](const velox::VectorPtr& vector) {
        return encode(vector, &column, inputOffset, inputLength);
      });
  counters["B/iter"] = folly::UserMetric{static_cast<double>(bytesPerOutput)};
}

// ---------------------------------------------------------------------------
// Data generators.
// ---------------------------------------------------------------------------

template <typename TKey>
velox::VectorPtr makeOuterFeatureMap(
    uint32_t batchSize,
    uint32_t numFeatures,
    NullMode nullMode,
    const velox::VectorPtr& values) {
  auto& maker = getMaker();
  auto ids = featureIds(numFeatures);
  auto numFeat = static_cast<vector_size_t>(numFeatures);
  auto nullRowVec = getNullRows(batchSize, nullMode);
  auto numEntries =
      static_cast<vector_size_t>(batchSize - nullRowVec.size()) * numFeat;

  auto outerKeys = maker.flatVector<TKey>(numEntries, [&](auto idx) {
    return static_cast<TKey>(ids[idx % numFeat]);
  });

  std::vector<vector_size_t> offsets(batchSize);
  vector_size_t offset = 0;
  for (uint32_t row = 0; row < batchSize; ++row) {
    offsets[row] = offset;
    if (!isNullRow(row, nullMode)) {
      offset += numFeat;
    }
  }
  return maker.mapVector(offsets, outerKeys, values, nullRowVec);
}

inline velox::VectorPtr makeDensePrimitiveVector(
    uint32_t batchSize,
    NullMode nullMode) {
  std::mt19937 rng(42);
  return getMaker().flatVector<float>(
      batchSize,
      [&](auto) {
        return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
      },
      nullFuncFor(nullMode));
}

template <typename T = float>
velox::VectorPtr makeDenseRowVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    NullMode nullMode) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto ids = featureIds(numFeatures);
  auto isNull = nullFuncFor(nullMode);
  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  for (auto id : ids) {
    names.push_back(std::to_string(id));
    children.push_back(maker.flatVector<T>(
        batchSize,
        [&](auto) {
          return std::uniform_real_distribution<T>(T{-1}, T{1})(rng);
        },
        isNull));
  }
  return maker.rowVector(names, children);
}

// The same, with every child dictionary-encoded, so the column-major kernel
// takes its gather path instead of the bulk memcpy. Nothing else reaches it:
// makeDenseRowVector's children are flat, and the tiled path refuses an
// indexed child outright.
inline velox::VectorPtr makeDenseRowDictVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    NullMode nullMode) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto ids = featureIds(numFeatures);
  auto isNull = nullFuncFor(nullMode);
  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  for (auto id : ids) {
    names.push_back(std::to_string(id));
    auto flat = maker.flatVector<float>(
        batchSize,
        [&](auto) {
          return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
        },
        isNull);
    const auto size = flat->size();
    children.push_back(
        velox::BaseVector::wrapInDictionary(
            nullptr, scrambledIndices(size), size, flat));
  }
  return maker.rowVector(names, children);
}

// A second dictionary layer over the first. DecodedVector adopts ONE wrapping
// by pointer and composes anything deeper into its own storage, so this is the
// shape where indices stay decoder-owned and must be copied -- the only
// remaining index copy once a single layer is borrowed.
inline velox::VectorPtr makeDenseRowDictDictVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    NullMode nullMode) {
  auto inner = makeDenseRowDictVector(batchSize, numFeatures, nullMode);
  auto& row = *inner->as<velox::RowVector>();
  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  for (velox::column_index_t child = 0; child < row.childrenSize(); ++child) {
    names.push_back(row.type()->asRow().nameOf(child));
    auto inner_child = row.childAt(child);
    const auto size = inner_child->size();
    auto indices =
        velox::AlignedBuffer::allocate<vector_size_t>(size, getPool().get());
    auto* rawIndices = indices->asMutable<vector_size_t>();
    // Reversed, so the composition of the two layers is not the identity and
    // the decoder cannot collapse it away.
    for (vector_size_t i = 0; i < size; ++i) {
      rawIndices[i] = size - 1 - i;
    }
    children.push_back(
        velox::BaseVector::wrapInDictionary(
            nullptr, indices, size, inner_child));
  }
  return getMaker().rowVector(names, children);
}

inline velox::VectorPtr makeDenseMapVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    NullMode nullMode) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto ids = featureIds(numFeatures);
  auto numFeat = static_cast<vector_size_t>(numFeatures);

  return maker.mapVector<int32_t, float>(
      batchSize,
      [&](auto) { return numFeat; },
      [&](auto idx) { return static_cast<int32_t>(ids[idx % numFeat]); },
      [&](auto) {
        return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
      },
      nullFuncFor(nullMode));
}

// Shapes for makeEmbeddingRow, one per a11 embedding copy tier plus the
// flagged-but-clean-null-buffer trap.
enum class EmbeddingShape {
  // Uniform width, flat, null-free, contiguous -> whole-block memcpy.
  Square,
  // Flat elements carrying a present-but-empty null buffer: mayHaveNulls() is
  // true but hasNulls() is false.
  FlaggedClean,
  // Variable widths -> coalesced full-width runs + short-row prefix copies.
  Ragged,
  // Some null arrays -> gaps (kChildHaveNulls path).
  NullRows,
  // Dictionary-wrapped ARRAY child -> non-identity child mapping.
  Dict,
};

// Builds a ROW<ARRAY<float>> embedding column (single feature, child "1"), each
// row an array of width 'dim' (shorter for some rows when Ragged), for the
// given shape. Used by the embedding benchmarks.
inline velox::VectorPtr
makeEmbeddingRow(uint32_t batchSize, uint32_t dim, EmbeddingShape shape) {
  const auto size = static_cast<vector_size_t>(batchSize);
  auto sizeAt = [dim, shape](vector_size_t row) -> vector_size_t {
    // Keep most rows full width so runs still coalesce around the short ones.
    if (shape == EmbeddingShape::Ragged && (row % 4) == 0) {
      return static_cast<vector_size_t>(dim / 2);
    }
    return static_cast<vector_size_t>(dim);
  };
  auto valueAt = [](vector_size_t row, vector_size_t idx) -> float {
    return static_cast<float>(row * 131 + idx);
  };
  std::function<bool(vector_size_t)> isNullAt = nullptr;
  if (shape == EmbeddingShape::NullRows) {
    isNullAt = [](vector_size_t row) { return (row % 8) == 0; };
  }
  auto arrays = getMaker().arrayVector<float>(size, sizeAt, valueAt, isNullAt);

  if (shape == EmbeddingShape::FlaggedClean) {
    const auto& elements = arrays->elements();
    elements->setNulls(velox::allocateNulls(elements->size(), getPool().get()));
  }

  velox::VectorPtr child = arrays;
  if (shape == EmbeddingShape::Dict) {
    child = velox::BaseVector::wrapInDictionary(
        nullptr, scrambledIndices(size), size, arrays);
  }

  return getMaker().rowVector({"1"}, {child});
}

inline velox::VectorPtr makeSparseMultiCatVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  std::mt19937 rng(42);
  auto rl = static_cast<vector_size_t>(rowLength);
  auto numArrays = static_cast<vector_size_t>(
      nonNullCount(batchSize, nullMode) * numFeatures);

  auto arrayVec = getMaker().arrayVector<int64_t>(
      numArrays,
      [&](auto) { return rl; },
      [&](auto) {
        return std::uniform_int_distribution<int64_t>(0, 999999)(rng);
      });

  return makeOuterFeatureMap<int32_t>(
      batchSize, numFeatures, nullMode, arrayVec);
}

// Like makeSparseMultiCatVector, but dictionary-encodes the inner int64 value
// elements. This forces the general (non-identity) value-gather path in
// flattenDecodedVectorInto -- the path production reader_convert data takes --
// instead of the identity bulk-memcpy fast path that the flat builders hit.
// NullMode controls null outer map rows.
inline velox::VectorPtr makeSparseMultiCatVectorDict(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  std::mt19937 rng(42);
  auto rl = static_cast<vector_size_t>(rowLength);
  auto numArrays = static_cast<vector_size_t>(
      nonNullCount(batchSize, nullMode) * numFeatures);

  auto flatArray = getMaker().arrayVector<int64_t>(
      numArrays,
      [&](auto) { return rl; },
      [&](auto) {
        return std::uniform_int_distribution<int64_t>(0, 999999)(rng);
      });

  auto* arrayVec = flatArray->as<velox::ArrayVector>();
  const auto& elems = arrayVec->elements();
  auto numElems = elems->size();
  auto dictElems = velox::BaseVector::wrapInDictionary(
      nullptr, scrambledIndices(numElems), numElems, elems);
  auto dictArray = std::make_shared<velox::ArrayVector>(
      getPool().get(),
      arrayVec->type(),
      arrayVec->nulls(),
      arrayVec->size(),
      arrayVec->offsets(),
      arrayVec->sizes(),
      dictElems);
  return makeOuterFeatureMap<int32_t>(
      batchSize, numFeatures, nullMode, dictArray);
}

inline velox::VectorPtr makeDeduplicatedSparseMultiCatVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  auto rl = static_cast<vector_size_t>(rowLength);
  auto safeRl = std::max<vector_size_t>(rl, 1);
  auto numArrays = static_cast<vector_size_t>(
      nonNullCount(batchSize, nullMode) * numFeatures);
  constexpr uint32_t kDuplicatePeriod = 8;

  auto arrayVec = getMaker().arrayVector<int64_t>(
      numArrays,
      [&](auto) { return rl; },
      [&](auto idx) {
        auto arrayIdx = idx / safeRl;
        auto elemIdx = idx % safeRl;
        auto featureIdx = arrayIdx % numFeatures;
        auto duplicateBucket = (arrayIdx / numFeatures) % kDuplicatePeriod;
        return static_cast<int64_t>(
            featureIdx * 100000 + duplicateBucket * 1000 + elemIdx);
      });

  return makeOuterFeatureMap<int32_t>(
      batchSize, numFeatures, nullMode, arrayVec);
}

inline velox::VectorPtr makeSparseMultiCatRowVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto ids = featureIds(numFeatures);
  auto rl = static_cast<vector_size_t>(rowLength);
  auto isNull = nullFuncFor(nullMode);

  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  names.reserve(ids.size());
  children.reserve(ids.size());
  for (auto id : ids) {
    names.push_back(std::to_string(id));
    children.push_back(maker.arrayVector<int64_t>(
        batchSize,
        [&](auto) { return rl; },
        [&](auto) {
          return std::uniform_int_distribution<int64_t>(0, 999999)(rng);
        },
        isNull));
  }
  return maker.rowVector(names, children);
}

inline velox::VectorPtr makeSparseWeightedVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  std::mt19937 rng(42);
  auto rl = static_cast<vector_size_t>(rowLength);
  auto numInnerMaps = static_cast<vector_size_t>(
      nonNullCount(batchSize, nullMode) * numFeatures);

  auto innerMap = getMaker().mapVector<int32_t, float>(
      numInnerMaps,
      [&](auto) { return rl; },
      [&](auto) {
        return std::uniform_int_distribution<int32_t>(0, 999999)(rng);
      },
      [&](auto) {
        return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
      });

  return makeOuterFeatureMap<int32_t>(
      batchSize, numFeatures, nullMode, innerMap);
}

inline velox::VectorPtr makeDeduplicatedSparseWeightedVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  auto rl = static_cast<vector_size_t>(rowLength);
  auto safeRl = std::max<vector_size_t>(rl, 1);
  auto numInnerMaps = static_cast<vector_size_t>(
      nonNullCount(batchSize, nullMode) * numFeatures);
  constexpr uint32_t kDuplicatePeriod = 8;

  auto innerMap = getMaker().mapVector<int32_t, float>(
      numInnerMaps,
      [&](auto) { return rl; },
      [&](auto idx) {
        auto mapIdx = idx / safeRl;
        auto elemIdx = idx % safeRl;
        auto duplicateBucket = (mapIdx / numFeatures) % kDuplicatePeriod;
        return static_cast<int32_t>(duplicateBucket * 1000 + elemIdx);
      },
      [&](auto idx) {
        auto mapIdx = idx / safeRl;
        auto elemIdx = idx % safeRl;
        auto featureIdx = mapIdx % numFeatures;
        auto duplicateBucket = (mapIdx / numFeatures) % kDuplicatePeriod;
        return static_cast<float>(
            featureIdx * 100.0 + duplicateBucket + elemIdx * 0.001);
      });

  return makeOuterFeatureMap<int32_t>(
      batchSize, numFeatures, nullMode, innerMap);
}

inline velox::VectorPtr makeSparseWeightedRowVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto ids = featureIds(numFeatures);
  auto rl = static_cast<vector_size_t>(rowLength);
  auto isNull = nullFuncFor(nullMode);

  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  names.reserve(ids.size());
  children.reserve(ids.size());
  for (auto id : ids) {
    names.push_back(std::to_string(id));
    children.push_back(maker.mapVector<int32_t, float>(
        batchSize,
        [&](auto) { return rl; },
        [&](auto) {
          return std::uniform_int_distribution<int32_t>(0, 999999)(rng);
        },
        [&](auto) {
          return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
        },
        isNull));
  }
  return maker.rowVector(names, children);
}

// Chainable wrapper around the shared flagLeafElementsAllValid: forces an
// all-valid leaf null buffer (the "flagged but empty" production shape) and
// returns the vector, for use directly in a benchmark's vectorExpr.
inline velox::VectorPtr flaggedClean(velox::VectorPtr vector) {
  flagLeafElementsAllValid(vector);
  return vector;
}

// 'nullMode' nulls whole outer map rows; 'innerNullMode' nulls the innermost
// event values, flipping the EVENT encode onto the per-element SkipNulls path.
// Default NONE keeps existing cases on the bulk-memcpy path.
inline velox::VectorPtr makeSequenceEventVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t eventLength,
    uint32_t rowLength,
    NullMode nullMode,
    NullMode innerNullMode = NullMode::NONE) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto el = static_cast<vector_size_t>(eventLength);
  auto rl = static_cast<vector_size_t>(rowLength);
  auto numOuterArrays = static_cast<vector_size_t>(
      nonNullCount(batchSize, nullMode) * numFeatures);
  auto numInnerArrays = numOuterArrays * el;

  auto innerNull = nullFuncFor(innerNullMode, rowLength);
  auto innerArray = maker.arrayVector<int64_t>(
      numInnerArrays,
      [&](auto) { return rl; },
      [&](auto) {
        return std::uniform_int_distribution<int64_t>(0, 999999)(rng);
      },
      /*isNullAt=*/nullptr,
      /*valueIsNullAt=*/innerNull);

  std::vector<vector_size_t> outerArrOffsets(numOuterArrays);
  for (vector_size_t i = 0; i < numOuterArrays; ++i) {
    outerArrOffsets[i] = i * el;
  }
  auto outerArray = maker.arrayVector(outerArrOffsets, innerArray);

  return makeOuterFeatureMap<int64_t>(
      batchSize, numFeatures, nullMode, outerArray);
}

inline velox::VectorPtr makeJaggedNroDenseVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto ids = featureIds(numFeatures);
  auto valueIsNull = nullFuncFor(nullMode);
  auto rl = static_cast<vector_size_t>(rowLength);

  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  for (auto id : ids) {
    names.push_back(std::to_string(id));
    children.push_back(maker.arrayVector<float>(
        batchSize,
        [&](auto) { return rl; },
        [&](auto) {
          return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
        },
        nullptr,
        valueIsNull));
  }
  return maker.rowVector(names, children);
}

// ROW<ARRAY<element>...> with `arrayLength` elements per row:
// `makeElements(n)` builds one feature's n = batchSize * arrayLength elements.
template <typename MakeElements>
velox::VectorPtr makeRowOfArraysVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t arrayLength,
    NullMode nullMode,
    MakeElements makeElements) {
  auto& maker = getMaker();
  auto len = static_cast<vector_size_t>(arrayLength);
  auto nullRows = getNullRows(batchSize, nullMode);
  std::vector<vector_size_t> offsets(batchSize);
  for (uint32_t i = 0; i < batchSize; ++i) {
    offsets[i] = static_cast<vector_size_t>(i) * len;
  }

  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  for (auto id : featureIds(numFeatures)) {
    names.push_back(std::to_string(id));
    children.push_back(
        maker.arrayVector(offsets, makeElements(batchSize * len), nullRows));
  }
  return maker.rowVector(names, children);
}

// ROW<ARRAY<ROW<BIGINT, REAL>>...>: `rowLength` id/weight pairs per row.
inline velox::VectorPtr makeSparseWeightedPairRowVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t rowLength,
    NullMode nullMode) {
  std::mt19937 rng(42);
  return makeRowOfArraysVector(
      batchSize, numFeatures, rowLength, nullMode, [&](vector_size_t n) {
        auto& maker = getMaker();
        auto ids = maker.flatVector<int64_t>(n, [&](auto) {
          return std::uniform_int_distribution<int64_t>(0, 999999)(rng);
        });
        auto weights = maker.flatVector<float>(n, [&](auto) {
          return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
        });
        return maker.rowVector({"id", "weight"}, {ids, weights});
      });
}

inline velox::VectorPtr makeJaggedNroSparseVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t eventLength,
    uint32_t rowLength,
    NullMode nullMode) {
  std::mt19937 rng(42);
  auto rl = static_cast<vector_size_t>(rowLength);
  return makeRowOfArraysVector(
      batchSize, numFeatures, eventLength, nullMode, [&](vector_size_t n) {
        return getMaker().arrayVector<int64_t>(
            n,
            [&](auto) { return rl; },
            [&](auto) {
              return std::uniform_int_distribution<int64_t>(0, 999999)(rng);
            });
      });
}

// Weighted twin of makeJaggedNroSparseVector: each event is a MAP<BIGINT,
// REAL> of `rowLength` id/weight pairs.
inline velox::VectorPtr makeJaggedNroWeightedSparseVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t eventLength,
    uint32_t rowLength,
    NullMode nullMode) {
  std::mt19937 rng(42);
  auto rl = static_cast<vector_size_t>(rowLength);
  return makeRowOfArraysVector(
      batchSize, numFeatures, eventLength, nullMode, [&](vector_size_t n) {
        return getMaker().mapVector<int64_t, float>(
            n,
            [&](auto) { return rl; },
            [&](auto) {
              return std::uniform_int_distribution<int64_t>(0, 999999)(rng);
            },
            [&](auto) {
              return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
            });
      });
}

// Tensor features: numFeatures fixed-length float arrays per row, in a
// MAP<INT, ARRAY<REAL>> or a ROW<ARRAY<REAL>...>.
inline velox::VectorPtr makeTensorFeatureMapVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t tensorLength,
    NullMode nullMode) {
  std::mt19937 rng(42);
  auto tensorLen = static_cast<velox::vector_size_t>(tensorLength);
  auto numArrays = static_cast<velox::vector_size_t>(
      nonNullCount(batchSize, nullMode) * numFeatures);

  auto arrayVec = getMaker().arrayVector<float>(
      numArrays,
      [&](auto) { return tensorLen; },
      [&](auto) {
        return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
      });

  return makeOuterFeatureMap<int32_t>(
      batchSize, numFeatures, nullMode, arrayVec);
}

inline velox::VectorPtr makeTensorFeatureRowVector(
    uint32_t batchSize,
    uint32_t numFeatures,
    uint32_t tensorLength,
    NullMode nullMode) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto ids = featureIds(numFeatures);
  auto tensorLen = static_cast<velox::vector_size_t>(tensorLength);
  auto isNull = nullFuncFor(nullMode);

  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  names.reserve(ids.size());
  children.reserve(ids.size());
  for (auto id : ids) {
    names.push_back(std::to_string(id));
    children.push_back(maker.arrayVector<float>(
        batchSize,
        [&](auto) { return tensorLen; },
        [&](auto) {
          return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
        },
        isNull));
  }
  return maker.rowVector(names, children);
}

// Element shapes for jagged ARRAY values: how the encoder reads the elements an
// ARRAY's rows address. A flat vector is read in place; the other shapes have
// to be built first (bits unpacked, a constant expanded, nested indices or a
// wrapper's nulls composed).
enum class JaggedElements {
  kFlat,
  kFlatNulls,
  kDictNulls,
  kDictDict,
  kBool,
  kBoolNulls,
  kConstant,
};

inline bool isBoolean(JaggedElements shape) {
  return shape == JaggedElements::kBool || shape == JaggedElements::kBoolNulls;
}

// `numElems` elements of `shape`: BOOLEAN for the bool shapes, BIGINT
// otherwise, every eighth null where the shape has nulls.
inline velox::VectorPtr jaggedElements(
    JaggedElements shape,
    velox::vector_size_t numElems) {
  auto& maker = getMaker();
  const auto everyEighth = velox::test::VectorMaker::nullEvery(8);

  // Booleans: bit-packed, so unpacked to be read.
  if (isBoolean(shape)) {
    return maker.flatVector<bool>(
        numElems,
        [](auto i) { return i % 3 == 0; },
        shape == JaggedElements::kBoolNulls ? everyEighth : nullptr);
  }

  // A constant: expanded to be read.
  if (shape == JaggedElements::kConstant) {
    return velox::BaseVector::createConstant(
        velox::BIGINT(), int64_t{7}, numElems, getPool().get());
  }

  // Flat BIGINT, the base of the remaining shapes.
  velox::VectorPtr flat = maker.flatVector<int64_t>(
      numElems,
      [](auto i) { return int64_t{i}; },
      shape == JaggedElements::kFlatNulls ? everyEighth : nullptr);

  // A dictionary with nulls on its wrapper: the nulls composed to be read.
  if (shape == JaggedElements::kDictNulls) {
    return velox::BaseVector::wrapInDictionary(
        nullsEvery(numElems, 8), scrambledIndices(numElems), numElems, flat);
  }

  // A dictionary over a dictionary: the indices composed to be read.
  if (shape == JaggedElements::kDictDict) {
    auto inner = velox::BaseVector::wrapInDictionary(
        nullptr, scrambledIndices(numElems), numElems, flat);
    return velox::BaseVector::wrapInDictionary(
        nullptr, scrambledIndices(numElems), numElems, inner);
  }
  return flat;
}

// `numArrays` arrays of `len` elements of `shape`, back to back.
inline velox::VectorPtr jaggedArrays(
    JaggedElements shape,
    velox::vector_size_t numArrays,
    velox::vector_size_t len) {
  std::vector<velox::vector_size_t> offsets(numArrays);
  for (velox::vector_size_t a = 0; a < numArrays; ++a) {
    offsets[a] = a * len;
  }
  return getMaker().arrayVector(
      offsets, jaggedElements(shape, numArrays * len));
}

inline int64_t jaggedElementBytes(JaggedElements shape) {
  return isBoolean(shape) ? sizeof(bool) : sizeof(int64_t);
}

// ---------------------------------------------------------------------------
// Multi-feature dense input pool.
// ---------------------------------------------------------------------------

// Cold pool of distinct multi-feature dense input vectors, keyed by
// (batchSize, numFeatures, input, nullMode), where input selects the vector
// kind (RowVector or MapVector). Sized so the working set exceeds L3 (cycled
// per iteration); for large feature counts a single vector already exceeds L3,
// so the pool collapses to one entry. Shared by the encoder-path benchmark and
// the paper transpose kernels. Intentionally leaked.
FOLLY_EXPORT inline const std::vector<velox::VectorPtr>& getMultiFeaturePool(
    int64_t batchSize,
    int64_t numFeatures,
    DenseInput input,
    NullMode nullMode = NullMode::NONE) {
  using Key = std::tuple<int64_t, int64_t, DenseInput, NullMode>;
  static auto& cache = *new std::map<Key, std::vector<velox::VectorPtr>>();
  auto key = Key{batchSize, numFeatures, input, nullMode};
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  auto bs = static_cast<uint32_t>(batchSize);
  auto nf = static_cast<uint32_t>(numFeatures);
  auto& pool = cache[key];
  fillColdPool(pool, [&] {
    switch (input) {
      case DenseInput::Row:
        return makeDenseRowVector(bs, nf, nullMode);
      case DenseInput::RowDouble:
        return makeDenseRowVector<double>(bs, nf, nullMode);
      case DenseInput::RowDict:
        return makeDenseRowDictVector(bs, nf, nullMode);
      case DenseInput::RowDictDict:
        return makeDenseRowDictDictVector(bs, nf, nullMode);
      case DenseInput::Map:
        return makeDenseMapVector(bs, nf, nullMode);
    }
    return makeDenseRowVector(bs, nf, nullMode);
  });
  return pool;
}

// Sums the bytes of every tensor reachable from 'value', recursing through
// tuples, lists, and dicts. Counts tensor payloads only, no container
// overhead, so the result compares directly against copy bandwidth.
inline int64_t ivalueTensorBytes(const c10::IValue& value) {
  if (value.isTensor()) {
    return static_cast<int64_t>(value.toTensor().nbytes());
  }

  int64_t bytes = 0;
  if (value.isTuple()) {
    for (const auto& element : value.toTupleRef().elements()) {
      bytes += ivalueTensorBytes(element);
    }
  } else if (value.isList()) {
    for (const auto& element : value.toListRef()) {
      bytes += ivalueTensorBytes(element);
    }
  } else if (value.isGenericDict()) {
    for (const auto& entry : value.toGenericDict()) {
      bytes += ivalueTensorBytes(entry.value());
    }
  }
  return bytes;
}

} // namespace facebook::a11::bench
