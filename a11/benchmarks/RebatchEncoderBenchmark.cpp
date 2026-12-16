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

// Benchmarks for the fused RebatchEncoder.
//
// Runs every case in the benchmark catalog (BenchmarkCases.h) in rebatch mode
// (Modes.h): a stream of variable-sized inputs through one RebatchEncoder,
// taking every batch it emits. Cases that reproduce a production capture fix
// their own stream; the others take --num_inputs inputs of
// [--input_batch_min, --input_batch_max] rows, rebatched to
// --target_batch_size. Comparisons against internal baselines live in a
// separate binary.
//
// Beyond the catalog, the slice benchmarks feed one large input into small
// batches, the direction where add() slices, and eventEmbeddingStreamed and
// eventEmbeddingFallback compare padded streaming of variable-width
// embeddings against the fragment-and-cat fallback it replaced.
//
// Run:
//   buck run @mode/opt //a11/benchmarks:rebatch_encoder_benchmark
//   buck run @mode/opt //a11/benchmarks:rebatch_encoder_benchmark -- \
//       --target_batch_size=1024 --num_features=50

#include <algorithm>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <typeindex>
#include <vector>

#include "a11/benchmarks/BenchmarkCases.h"
#include "a11/benchmarks/Modes.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/OpaqueEncoderRegistry.h"
#include "a11/encoder/RebatchEncoder.h"
#include "a11/encoder/TensorEncoder.h"
#include "folly/Benchmark.h"
#include "folly/init/Init.h"
#include "velox/common/memory/Memory.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/tests/utils/VectorMaker.h"

DEFINE_uint32(target_batch_size, 8192, "Target batch size for rebatching");
DEFINE_uint32(num_inputs, 100, "Number of input vectors to feed");
DEFINE_uint32(input_batch_min, 64, "Minimum rows per input vector");
DEFINE_uint32(input_batch_max, 128, "Maximum rows per input vector");
DEFINE_uint32(num_features, 100, "Number of features for dense MAP encoding");
DEFINE_uint32(
    slice_input_rows,
    65536,
    "Rows in the single input vector the slice_* benchmarks feed. Held fixed "
    "while --target_batch_size varies, so sweeping that sweeps the number of "
    "slices per add() at constant total work");

namespace facebook::a11 {
namespace {

using velox::vector_size_t;

std::shared_ptr<velox::memory::MemoryPool> getPool() {
  static auto pool =
      velox::memory::memoryManager()->addLeafPool("rebatch_bench");
  return pool;
}

velox::test::VectorMaker& getMaker() {
  static velox::test::VectorMaker maker(getPool().get());
  return maker;
}

// Returns the RowType of the first generated input. The generate*/rewrap
// helpers always produce FLAGS_num_inputs vectors; CHECK non-empty so the [0]
// access is bounds-safe.
velox::RowTypePtr inputRowType(const std::vector<velox::RowVectorPtr>& inputs) {
  CHECK(!inputs.empty()) << "benchmark input generator produced no vectors";
  return std::dynamic_pointer_cast<const velox::RowType>(inputs[0]->type());
}

std::vector<int64_t> featureIds(uint32_t nf) {
  std::vector<int64_t> ids(nf);
  std::iota(ids.begin(), ids.end(), 1);
  return ids;
}

// ---------------------------------------------------------------------------
// Encoding wrappers — reproduce the velox scan's dictionary/constant encodings.
// The flat generators below produce identity-mapped vectors that ALWAYS hit
// a11's memcpy fast path (isIdentityMapping()==true). The real onbox reader
// emits dict/constant-encoded columns; a11's flattenDecodedVectorInto falls to
// the per-element GATHER path for non-identity encodings (the verified gap 3),
// while the legacy converter preserves the wrapper. These wrap
// each input's "col" child to exercise that prod path.
// ---------------------------------------------------------------------------

// Low-cardinality DictionaryVector: indices cycle over `distinct` rows, so the
// mapping is non-identity and a11 must gather.
velox::VectorPtr wrapLowCardDict(
    const velox::VectorPtr& base,
    uint32_t distinct) {
  auto size = base->size();
  auto indices = velox::AlignedBuffer::allocate<velox::vector_size_t>(
      size, getPool().get());
  auto* raw = indices->asMutable<velox::vector_size_t>();
  auto d = std::max<velox::vector_size_t>(
      1, std::min<velox::vector_size_t>(distinct, size));
  for (velox::vector_size_t i = 0; i < size; ++i) {
    raw[i] = i % d;
  }
  return velox::BaseVector::wrapInDictionary(nullptr, indices, size, base);
}

// DictionaryVector reading `base` in reverse, every `nullEvery`th row null (0
// for none): every row is still read once, but through a non-identity mapping.
velox::VectorPtr wrapReversedDict(
    const velox::VectorPtr& base,
    vector_size_t nullEvery = 0) {
  // The reversed indices.
  const auto size = base->size();
  auto indices = velox::AlignedBuffer::allocate<velox::vector_size_t>(
      size, getPool().get());
  auto* raw = indices->asMutable<velox::vector_size_t>();
  for (velox::vector_size_t i = 0; i < size; ++i) {
    raw[i] = size - 1 - i;
  }

  // The dictionary's own nulls, if any.
  velox::BufferPtr nulls;
  if (nullEvery != 0) {
    nulls = velox::AlignedBuffer::allocate<bool>(
        size, getPool().get(), velox::bits::kNotNull);
    auto* rawNulls = nulls->asMutable<uint64_t>();
    for (velox::vector_size_t i = 0; i < size; i += nullEvery) {
      velox::bits::setNull(rawNulls, i);
    }
  }
  return velox::BaseVector::wrapInDictionary(nulls, indices, size, base);
}

// ConstantVector: every row aliases row 0 (a11 materializes N copies; the
// legacy converter keeps it constant).
velox::VectorPtr wrapConstantVec(const velox::VectorPtr& base) {
  return velox::BaseVector::wrapInConstant(base->size(), 0, base);
}

// ---------------------------------------------------------------------------
// Input generators.
// ---------------------------------------------------------------------------

// One input of `rows` rows whose ROW children are passed through `wrapChild`.
//
// Exists for the slice_* benchmarks: the cases above feed MANY SMALL inputs
// into a LARGE target batch, so RebatchEncoder::add() consumes each input in a
// single slice and never exercises its slicing loop. These feed ONE LARGE
// input into a SMALL target batch, which is the direction where add() slices,
// and every slice re-runs the adapter over the whole child.
//
// `T` is the child element type: float for the cases that vary the wrapping,
// bool for the one that varies the storage instead (see sliceBoolChild).
template <typename T = float, typename WrapChild>
std::vector<velox::RowVectorPtr>
generateSliceInput(uint32_t rows, uint32_t nf, WrapChild wrapChild) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  for (auto id : featureIds(nf)) {
    names.push_back(std::to_string(id));
    auto flat =
        maker.flatVector<T>(static_cast<vector_size_t>(rows), [&](auto) -> T {
          if constexpr (std::is_same_v<T, bool>) {
            return std::uniform_int_distribution<int>(0, 1)(rng) != 0;
          } else {
            return std::uniform_real_distribution<T>(-1.0, 1.0)(rng);
          }
        });
    children.push_back(wrapChild(flat));
  }
  auto rowChild = maker.rowVector(names, children);
  return {maker.rowVector({"col"}, {rowChild})};
}

// Generates N RowVectors with random sizes, each containing a single EVENT
// LIST column with an EMBEDDING leaf: ROW<"10":ARRAY<ARRAY<float>>>.  The
// slice-local embedding width cycles 8/16/32/64 (+ jitter) across inputs, so
// consecutive slices of one batch disagree on D and exercise the padded
// streaming path.
std::vector<velox::RowVectorPtr> generateEventEmbeddingInputs(
    uint32_t numInputs,
    uint32_t minSize,
    uint32_t maxSize,
    uint32_t candidatesPerRow) {
  auto& maker = getMaker();
  std::mt19937 rng(42);
  auto cp = static_cast<vector_size_t>(candidatesPerRow);

  std::vector<velox::RowVectorPtr> inputs;
  inputs.reserve(numInputs);

  for (uint32_t n = 0; n < numInputs; ++n) {
    auto size = static_cast<vector_size_t>(
        std::uniform_int_distribution<uint32_t>(minSize, maxSize)(rng));
    // Cycle the slice-local width so every batch spans several widths.
    auto widthBase = static_cast<vector_size_t>(8 << (n % 4));
    std::vector<vector_size_t> outerOffsets(size);
    vector_size_t total = 0;
    for (vector_size_t i = 0; i < size; ++i) {
      outerOffsets[i] = total;
      total += static_cast<vector_size_t>(
          1 + std::uniform_int_distribution<uint32_t>(0, cp - 1)(rng));
    }
    auto innerArray = maker.arrayVector<float>(
        total,
        [&](auto) {
          return static_cast<vector_size_t>(
              widthBase + std::uniform_int_distribution<uint32_t>(0, 7)(rng));
        },
        [&](auto) {
          return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
        });
    auto outerArray = maker.arrayVector(outerOffsets, innerArray);
    auto embRow = maker.rowVector({"10"}, {outerArray});
    inputs.push_back(maker.rowVector({"col"}, {embRow}));
  }
  return inputs;
}

// ---------------------------------------------------------------------------
// Test side: RebatchEncoder (fused rebatch + encode).
// ---------------------------------------------------------------------------

void runRebatchEncoder(
    const std::vector<velox::RowVectorPtr>& inputs,
    encoder::TensorEncodingMetadata metadata,
    const velox::RowTypePtr& inputType,
    int64_t targetBatchSize) {
  RebatchEncoder encoder(targetBatchSize, std::move(metadata), inputType);

  for (const auto& input : inputs) {
    encoder.add(input);
    while (auto batch = encoder.takeNext()) {
      folly::doNotOptimizeAway(batch);
    }
  }
  if (auto batch = encoder.flush()) {
    folly::doNotOptimizeAway(batch);
  }
}

// Control side: per-slice encode() + padded cat per batch -- exactly what the
// fused encoder did for variable-width embeddings before padded streaming
// (buffer fragments, cat with padNonBatchDims on emit).  The batching matches
// runRebatchEncoder slice-for-slice, so both sides emit identical batches and
// the comparison isolates streaming overhead from work.
void runEventEmbeddingFallback(
    const std::vector<velox::RowVectorPtr>& inputs,
    const encoder::ColumnMetadata& colMeta,
    int64_t targetBatchSize) {
  std::vector<TensorPtr> fragments;
  int64_t buffered = 0;
  const auto emitBatch = [&] {
    TensorPtr batch;
    if (fragments.size() > 1) {
      batch = fragments[0]->cat(
          std::span<const TensorPtr>(fragments).subspan(1),
          {.padNonBatchDims = true});
    } else {
      batch = fragments[0];
    }
    folly::doNotOptimizeAway(batch);
    fragments.clear();
  };
  for (const auto& input : inputs) {
    vector_size_t consumed = 0;
    while (consumed < input->size()) {
      auto take = std::min<vector_size_t>(
          static_cast<vector_size_t>(targetBatchSize - buffered),
          input->size() - consumed);
      fragments.push_back(encode(input->childAt(0), &colMeta, consumed, take));
      consumed += take;
      buffered += take;
      if (buffered == targetBatchSize) {
        emitBatch();
        buffered = 0;
      }
    }
  }
  if (!fragments.empty()) {
    emitBatch();
  }
}

// ---------------------------------------------------------------------------
// Benchmarks.
// ---------------------------------------------------------------------------

#define TBS static_cast<int64_t>(FLAGS_target_batch_size)
#define NI FLAGS_num_inputs
#define BMIN FLAGS_input_batch_min
#define BMAX FLAGS_input_batch_max
#define NF FLAGS_num_features
#define SIR FLAGS_slice_input_rows

// ===========================================================================
// Slicing: one large input cut into --target_batch_size chunks.
//
// Sweep --target_batch_size with --slice_input_rows fixed and the total work is
// constant while the slice count varies, so any cost that scales with the
// number of slices shows up as a curve rather than having to be inferred.
//
// What the curve is for: RebatchEncoder::add() re-runs the adapter per slice,
// and a child that has to be MATERIALISED -- a dictionary (indices copied), a
// constant (values expanded), a bool (bits unpacked) -- pays that per slice
// over the whole child, not over the window. A flat child borrows and pays
// nothing, which is why the flat case is the control rather than just another
// data point.
// ===========================================================================

encoder::TensorEncodingMetadata sliceMetadata() {
  return encoder::EncodingMetadata()
      .addColumn("col", encoder::DenseFeature().combinedOutput().build())
      .build();
}

// Control: flat children materialise nothing, so this should stay flat as the
// slice count rises. If it does not, the effect is not adapter re-run.
BENCHMARK(rebatchEncoder_sliceFlatChild) {
  std::vector<velox::RowVectorPtr> inputs;
  encoder::TensorEncodingMetadata a11Meta;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    inputs = generateSliceInput(
        SIR, NF, [](const velox::VectorPtr& flat) { return flat; });
    inputType = inputRowType(inputs);
    a11Meta = sliceMetadata();
    runRebatchEncoder(inputs, a11Meta, inputType, TBS);
  }
  runRebatchEncoder(inputs, a11Meta, inputType, TBS);
}

// Dictionary children: indices and nulls are copied into the arena per slice,
// over the whole child each time.
BENCHMARK(rebatchEncoder_sliceDictChild) {
  std::vector<velox::RowVectorPtr> inputs;
  encoder::TensorEncodingMetadata a11Meta;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    inputs = generateSliceInput(SIR, NF, [](const velox::VectorPtr& flat) {
      return wrapLowCardDict(flat, 64);
    });
    inputType = inputRowType(inputs);
    a11Meta = sliceMetadata();
    runRebatchEncoder(inputs, a11Meta, inputType, TBS);
  }
  runRebatchEncoder(inputs, a11Meta, inputType, TBS);
}

// Constant children: expanded to the child's full length per slice, so this
// should track the dictionary case rather than the flat one.
BENCHMARK(rebatchEncoder_sliceConstantChild) {
  std::vector<velox::RowVectorPtr> inputs;
  encoder::TensorEncodingMetadata a11Meta;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    inputs = generateSliceInput(SIR, NF, [](const velox::VectorPtr& flat) {
      return wrapConstantVec(flat);
    });
    inputType = inputRowType(inputs);
    a11Meta = sliceMetadata();
    runRebatchEncoder(inputs, a11Meta, inputType, TBS);
  }
  runRebatchEncoder(inputs, a11Meta, inputType, TBS);
}

// The two cases above run the row-major kernel. The bool case below has to be
// COLUMN-MAJOR: that is the only driver built on SourceView, so it is the only
// one where a child is materialised at all.
encoder::TensorEncodingMetadata sliceColMajorMetadata() {
  return encoder::EncodingMetadata()
      .addColumn(
          "col", encoder::DenseFeature().combinedOutput().columnMajor().build())
      .build();
}

// Same-path control: a flat float child on the column-major driver borrows and
// materialises nothing, so it isolates machine drift from the bool cost below.
BENCHMARK(rebatchEncoder_sliceColMajorFlatChild) {
  std::vector<velox::RowVectorPtr> inputs;
  encoder::TensorEncodingMetadata a11Meta;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    inputs = generateSliceInput(
        SIR, NF, [](const velox::VectorPtr& flat) { return flat; });
    inputType = inputRowType(inputs);
    a11Meta = sliceColMajorMetadata();
    runRebatchEncoder(inputs, a11Meta, inputType, TBS);
  }
  runRebatchEncoder(inputs, a11Meta, inputType, TBS);
}

// Bool children, FLAT rather than wrapped: the materialisation here comes from
// the storage, not the encoding. A FlatVector<bool> is bit-packed and a
// SourceView is a plain array, so the child is unpacked to one byte per row --
// over its whole length per slice, while the slice consumes only its window.
// The other cases vary what wraps a float child; this is the only shape where
// an UNWRAPPED child still has to be materialised, and the only one whose cost
// the pre-SourceView kernel did not pay at all (it read valueAt<bool>() per
// requested row instead).
BENCHMARK(rebatchEncoder_sliceColMajorBoolChild) {
  std::vector<velox::RowVectorPtr> inputs;
  encoder::TensorEncodingMetadata a11Meta;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    inputs = generateSliceInput<bool>(
        SIR, NF, [](const velox::VectorPtr& flat) { return flat; });
    inputType = inputRowType(inputs);
    a11Meta = sliceColMajorMetadata();
    runRebatchEncoder(inputs, a11Meta, inputType, TBS);
  }
  runRebatchEncoder(inputs, a11Meta, inputType, TBS);
}

// Feeds `input` to one RebatchEncoder `iters` times, timing what a long-lived
// encoder pays per input. The encoder is built, and sees its first slice,
// before timing starts: that slice classifies the column and is encoded
// without the per-input caches, a one-off a production encoder pays once
// rather than per input.
void runLongLivedEncoder(
    unsigned iters,
    const velox::RowVectorPtr& input,
    const encoder::TensorEncodingMetadata& metadata,
    const velox::RowTypePtr& inputType) {
  std::optional<RebatchEncoder> encoder;
  const auto addAndDrain = [&]() {
    encoder->add(input);
    while (auto batch = encoder->takeNext()) {
      folly::doNotOptimizeAway(batch);
    }
  };
  BENCHMARK_SUSPEND {
    encoder.emplace(TBS, metadata, inputType);
    addAndDrain();
  }
  for (unsigned i = 0; i < iters; ++i) {
    addAndDrain();
  }
}

// The same slicing, over a PRIMITIVE column rather than a ROW: the column is
// itself the one stream, so there is no child to prepare, only the column.
// Every `nullEvery`th row is null (0 for none), and the column is passed
// through `wrap`. Masked, so the null cases also exercise the mask write.
//
// Takes `iters` and builds the input once per call, unlike the ROW cases
// above. An encode here is tens of microseconds against milliseconds of setup,
// and folly does not count suspended time against --bm_max_secs, so setup per
// iteration makes a run take hours of wall time to reach its budget.
template <typename T = float, typename Wrap>
void runSlicePrimitive(unsigned iters, uint32_t nullEvery, Wrap wrap) {
  std::vector<velox::RowVectorPtr> inputs;
  encoder::TensorEncodingMetadata a11Meta;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    std::mt19937 rng(42);
    auto flat = getMaker().flatVector<T>(
        static_cast<vector_size_t>(SIR),
        [&](auto) -> T {
          if constexpr (std::is_same_v<T, bool>) {
            return std::uniform_int_distribution<int>(0, 1)(rng) != 0;
          } else {
            return std::uniform_real_distribution<T>(-1.0, 1.0)(rng);
          }
        },
        [&](auto row) { return nullEvery != 0 && row % nullEvery == 0; });
    inputs = {getMaker().rowVector({"col"}, {wrap(flat)})};
    inputType = inputRowType(inputs);
    a11Meta =
        encoder::EncodingMetadata()
            .addColumn(
                "col",
                encoder::DenseFeature().combinedOutput().addMask().build())
            .build();
  }
  runLongLivedEncoder(iters, inputs[0], a11Meta, inputType);
}

// Control: flat, no nulls. Borrows everything and materialises nothing.
BENCHMARK(rebatchEncoder_slicePrimitiveFlat, iters) {
  runSlicePrimitive(
      iters, 0, [](const velox::VectorPtr& flat) { return flat; });
}

// Flat with nulls: the bitmap is borrowed too, so this should track the
// control plus the null patch.
BENCHMARK(rebatchEncoder_slicePrimitiveNullable, iters) {
  runSlicePrimitive(
      iters, 10, [](const velox::VectorPtr& flat) { return flat; });
}

// Dictionary over a nullable base: the decoder composes nulls it then owns, so
// they are copied into the arena -- per slice, over the whole column, unless
// the view is prepared once per input.
BENCHMARK(rebatchEncoder_slicePrimitiveDictNullable, iters) {
  runSlicePrimitive(iters, 10, [](const velox::VectorPtr& flat) {
    return wrapLowCardDict(flat, 64);
  });
}

// Bool: bit-packed, so unpacked to one byte per row -- the same per-slice
// question as the dictionary.
BENCHMARK(rebatchEncoder_slicePrimitiveBool, iters) {
  runSlicePrimitive<bool>(
      iters, 0, [](const velox::VectorPtr& flat) { return flat; });
}

// The same slicing over a ROW column of NF float children, with the ROW
// itself passed through `wrapRow`. Each slice reads every child through the
// ROW's decode, so a wrapped ROW is where decoding it once per input rather
// than once per slice shows. Takes `iters` for the reason given on
// runSlicePrimitive.
template <typename WrapRow>
void runSliceRow(unsigned iters, WrapRow wrapRow) {
  // Built once per benchmark, each passing its own `wrapRow` type: adaptive
  // runs call this once per sample.
  const std::vector<velox::RowVectorPtr>* inputs = nullptr;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    static const auto cached = [&] {
      auto flatRow = generateSliceInput(
          SIR, NF, [](const velox::VectorPtr& flat) { return flat; });
      return std::vector<velox::RowVectorPtr>{
          getMaker().rowVector({"col"}, {wrapRow(flatRow[0]->childAt(0))})};
    }();
    inputs = &cached;
    inputType = inputRowType(cached);
  }
  runLongLivedEncoder(iters, (*inputs)[0], sliceMetadata(), inputType);
}

// Control: a flat ROW, whose decode borrows everything.
BENCHMARK(rebatchEncoder_sliceRowFlat, iters) {
  runSliceRow(iters, [](const velox::VectorPtr& row) { return row; });
}

// A dictionary-wrapped ROW, reversed, so its decode copies the indices.
BENCHMARK(rebatchEncoder_sliceRowDict, iters) {
  runSliceRow(
      iters, [](const velox::VectorPtr& row) { return wrapReversedDict(row); });
}

// The same dictionary with every 10th row null, so each child's view merges
// the ROW's nulls into its own.
BENCHMARK(rebatchEncoder_sliceRowDictNullable, iters) {
  runSliceRow(iters, [](const velox::VectorPtr& row) {
    return wrapReversedDict(row, 10);
  });
}

// The same slicing over an ARRAY column, four elements per row, so it is the
// element stream that a slice reads a window of. Every `nullEvery`th element
// is null (0 for none), and the elements are passed through `wrap`. Masked,
// so the null cases also exercise the mask write. Takes `iters` for the reason
// runSlicePrimitive does.
template <typename T = float, typename Wrap>
void runSliceArray(unsigned iters, uint32_t nullEvery, Wrap wrap) {
  constexpr vector_size_t kElementsPerRow = 4;
  std::vector<velox::RowVectorPtr> inputs;
  encoder::TensorEncodingMetadata a11Meta;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    std::mt19937 rng(42);
    const auto numRows = static_cast<vector_size_t>(SIR);
    auto elements = getMaker().flatVector<T>(
        numRows * kElementsPerRow,
        [&](auto) -> T {
          if constexpr (std::is_same_v<T, bool>) {
            return std::uniform_int_distribution<int>(0, 1)(rng) != 0;
          } else {
            return std::uniform_real_distribution<T>(-1.0, 1.0)(rng);
          }
        },
        [&](auto row) { return nullEvery != 0 && row % nullEvery == 0; });
    std::vector<vector_size_t> offsets(numRows);
    for (vector_size_t row = 0; row < numRows; ++row) {
      offsets[row] = row * kElementsPerRow;
    }
    inputs = {getMaker().rowVector(
        {"col"}, {getMaker().arrayVector(offsets, wrap(elements))})};
    inputType = inputRowType(inputs);
    a11Meta = encoder::EncodingMetadata()
                  .addColumn(
                      "col",
                      encoder::JaggedFeature()
                          .dictOutput()
                          .valueEncoding(encoder::DenseFeature().addMask())
                          .build())
                  .build();
  }
  runLongLivedEncoder(iters, inputs[0], a11Meta, inputType);
}

// Control: flat elements, no nulls.
BENCHMARK(rebatchEncoder_sliceArrayFlat, iters) {
  runSliceArray(iters, 0, [](const velox::VectorPtr& flat) { return flat; });
}

BENCHMARK(rebatchEncoder_sliceArrayNullable, iters) {
  runSliceArray(iters, 10, [](const velox::VectorPtr& flat) { return flat; });
}

// Dictionary elements over a nullable base: the decoder composes their nulls.
BENCHMARK(rebatchEncoder_sliceArrayDictNullable, iters) {
  runSliceArray(iters, 10, [](const velox::VectorPtr& flat) {
    return wrapLowCardDict(flat, 64);
  });
}

// Bool elements: bit-packed.
BENCHMARK(rebatchEncoder_sliceArrayBool, iters) {
  runSliceArray<bool>(
      iters, 0, [](const velox::VectorPtr& flat) { return flat; });
}

// The same slicing over a ROW of NF ARRAY features, output as a DICT of jagged
// tensors: every slice reads each feature's arrays and elements, so this is
// where decoding them once per input rather than once per slice shows.
// Elements as runSliceArray's, nulls skipped.
struct SliceJaggedRowInput {
  velox::RowVectorPtr input;
  velox::RowTypePtr inputType;
  encoder::TensorEncodingMetadata metadata;
};

// A ROW column of NF features, SIR rows, each feature's child built by
// `makeChild(numRows)` and named by its id, output as a DICT of jagged tensors
// whose values `valueEncoding` encodes.
template <typename MakeChild>
SliceJaggedRowInput makeSliceJaggedRowInputOf(
    MakeChild makeChild,
    encoder::DenseFeature valueEncoding) {
  // One child per feature, named by its id.
  const auto numRows = static_cast<vector_size_t>(SIR);
  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  for (auto id : featureIds(NF)) {
    names.push_back(std::to_string(id));
    children.push_back(makeChild(numRows));
  }

  // The column, and its DICT of the NF features.
  auto input =
      getMaker().rowVector({"col"}, {getMaker().rowVector(names, children)});
  return {
      input,
      inputRowType({input}),
      encoder::EncodingMetadata()
          .addColumn(
              "col",
              encoder::JaggedFeature()
                  .dictOutput()
                  .valueEncoding(std::move(valueEncoding))
                  .build())
          .build()};
}

template <typename Wrap>
SliceJaggedRowInput makeSliceJaggedRowInput(uint32_t nullEvery, Wrap wrap) {
  // Every feature's arrays share one layout: kElementsPerRow per row.
  constexpr vector_size_t kElementsPerRow = 4;
  std::mt19937 rng(42);
  return makeSliceJaggedRowInputOf(
      [&](vector_size_t numRows) {
        std::vector<vector_size_t> offsets(numRows);
        for (vector_size_t row = 0; row < numRows; ++row) {
          offsets[row] = row * kElementsPerRow;
        }
        auto elements = getMaker().flatVector<float>(
            numRows * kElementsPerRow,
            [&](auto) {
              return std::uniform_real_distribution<float>(-1.0, 1.0)(rng);
            },
            [&](auto row) { return nullEvery != 0 && row % nullEvery == 0; });
        return getMaker().arrayVector(offsets, wrap(elements));
      },
      encoder::DenseFeature().skipNulls());
}

// Times `input` through a long-lived encoder. The input is built by the caller
// once per process rather than per call: at NF features it takes far longer
// than an encode, and folly does not count suspended time against
// --bm_max_secs, so building it per call stretches a run to hours.
void runSliceJaggedRow(unsigned iters, const SliceJaggedRowInput& input) {
  runLongLivedEncoder(iters, input.input, input.metadata, input.inputType);
}

// Control: flat elements, no nulls.
BENCHMARK(rebatchEncoder_sliceJaggedRowFlat, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached = makeSliceJaggedRowInput(
        0, [](const velox::VectorPtr& flat) { return flat; });
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// Dictionary elements over a nullable base: the decoder composes their nulls.
BENCHMARK(rebatchEncoder_sliceJaggedRowDictNullable, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached = makeSliceJaggedRowInput(
        10,
        [](const velox::VectorPtr& flat) { return wrapLowCardDict(flat, 64); });
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// The same slicing over a MAP<int, ARRAY<float>> of NF features, output as a
// DICT of jagged tensors: every slice reads the map's values and their elements
// and collects each feature's entries, so this is where doing that once per
// input rather than once per slice shows. Elements as runSliceArray's, flat
// with no nulls.
SliceJaggedRowInput makeSliceJaggedMapInput() {
  // NF entries per row, one per feature, each kElementsPerRow elements.
  constexpr vector_size_t kElementsPerRow = 4;
  std::mt19937 rng(42);
  const auto numRows = static_cast<vector_size_t>(SIR);
  const auto numFeatures = static_cast<vector_size_t>(NF);
  const auto ids = featureIds(NF);
  auto values = getMaker().arrayVector<float>(
      numRows * numFeatures,
      [&](auto) { return kElementsPerRow; },
      [&](auto) {
        return std::uniform_real_distribution<float>(-1.0, 1.0)(rng);
      });
  auto keys = getMaker().flatVector<int32_t>(
      numRows * numFeatures,
      [&](auto i) { return static_cast<int32_t>(ids[i % numFeatures]); });
  std::vector<vector_size_t> offsets(numRows);
  for (vector_size_t row = 0; row < numRows; ++row) {
    offsets[row] = row * numFeatures;
  }

  // The column, and its DICT of the NF features.
  std::vector<velox::RowVectorPtr> inputs{getMaker().rowVector(
      {"col"}, {getMaker().mapVector(offsets, keys, values)})};
  return {
      inputs[0],
      inputRowType(inputs),
      encoder::EncodingMetadata()
          .addColumn(
              "col",
              encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds(ids)
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build())
          .build()};
}

BENCHMARK(rebatchEncoder_sliceJaggedMapFlat, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached = makeSliceJaggedMapInput();
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// The same slicing over a ROW of NF weighted features, a MAP<BIGINT, REAL>
// child each, output as a DICT of jagged tensors: every slice reads each
// feature's keys and weights. Four entries per row, no nulls.
SliceJaggedRowInput makeSliceJaggedWeightedRowInput() {
  constexpr vector_size_t kEntriesPerRow = 4;
  std::mt19937 rng(42);
  return makeSliceJaggedRowInputOf(
      [&](vector_size_t numRows) {
        return getMaker().mapVector<int64_t, float>(
            numRows,
            [&](auto) { return kEntriesPerRow; },
            [&](auto) {
              return std::uniform_int_distribution<int64_t>(0, 999'999)(rng);
            },
            [&](auto) {
              return std::uniform_real_distribution<float>(0.0, 1.0)(rng);
            });
      },
      encoder::DenseFeature().weighted().skipNulls());
}

BENCHMARK(rebatchEncoder_sliceJaggedRowWeighted, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached = makeSliceJaggedWeightedRowInput();
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// The same slicing over a nested ARRAY<ARRAY<float>> column with SINGLE output,
// every `nullEvery`th outer array null (0 for none), passed through `wrap`:
// every slice reads the outer arrays, the inner arrays and their elements, so a
// column whose decode must merge nulls is where decoding it once per input
// rather than once per slice shows. Four inner arrays of four elements per row.
// Built once per process, as runSliceJaggedRow's inputs are.
template <typename Wrap>
SliceJaggedRowInput makeSliceNestedArrayInput(
    vector_size_t nullEvery,
    Wrap wrap) {
  constexpr vector_size_t kInnerPerRow = 4;
  constexpr vector_size_t kElementsPerInner = 4;

  // The inner arrays, then the outer arrays grouping them.
  std::mt19937 rng(42);
  const auto numRows = static_cast<vector_size_t>(SIR);
  auto innerArrays = getMaker().arrayVector<float>(
      numRows * kInnerPerRow,
      [&](auto) { return kElementsPerInner; },
      [&](auto) {
        return std::uniform_real_distribution<float>(-1.0, 1.0)(rng);
      });
  std::vector<vector_size_t> offsets(numRows);
  std::vector<vector_size_t> nullRows;
  for (vector_size_t row = 0; row < numRows; ++row) {
    offsets[row] = row * kInnerPerRow;
    if (nullEvery != 0 && row % nullEvery == 0) {
      nullRows.push_back(row);
    }
  }

  // The column, and its nested jagged encoding.
  std::vector<velox::RowVectorPtr> inputs{getMaker().rowVector(
      {"col"}, {wrap(getMaker().arrayVector(offsets, innerArrays, nullRows))})};
  return {
      inputs[0],
      inputRowType(inputs),
      encoder::EncodingMetadata()
          .addColumn(
              "col",
              encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().skipNulls()))
                  .build())
          .build()};
}

// Control: flat arrays, whose decodes borrow everything.
BENCHMARK(rebatchEncoder_sliceNestedArrayFlat, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached = makeSliceNestedArrayInput(
        0, [](const velox::VectorPtr& flat) { return flat; });
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// A nullable dictionary over nullable arrays: the decoder merges their nulls.
BENCHMARK(rebatchEncoder_sliceNestedArrayDictNullable, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached =
        makeSliceNestedArrayInput(7, [](const velox::VectorPtr& flat) {
          return wrapReversedDict(flat, 10);
        });
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// The same slicing over a feature group of four EVENT features, a ROW of
// ARRAY<ARRAY<float>> children, every `nullEvery`th row of the ROW null (0 for
// none), passed through `wrap`: every slice reads each feature's events and
// their elements through the ROW, so a ROW whose decode must merge nulls is
// where decoding it once per input rather than once per slice shows. Four
// events of four elements per row. Built once per process, as
// runSliceJaggedRow's inputs are.
template <typename Wrap>
SliceJaggedRowInput makeSliceFeatureGroupInput(
    vector_size_t nullEvery,
    Wrap wrap) {
  constexpr int64_t kFeatures = 4;
  constexpr vector_size_t kEventsPerRow = 4;
  constexpr vector_size_t kElementsPerEvent = 4;

  // Each feature's events, and the group's EVENT element per feature.
  std::mt19937 rng(42);
  const auto numRows = static_cast<vector_size_t>(SIR);
  std::vector<vector_size_t> offsets(numRows);
  for (vector_size_t row = 0; row < numRows; ++row) {
    offsets[row] = row * kEventsPerRow;
  }
  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  auto group = encoder::FeatureGroup();
  for (int64_t id = 0; id < kFeatures; ++id) {
    names.push_back(std::to_string(id));
    children.push_back(
        getMaker().arrayVector(
            offsets,
            getMaker().arrayVector<float>(
                numRows * kEventsPerRow,
                [&](auto) { return kElementsPerEvent; },
                [&](auto) {
                  return std::uniform_real_distribution<float>(-1.0, 1.0)(rng);
                })));
    group.addFeature(
        id,
        encoder::JaggedFeature()
            .valueEncoding(
                encoder::JaggedFeature().valueEncoding(
                    encoder::DenseFeature().skipNulls()))
            .build());
  }

  // The ROW, its nulls, and the column.
  auto row = getMaker().rowVector(names, children);
  for (vector_size_t i = 0; nullEvery != 0 && i < numRows; i += nullEvery) {
    row->setNull(i, true);
  }
  std::vector<velox::RowVectorPtr> inputs{
      getMaker().rowVector({"col"}, {wrap(row)})};
  return {
      inputs[0],
      inputRowType(inputs),
      encoder::EncodingMetadata().addColumn("col", group.build()).build()};
}

// Control: a flat ROW, whose decodes borrow everything.
BENCHMARK(rebatchEncoder_sliceFeatureGroupFlat, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached = makeSliceFeatureGroupInput(
        0, [](const velox::VectorPtr& flat) { return flat; });
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// A nullable dictionary over a nullable ROW: the decoder merges their nulls.
BENCHMARK(rebatchEncoder_sliceFeatureGroupDictNullable, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached =
        makeSliceFeatureGroupInput(7, [](const velox::VectorPtr& flat) {
          return wrapReversedDict(flat, 10);
        });
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// The payload of the OPAQUE slice benchmarks: one value, which its encoder
// writes as the row's one value.
struct SliceOpaquePayload {
  int64_t value;
};

// The slice payload's encoder writes int64 values.
encoder::OpaqueValueTypes sliceOpaqueValueTypes(
    const encoder::FeatureValueEncoding& /*encoding*/,
    int64_t /*featureId*/) {
  return {.values = at::kLong};
}

// One feature, a value per non-null row, read from the payloads at the slice's
// rows.
int32_t encodeSliceOpaque(
    const detail::SourceView<std::shared_ptr<void>>& source,
    const encoder::FeatureValueEncoding& /*encoding*/,
    std::span<const int64_t> /*featureIds*/,
    int32_t firstRow,
    int32_t numRows,
    std::span<JaggedFeatureSink*> sinks) {
  // The sink commits exactly what it reserved: count the non-null rows.
  int64_t numValues = 0;
  for (int32_t row = 0; row < numRows; ++row) {
    numValues += !detail::isNullAt(source, firstRow + row);
  }

  // Reserve an offset per row and a value per non-null row.
  auto& sink = *sinks[0];
  int64_t base = 0;
  int64_t* offsets = sink.reserveOffsets(numRows, base);
  auto* values =
      reinterpret_cast<int64_t*>(sink.reserveValues(numValues, at::kLong));

  // Copy each non-null row's payload value.
  int64_t value = 0;
  for (int32_t row = 0; row < numRows; ++row) {
    offsets[row] = base + value;
    if (!detail::isNullAt(source, firstRow + row)) {
      values[value++] = static_cast<const SliceOpaquePayload*>(
                            detail::valueAt(source, firstRow + row).get())
                            ->value;
    }
  }
  sink.commit(numValues);
  sink.commitOffsets(numRows);
  return numRows;
}

// The same slicing over an OPAQUE column, every `nullEvery`th payload null (0
// for none), passed through `wrap`, that a registered encoder expands into one
// feature: every slice reads the payloads through their view, so a column whose
// view must merge nulls is where building it once per input rather than once
// per slice shows. Built once per process, as runSliceJaggedRow's inputs are.
template <typename Wrap>
SliceJaggedRowInput makeSliceOpaqueInput(vector_size_t nullEvery, Wrap wrap) {
  // Register the payload's encoder; registering it again is a no-op.
  encoder::registerOpaqueEncoderFn(
      std::type_index(typeid(SliceOpaquePayload)),
      &encodeSliceOpaque,
      &sliceOpaqueValueTypes);

  // One payload per non-null row.
  const auto numRows = static_cast<vector_size_t>(SIR);
  auto payloads =
      std::dynamic_pointer_cast<velox::FlatVector<std::shared_ptr<void>>>(
          velox::BaseVector::create(
              velox::OPAQUE<SliceOpaquePayload>(), numRows, getPool().get()));
  for (vector_size_t row = 0; row < numRows; ++row) {
    if (nullEvery != 0 && row % nullEvery == 0) {
      payloads->setNull(row, true);
    } else {
      payloads->set(row, std::make_shared<SliceOpaquePayload>(row));
    }
  }

  // The column, and its one feature.
  std::vector<velox::RowVectorPtr> inputs{
      getMaker().rowVector({"col"}, {wrap(payloads)})};
  return {
      inputs[0],
      inputRowType(inputs),
      encoder::EncodingMetadata()
          .addColumn(
              "col",
              encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build())
          .build()};
}

// Control: flat payloads, whose view borrows them.
BENCHMARK(rebatchEncoder_sliceOpaqueFlat, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached = makeSliceOpaqueInput(
        0, [](const velox::VectorPtr& flat) { return flat; });
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

// A nullable dictionary over nullable payloads: the view merges their nulls.
BENCHMARK(rebatchEncoder_sliceOpaqueDictNullable, iters) {
  const SliceJaggedRowInput* input = nullptr;
  BENCHMARK_SUSPEND {
    static const auto cached =
        makeSliceOpaqueInput(7, [](const velox::VectorPtr& flat) {
          return wrapReversedDict(flat, 10);
        });
    input = &cached;
  }
  runSliceJaggedRow(iters, *input);
}

BENCHMARK_DRAW_LINE();

// Before/after for variable-width embedding candidates: padded
// streaming (the fused encoder as of this diff) against the previous
// fragment-buffer + padded-cat fallback, replicated slice-for-slice by
// runEventEmbeddingFallback, so both sides emit identical batches and the
// comparison isolates overhead, not work.  The relative column is throughput
// as a percentage of streaming.  This runs arena-less; in production the
// streaming side additionally keeps batches in the batch arena (the fallback
// cat allocates standalone), which is where its end-to-end win comes from.
BENCHMARK(eventEmbeddingStreamed) {
  std::vector<velox::RowVectorPtr> inputs;
  encoder::TensorEncodingMetadata a11Meta;
  velox::RowTypePtr inputType;
  BENCHMARK_SUSPEND {
    inputs =
        generateEventEmbeddingInputs(NI, BMIN, BMAX, /*candidatesPerRow=*/4);
    inputType = inputRowType(inputs);
    a11Meta = encoder::EncodingMetadata()
                  .addColumn(
                      "col",
                      encoder::JaggedFeature()
                          .listOutput()
                          .valueEncoding(
                              encoder::JaggedFeature().valueEncoding(
                                  encoder::DenseFeature().noMask().featureType(
                                      encoder::DenseFeatureType::EMBEDDING)))
                          .build())
                  .build();
    runRebatchEncoder(inputs, a11Meta, inputType, TBS);
  }
  runRebatchEncoder(inputs, a11Meta, inputType, TBS);
}

BENCHMARK_RELATIVE(eventEmbeddingFallback) {
  std::vector<velox::RowVectorPtr> inputs;
  encoder::ColumnMetadata colMeta;
  BENCHMARK_SUSPEND {
    inputs =
        generateEventEmbeddingInputs(NI, BMIN, BMAX, /*candidatesPerRow=*/4);
    colMeta = encoder::JaggedFeature()
                  .listOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().noMask().featureType(
                              encoder::DenseFeatureType::EMBEDDING)))
                  .build();
    runEventEmbeddingFallback(inputs, colMeta, TBS);
  }
  runEventEmbeddingFallback(inputs, colMeta, TBS);
}

BENCHMARK_DRAW_LINE();

#undef TBS
#undef NI
#undef BMIN
#undef BMAX
#undef NF
#undef SIR

} // namespace
} // namespace facebook::a11

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  facebook::velox::memory::MemoryManager::testingSetInstance({});

  LOG(INFO) << "RebatchEncoder Benchmark configuration:";
  LOG(INFO) << "  target_batch_size: " << FLAGS_target_batch_size;
  LOG(INFO) << "  num_inputs:        " << FLAGS_num_inputs;
  LOG(INFO) << "  input_batch_min:   " << FLAGS_input_batch_min;
  LOG(INFO) << "  input_batch_max:   " << FLAGS_input_batch_max;
  LOG(INFO) << "  num_features:      " << FLAGS_num_features;

  // The catalog at the sizes and stream the flags ask for, after the
  // hand-written cases.
  using facebook::velox::vector_size_t;
  auto cases =
      facebook::a11::bench::catalog({.numFeatures = FLAGS_num_features});
  facebook::a11::bench::registerRebatchCases(
      __FILE__,
      std::move(cases),
      {
          .numInputs = FLAGS_num_inputs,
          .minRows = static_cast<vector_size_t>(FLAGS_input_batch_min),
          .maxRows = static_cast<vector_size_t>(FLAGS_input_batch_max),
          .targetBatchSize =
              static_cast<vector_size_t>(FLAGS_target_batch_size),
      });
  folly::runBenchmarks();
  return 0;
}
