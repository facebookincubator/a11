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

// Every case family has the same four parts:
//   makeX(rows, ...)              generates one input column.
//   xInput(params, suffix, ...)   an Input: the generator plus the name suffix,
//                                 pool key, rows and bytes that go with it.
//   xConfig(params, ...)          the a11 config.
//   addXCases(cases, params)      declares the configs and inputs, then lists
//                                 the cases as add(shape, config, input).
// A case is named shape + input suffix: the shape names the logical input and
// the config ("denseRowColMajor"), the suffix the data variant ("_someNulls").
// Config modifiers in the shape (ColMajor, Mask, SchemaIndex) tell apart the
// configs of one input.

#include "a11/benchmarks/BenchmarkCases.h"

#include <numeric>
#include <random>

#include <fmt/format.h>

#include "a11/benchmarks/BenchmarkUtils.h"
#include "a11/encoder/MetadataBuilder.h"

namespace facebook::a11::bench {
namespace {

using encoder::ColumnMetadata;
using velox::VectorPtr;

// An input column, independent of the config that encodes it.
struct Input {
  // Appended to the shape to name the case: "" or e.g. "_someNulls".
  std::string suffix;

  // BenchmarkCase::inputKey: names the generator and every parameter it uses.
  std::string key;

  // BenchmarkCase::batchSize.
  vector_size_t batchSize;

  std::function<VectorPtr(vector_size_t rows)> generate;

  // BenchmarkCase::bytesPerRow.
  int64_t bytesPerRow;
};

// Returns add(shape, config, input), which appends the case
// "<shape><input.suffix>" of `group` to `cases`.
auto caseAdder(std::vector<BenchmarkCase>& cases, std::string group) {
  return [&cases, group = std::move(group)](
             const std::string& shape,
             const ColumnMetadata& config,
             const Input& input) {
    cases.push_back({
        .name = shape + input.suffix,
        .shape = shape,
        .group = group,
        .inputKey = input.key,
        .batchSize = input.batchSize,
        .generate = input.generate,
        .config = config,
        .bytesPerRow = input.bytesPerRow,
    });
  };
}

// How wrapped() encodes an input column.
enum class Wrap {
  // A dictionary cycling over the first 16 rows, as a scan emits for a
  // low-cardinality column: the mapping is not the identity, so a11 gathers.
  kLowCardinalityDict,
  // A constant of the first row: every row aliases it.
  kConstant,
};

VectorPtr wrapColumn(const VectorPtr& base, Wrap wrap) {
  // Constant.
  const auto size = base->size();
  if (wrap == Wrap::kConstant) {
    return velox::BaseVector::wrapInConstant(size, 0, base);
  }

  // Low-cardinality dictionary.
  constexpr vector_size_t kDistinct = 16;
  auto indices =
      velox::AlignedBuffer::allocate<vector_size_t>(size, getPool().get());
  auto* rawIndices = indices->asMutable<vector_size_t>();
  for (vector_size_t i = 0; i < size; ++i) {
    rawIndices[i] = i % kDistinct;
  }
  return velox::BaseVector::wrapInDictionary(nullptr, indices, size, base);
}

// `input` with its column wrapped, as a reader's dictionary and constant
// encodings leave it.
Input wrapped(Input input, std::string suffix, Wrap wrap) {
  input.suffix = std::move(suffix);
  input.key = fmt::format("{}_wrap{}", input.key, static_cast<int>(wrap));
  input.generate = [generate = std::move(input.generate),
                    wrap](vector_size_t rows) {
    return wrapColumn(generate(rows), wrap);
  };
  return input;
}

// A uniformly random id in [0, 1M).
int64_t randomId(std::mt19937& rng) {
  return std::uniform_int_distribution<int64_t>(0, 999'999)(rng);
}

// A uniformly random float in [-1, 1).
float randomValue(std::mt19937& rng) {
  return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
}

// A ROW of `children` named "<firstName>", "<firstName + 1>", ...
VectorPtr numberedRow(std::vector<VectorPtr> children, int64_t firstName) {
  std::vector<std::string> names;
  names.reserve(children.size());
  for (size_t i = 0; i < children.size(); ++i) {
    names.push_back(std::to_string(firstName + static_cast<int64_t>(i)));
  }
  return getMaker().rowVector(names, std::move(children));
}

// Start offsets of `rows` arrays with lengths drawn by `length()`, and the
// elements they cover.
struct ArrayOffsets {
  std::vector<vector_size_t> offsets;
  vector_size_t numElements{0};
};

template <typename Length>
ArrayOffsets randomOffsets(vector_size_t rows, Length&& length) {
  ArrayOffsets result;
  result.offsets.reserve(rows);
  for (vector_size_t i = 0; i < rows; ++i) {
    result.offsets.push_back(result.numElements);
    result.numElements += length();
  }
  return result;
}

// ============================================================================
// Dense primitive: a single flat<float> feature.
// ============================================================================

// How the feature's values are encoded.
enum class PrimitiveEncoding {
  // Flat: the identity bulk-memcpy fast path.
  kFlat,
  // Dictionary: the non-identity value gather (index-clamp path).
  kDict,
  // Dictionary with null rows: the clamp stays active.
  kDictNulls,
  // Dictionary with a null buffer but no nulls: mayHaveNulls() is true but
  // hasNulls() is false, so this should track kDict.
  kDictEmptyNulls,
  // Flat with about 14% and 90% null rows.
  kSomeNulls,
  kMostlyNulls,
};

// Row r holds float(r).
VectorPtr makeDensePrimitive(vector_size_t rows, PrimitiveEncoding encoding) {
  // Flat values, with the null rows the encoding asks for.
  using enum PrimitiveEncoding;
  const auto nullMode = encoding == kSomeNulls ? NullMode::SOME
      : encoding == kMostlyNulls               ? NullMode::MOST
                                               : NullMode::NONE;
  auto flat = getMaker().flatVector<float>(
      rows,
      [](auto row) { return static_cast<float>(row); },
      nullFuncFor(nullMode));
  if (encoding == kFlat || encoding == kSomeNulls || encoding == kMostlyNulls) {
    return flat;
  }

  // Dictionary wrapper, with the nulls the encoding asks for.
  velox::BufferPtr nulls;
  if (encoding == PrimitiveEncoding::kDictNulls) {
    nulls = nullsEvery(rows, 8);
  } else if (encoding == PrimitiveEncoding::kDictEmptyNulls) {
    nulls = velox::allocateNulls(rows, getPool().get());
  }
  return velox::BaseVector::wrapInDictionary(
      nulls, scrambledIndices(rows), rows, flat);
}

Input densePrimitiveInput(
    const CaseParams& params,
    std::string suffix,
    PrimitiveEncoding encoding) {
  return {
      .suffix = std::move(suffix),
      .key = fmt::format("densePrimitive_{}", static_cast<int>(encoding)),
      .batchSize = params.batchSize,
      .generate =
          [encoding](vector_size_t rows) {
            return makeDensePrimitive(rows, encoding);
          },
      .bytesPerRow = sizeof(float),
  };
}

// Single output without a mask, or combined output with one.
enum class PrimitiveOutput { kSingle, kCombinedMask };

ColumnMetadata densePrimitiveConfig(PrimitiveOutput output) {
  if (output == PrimitiveOutput::kCombinedMask) {
    return encoder::DenseFeature().combinedOutput().build();
  }
  return encoder::DenseFeature().noMask().build();
}

void addDensePrimitiveCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs and inputs.
  using enum PrimitiveEncoding;
  const auto single = densePrimitiveConfig(PrimitiveOutput::kSingle);
  const auto combinedMask =
      densePrimitiveConfig(PrimitiveOutput::kCombinedMask);
  const auto flat = densePrimitiveInput(params, "", kFlat);
  const auto dict = densePrimitiveInput(params, "_dict", kDict);
  const auto dictNulls = densePrimitiveInput(params, "_dictNulls", kDictNulls);
  const auto dictEmptyNulls =
      densePrimitiveInput(params, "_dictEmptyNulls", kDictEmptyNulls);
  const auto someNulls = densePrimitiveInput(params, "_someNulls", kSomeNulls);
  const auto mostlyNulls =
      densePrimitiveInput(params, "_mostlyNulls", kMostlyNulls);

  // Cases.
  const auto add = caseAdder(cases, "densePrimitive");
  add("densePrimitive", single, flat);
  add("densePrimitive", single, dict);
  add("densePrimitive", single, dictNulls);
  add("densePrimitive", single, dictEmptyNulls);
  add("densePrimitiveCombinedMask", combinedMask, flat);
  add("densePrimitiveCombinedMask", combinedMask, someNulls);
  add("densePrimitiveCombinedMask", combinedMask, mostlyNulls);
}

// ============================================================================
// Multi-feature dense: numFeatures features in a ROW or MAP column.
// ============================================================================

VectorPtr makeDense(
    vector_size_t rows,
    uint32_t numFeatures,
    DenseInput input,
    NullMode nulls) {
  const auto batchSize = static_cast<uint32_t>(rows);
  switch (input) {
    case DenseInput::Row:
      return makeDenseRowVector(batchSize, numFeatures, nulls);
    case DenseInput::RowDouble:
      return makeDenseRowVector<double>(batchSize, numFeatures, nulls);
    case DenseInput::RowDict:
      return makeDenseRowDictVector(batchSize, numFeatures, nulls);
    case DenseInput::RowDictDict:
      return makeDenseRowDictDictVector(batchSize, numFeatures, nulls);
    case DenseInput::Map:
      return makeDenseMapVector(batchSize, numFeatures, nulls);
  }
  return makeDenseRowVector(batchSize, numFeatures, nulls);
}

Input denseInput(
    const CaseParams& params,
    std::string suffix,
    DenseInput input,
    NullMode nulls) {
  const auto numFeatures = params.numFeatures;
  const int64_t elementBytes =
      input == DenseInput::RowDouble ? sizeof(double) : sizeof(float);
  return {
      .suffix = std::move(suffix),
      .key = fmt::format(
          "dense_{}_{}_{}",
          static_cast<int>(input),
          static_cast<int>(nulls),
          numFeatures),
      .batchSize = params.batchSize,
      .generate =
          [numFeatures, input, nulls](vector_size_t rows) {
            return makeDense(rows, numFeatures, input, nulls);
          },
      .bytesPerRow = elementBytes * numFeatures,
  };
}

// Combined or dictionary output with one feature id per input feature.
struct DenseLayout {
  bool mask{false};
  bool columnMajor{false};
  bool dictOutput{false};
};

ColumnMetadata denseConfig(const CaseParams& params, DenseLayout layout) {
  auto builder =
      encoder::DenseFeature().featureIds(featureIds(params.numFeatures));
  if (layout.dictOutput) {
    builder.dictOutput();
  } else {
    builder.combinedOutput();
  }
  if (!layout.mask) {
    builder.noMask();
  }
  if (layout.columnMajor) {
    builder.columnMajor();
  }
  return builder.build();
}

// Layout paths, null-free, no mask.
void addDenseLayoutCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs and inputs.
  const auto rowMajor = denseConfig(params, {});
  const auto colMajor = denseConfig(params, {.columnMajor = true});
  const auto row = denseInput(params, "", DenseInput::Row, NullMode::NONE);
  const auto map = denseInput(params, "", DenseInput::Map, NullMode::NONE);

  // Cases.
  const auto add = caseAdder(cases, "denseLayout");
  add("denseRow", rowMajor, row);
  add("denseRowColMajor", colMajor, row);
  add("denseMap", rowMajor, map);
  add("denseMapColMajor", colMajor, map);
}

// Null, dictionary, all-null-child, 8-byte, mask and dictionary-output
// variants. Nulls reach the column-major bulk path's patch loop; dictionary
// children reach the per-column gather path, and a second dictionary layer is
// where indices are still copied.
void addDenseVariantCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs.
  const auto rowMajor = denseConfig(params, {});
  const auto colMajor = denseConfig(params, {.columnMajor = true});
  const auto rowMask = denseConfig(params, {.mask = true});
  const auto colMajorMask =
      denseConfig(params, {.mask = true, .columnMajor = true});
  const auto rowDictMask =
      denseConfig(params, {.mask = true, .dictOutput = true});

  // Inputs.
  using enum DenseInput;
  const auto row = denseInput(params, "", Row, NullMode::NONE);
  const auto someNulls = denseInput(params, "_someNulls", Row, NullMode::SOME);
  const auto mostlyNulls =
      denseInput(params, "_mostlyNulls", Row, NullMode::MOST);
  const auto allNulls = denseInput(params, "_allNulls", Row, NullMode::ALL);
  const auto dictChild =
      denseInput(params, "_dictChild", RowDict, NullMode::NONE);
  const auto dictChildNulls =
      denseInput(params, "_dictChildNulls", RowDict, NullMode::SOME);
  const auto dictDictChild =
      denseInput(params, "_dictDictChild", RowDictDict, NullMode::NONE);
  const auto rowDouble = denseInput(params, "", RowDouble, NullMode::NONE);
  const auto rowDoubleSomeNulls =
      denseInput(params, "_someNulls", RowDouble, NullMode::SOME);
  const auto map = denseInput(params, "", Map, NullMode::NONE);
  const auto mapDict = wrapped(map, "_dict", Wrap::kLowCardinalityDict);
  const auto mapSomeNulls =
      denseInput(params, "_someNulls", Map, NullMode::SOME);
  const auto mapMostlyNulls =
      denseInput(params, "_mostlyNulls", Map, NullMode::MOST);

  // Cases.
  const auto add = caseAdder(cases, "denseVariants");
  add("denseRowColMajor", colMajor, someNulls);
  add("denseRowColMajor", colMajor, mostlyNulls);
  add("denseRowColMajor", colMajor, dictChild);
  add("denseRowColMajor", colMajor, dictChildNulls);
  add("denseRowColMajorMask", colMajorMask, dictChild);
  add("denseRowMask", rowMask, allNulls);
  add("denseRowColMajorMask", colMajorMask, allNulls);
  add("denseRow", rowMajor, dictDictChild);
  add("denseRowColMajor", colMajor, dictDictChild);
  add("denseRow", rowMajor, dictChild);
  add("denseRow", rowMajor, dictChildNulls);
  add("denseRow", rowMajor, someNulls);
  add("denseRow", rowMajor, mostlyNulls);
  add("denseRowDouble", rowMajor, rowDouble);
  add("denseRowDouble", rowMajor, rowDoubleSomeNulls);
  add("denseRowMask", rowMask, row);
  add("denseRowMask", rowMask, someNulls);
  add("denseRowDictOutputMask", rowDictMask, row);
  add("denseMapMask", rowMask, map);
  add("denseMapMask", rowMask, mapDict);
  add("denseRowMask", rowMask, mostlyNulls);
  add("denseRowColMajorMask", colMajorMask, row);
  add("denseRowColMajorMask", colMajorMask, someNulls);
  add("denseRowColMajorMask", colMajorMask, mostlyNulls);
  add("denseMapMask", rowMask, mapSomeNulls);
  add("denseMapMask", rowMask, mapMostlyNulls);
  add("denseMapColMajorMask", colMajorMask, map);
  add("denseMapColMajorMask", colMajorMask, mapSomeNulls);
  add("denseMapColMajorMask", colMajorMask, mapMostlyNulls);
}

// ============================================================================
// Embedding: ROW<ARRAY<float>> to a [N, D] padded dense tensor, one input per
// copy tier plus the flagged-but-clean null buffer.
// ============================================================================

Input embeddingInput(
    const CaseParams& params,
    std::string suffix,
    EmbeddingShape shape) {
  const auto dim = params.embeddingDim;
  return {
      .suffix = std::move(suffix),
      .key = fmt::format("embedding_{}_{}", static_cast<int>(shape), dim),
      .batchSize = params.batchSize,
      .generate =
          [dim, shape](vector_size_t rows) {
            return makeEmbeddingRow(static_cast<uint32_t>(rows), dim, shape);
          },
      .bytesPerRow = static_cast<int64_t>(dim * sizeof(float)),
  };
}

ColumnMetadata embeddingConfig() {
  return encoder::DenseFeature()
      .embedding()
      .listOutput()
      .noMask()
      .featureIds({1})
      .build();
}

void addEmbeddingCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Config and inputs.
  using enum EmbeddingShape;
  const auto config = embeddingConfig();
  const auto square = embeddingInput(params, "", Square);
  const auto flaggedClean =
      embeddingInput(params, "_flaggedClean", FlaggedClean);
  const auto ragged = embeddingInput(params, "_ragged", Ragged);
  const auto nullRows = embeddingInput(params, "_nullRows", NullRows);
  const auto dict = embeddingInput(params, "_dict", Dict);

  // Cases.
  const auto add = caseAdder(cases, "embedding");
  add("embedding", config, square);
  add("embedding", config, flaggedClean);
  add("embedding", config, ragged);
  add("embedding", config, nullRows);
  add("embedding", config, dict);
}

// ============================================================================
// Passthrough: MAP<INT, ARRAY<BOOLEAN>>, one short numeric array per row, each
// becoming its own Tuple(data, mask). Booleans build their view rather than
// borrow it, so a view rebuilt per array would make the batch grow
// quadratically.
// ============================================================================

constexpr vector_size_t kPassthroughArraySize = 4;

VectorPtr makePassthroughNumericArrays(vector_size_t rows) {
  std::vector<vector_size_t> offsets(rows);
  std::iota(offsets.begin(), offsets.end(), 0);
  auto& maker = getMaker();
  return maker.mapVector(
      offsets,
      maker.flatVector<int32_t>(rows, [](auto row) { return row; }),
      maker.arrayVector<bool>(
          rows,
          [](auto) { return kPassthroughArraySize; },
          [](auto idx) { return idx % 3 == 0; }));
}

Input passthroughInput(const CaseParams& params, std::string suffix) {
  return {
      .suffix = std::move(suffix),
      .key = "passthroughNumericArrays",
      .batchSize = params.batchSize,
      .generate = makePassthroughNumericArrays,
      .bytesPerRow = kPassthroughArraySize * 2,
  };
}

ColumnMetadata passthroughConfig() {
  return encoder::PassthroughFeature().build();
}

void addPassthroughCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Config and inputs.
  const auto config = passthroughConfig();
  const auto numericArrays = passthroughInput(params, "");

  // Cases.
  const auto add = caseAdder(cases, "passthrough");
  add("passthroughNumericArrays", config, numericArrays);
}

// ============================================================================
// Jagged map: MAP<INT, ARRAY<T>> with every feature's arrays sharing one
// elements vector, so per-feature work over the whole vector shows up
// multiplied by numFeatures. Dictionary output.
// ============================================================================

VectorPtr makeJaggedMap(
    vector_size_t rows,
    uint32_t numFeatures,
    vector_size_t length,
    JaggedElements elements) {
  return makeOuterFeatureMap<int32_t>(
      static_cast<uint32_t>(rows),
      numFeatures,
      NullMode::NONE,
      jaggedArrays(elements, rows * numFeatures, length));
}

Input jaggedMapInput(
    const CaseParams& params,
    std::string suffix,
    JaggedElements elements) {
  const auto numFeatures = params.numFeatures;
  const auto length = static_cast<vector_size_t>(params.rowLength);
  return {
      .suffix = std::move(suffix),
      .key = fmt::format(
          "jaggedMap_{}_{}_{}",
          static_cast<int>(elements),
          numFeatures,
          length),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [numFeatures, length, elements](vector_size_t rows) {
            return makeJaggedMap(rows, numFeatures, length, elements);
          },
      .bytesPerRow = static_cast<int64_t>(numFeatures) * length *
          jaggedElementBytes(elements),
  };
}

ColumnMetadata jaggedMapConfig(
    const CaseParams& params,
    encoder::NullHandling nullHandling,
    encoder::FeatureOutputFormat outputFormat =
        encoder::FeatureOutputFormat::DICT) {
  return encoder::JaggedFeature()
      .valueEncoding(encoder::DenseFeature().nullHandling(nullHandling))
      .outputFormat(outputFormat)
      .featureIds(featureIds(params.numFeatures))
      .build();
}

void addJaggedMapCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs.
  using encoder::NullHandling;
  const auto noMask = jaggedMapConfig(params, NullHandling::NO_MASK);
  const auto skip = jaggedMapConfig(params, NullHandling::SKIP);
  const auto mask = jaggedMapConfig(params, NullHandling::ADD_MASK);

  // Inputs.
  using enum JaggedElements;
  const auto flat = jaggedMapInput(params, "_flat", kFlat);
  const auto flatNulls = jaggedMapInput(params, "_flatNulls", kFlatNulls);
  const auto dictNulls = jaggedMapInput(params, "_dictNulls", kDictNulls);
  const auto dictDict = jaggedMapInput(params, "_dictDict", kDictDict);
  const auto boolean = jaggedMapInput(params, "_bool", kBool);
  const auto boolNulls = jaggedMapInput(params, "_boolNulls", kBoolNulls);
  const auto constant = jaggedMapInput(params, "_constant", kConstant);

  // Cases.
  const auto add = caseAdder(cases, "jaggedMap");
  add("jaggedMap", noMask, flat);
  add("jaggedMapSkip", skip, flatNulls);
  add("jaggedMapMask", mask, flatNulls);
  add("jaggedMapSkip", skip, dictNulls);
  add("jaggedMapMask", mask, dictNulls);
  add("jaggedMap", noMask, dictDict);
  add("jaggedMap", noMask, boolean);
  add("jaggedMapSkip", skip, boolNulls);
  add("jaggedMap", noMask, constant);
}

// ============================================================================
// Sparse array and map: fixed-length ids. The array is one ARRAY<BIGINT>
// feature; the map holds numFeatures weighted id maps, MAP<INT, MAP<INT,
// REAL>>, one dictionary entry each.
// ============================================================================

constexpr vector_size_t kSparseLength = 50;

VectorPtr makeSparseArray(vector_size_t rows) {
  std::mt19937 rng(42);
  return getMaker().arrayVector<int64_t>(
      rows,
      [](auto) { return kSparseLength; },
      [&](auto) { return randomId(rng); });
}

VectorPtr makeSparseWeightedMap(vector_size_t rows, uint32_t numFeatures) {
  // The weighted id maps, numFeatures per row.
  auto& maker = getMaker();
  std::mt19937 rng(42);
  const auto numMaps = rows * static_cast<vector_size_t>(numFeatures);
  auto idMaps = maker.mapVector<int32_t, float>(
      numMaps,
      [](auto) { return kSparseLength; },
      [&](auto) { return static_cast<int32_t>(randomId(rng)); },
      [&](auto) {
        return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
      });

  // The feature map over them.
  const auto ids = featureIds(numFeatures);
  auto keys = maker.flatVector<int32_t>(numMaps, [&](auto i) {
    return static_cast<int32_t>(ids[i % numFeatures]);
  });
  std::vector<vector_size_t> offsets(rows);
  for (vector_size_t i = 0; i < rows; ++i) {
    offsets[i] = i * static_cast<vector_size_t>(numFeatures);
  }
  return maker.mapVector(offsets, keys, idMaps);
}

Input sparseArrayInput(const CaseParams& params, std::string suffix) {
  return {
      .suffix = std::move(suffix),
      .key = "sparseArray",
      .batchSize = params.batchSize,
      .generate = makeSparseArray,
      .bytesPerRow = kSparseLength * sizeof(int64_t),
  };
}

Input sparseWeightedMapInput(const CaseParams& params, std::string suffix) {
  const auto numFeatures = params.numFeatures;
  return {
      .suffix = std::move(suffix),
      .key = fmt::format("sparseWeightedMap_{}", numFeatures),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [numFeatures](vector_size_t rows) {
            return makeSparseWeightedMap(rows, numFeatures);
          },
      .bytesPerRow = static_cast<int64_t>(
          numFeatures * kSparseLength * (sizeof(int64_t) + sizeof(float))),
  };
}

// Skips null ids. The array is a single feature: single output. The weighted
// map has one dictionary entry per feature.
ColumnMetadata sparseConfig(const CaseParams& params, bool weighted) {
  if (!weighted) {
    return encoder::JaggedFeature()
        .valueEncoding(encoder::DenseFeature().skipNulls())
        .build();
  }
  return encoder::JaggedFeature()
      .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
      .dictOutput()
      .featureIds(featureIds(params.numFeatures))
      .build();
}

void addSparseCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs and inputs.
  const auto array = sparseConfig(params, /*weighted=*/false);
  const auto arrayLengths =
      encoder::JaggedFeature()
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .lengths()
          .build();
  const auto weightedMap = sparseConfig(params, /*weighted=*/true);
  const auto flat = sparseArrayInput(params, "");
  const auto dict = wrapped(flat, "_dict", Wrap::kLowCardinalityDict);
  const auto constant = wrapped(flat, "_constant", Wrap::kConstant);
  const auto weighted = sparseWeightedMapInput(params, "");

  // Cases.
  const auto add = caseAdder(cases, "sparse");
  add("sparseArray", array, flat);
  add("sparseArray", array, dict);
  add("sparseArray", array, constant);
  add("sparseArrayLengths", arrayLengths, flat);
  add("sparseWeighted", weightedMap, weighted);
}

// ============================================================================
// Sparse combined: a ROW of id-array features to one KeyedJaggedTensor. The
// sizes reproduce production captures, scaled down.
// ============================================================================

enum class CombinedInput {
  // 32 BIGINT id arrays of mean length 128 (a production id-list column has
  // ~245 features of mean length ~1250).
  kIds,
  // The same with INTEGER ids.
  kIntegerIds,
  // 11 arrays of (id, weight) rows of mean length 64.
  kWeightedIds,
  // The same with INTEGER ids.
  kIntegerWeightedIds,
  // 31 BIGINT arrays sharing each row's length, mean 64, half their values 0.
  // 31 is the bitmask format's cap.
  kPresenceBits,
};

// Arrays of `numFeatures` features with lengths uniform in [1, 2 * mean).
template <typename IdT>
VectorPtr makeIdArrays(
    vector_size_t rows,
    uint32_t numFeatures,
    uint32_t meanLength,
    bool weighted) {
  std::mt19937 rng(42);
  auto& maker = getMaker();
  std::vector<VectorPtr> features;
  for (uint32_t f = 0; f < numFeatures; ++f) {
    // Lengths.
    const auto [offsets, numElements] = randomOffsets(rows, [&] {
      return static_cast<vector_size_t>(
          std::uniform_int_distribution<uint32_t>(1, 2 * meanLength - 1)(rng));
    });

    // Ids, with weights if asked.
    VectorPtr elements = maker.flatVector<IdT>(
        numElements, [&](auto) { return static_cast<IdT>(randomId(rng)); });
    if (weighted) {
      auto weights = maker.flatVector<float>(numElements, [&](auto) {
        return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
      });
      elements = maker.rowVector({"id", "weight"}, {elements, weights});
    }
    features.push_back(maker.arrayVector(offsets, elements));
  }
  return numberedRow(std::move(features), 0);
}

// Arrays of `numFeatures` features sharing each row's length, uniform in
// [1, 2 * mean), with values 0 or positive at equal odds.
VectorPtr makePresenceBits(
    vector_size_t rows,
    uint32_t numFeatures,
    uint32_t meanLength) {
  // Lengths, shared by every feature.
  std::mt19937 rng(42);
  const auto [offsets, numElements] = randomOffsets(rows, [&] {
    return static_cast<vector_size_t>(
        std::uniform_int_distribution<uint32_t>(1, 2 * meanLength - 1)(rng));
  });

  // Values.
  std::vector<VectorPtr> features;
  for (uint32_t f = 0; f < numFeatures; ++f) {
    auto values = getMaker().flatVector<int64_t>(numElements, [&](auto) {
      return std::uniform_int_distribution<int64_t>(0, 1)(rng) *
          (randomId(rng) + 1);
    });
    features.push_back(getMaker().arrayVector(offsets, values));
  }
  return numberedRow(std::move(features), 0);
}

VectorPtr makeCombined(vector_size_t rows, CombinedInput input) {
  switch (input) {
    case CombinedInput::kIds:
      return makeIdArrays<int64_t>(rows, 32, 128, /*weighted=*/false);
    case CombinedInput::kIntegerIds:
      return makeIdArrays<int32_t>(rows, 32, 128, /*weighted=*/false);
    case CombinedInput::kWeightedIds:
      return makeIdArrays<int64_t>(rows, 11, 64, /*weighted=*/true);
    case CombinedInput::kIntegerWeightedIds:
      return makeIdArrays<int32_t>(rows, 11, 64, /*weighted=*/true);
    case CombinedInput::kPresenceBits:
      return makePresenceBits(rows, 31, 64);
  }
  return makeIdArrays<int64_t>(rows, 32, 128, /*weighted=*/false);
}

Input combinedInput(
    const CaseParams& params,
    std::string suffix,
    CombinedInput input) {
  // Bytes per row: features x mean length x element bytes.
  using enum CombinedInput;
  const int64_t bytesPerRow = [&]() -> int64_t {
    switch (input) {
      case kIds:
        return 32 * 128 * sizeof(int64_t);
      case kIntegerIds:
        return 32 * 128 * sizeof(int32_t);
      case kWeightedIds:
        return 11 * 64 * (sizeof(int64_t) + sizeof(float));
      case kIntegerWeightedIds:
        return 11 * 64 * (sizeof(int32_t) + sizeof(float));
      case kPresenceBits:
        return 31 * 64 * sizeof(int64_t);
    }
    return 0;
  }();
  return {
      .suffix = std::move(suffix),
      .key = fmt::format("combined_{}", static_cast<int>(input)),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [input](vector_size_t rows) { return makeCombined(rows, input); },
      .bytesPerRow = bytesPerRow,
  };
}

// Combined output with lengths over `values`, with the KJT index type.
template <typename Values>
ColumnMetadata combinedConfig(
    Values values,
    encoder::KjtIndexType indexType = encoder::KjtIndexType::INT64) {
  auto config = encoder::JaggedFeature()
                    .combinedOutput()
                    .lengths()
                    .valueEncoding(std::move(values))
                    .build();
  encoder::setColumnKjtIndexType(config, indexType);
  return config;
}

// SchemaIndex: KJT lengths and weighted ids take the input's id type rather
// than int64, as the legacy converter writes them.
void addCombinedCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs.
  using encoder::KjtIndexType;
  const auto idsValues = encoder::DenseFeature().skipNulls();
  const auto weightedValues = encoder::DenseFeature().weighted().skipNulls();
  const auto ids = combinedConfig(idsValues);
  const auto idsSchema = combinedConfig(idsValues, KjtIndexType::SCHEMA);
  const auto weighted = combinedConfig(weightedValues);
  const auto weightedSchema =
      combinedConfig(weightedValues, KjtIndexType::SCHEMA);
  const auto bitmask = combinedConfig(encoder::BitmaskFeature());

  // Inputs.
  using enum CombinedInput;
  const auto idArrays = combinedInput(params, "", kIds);
  const auto integerIdArrays = combinedInput(params, "_integer", kIntegerIds);
  const auto weightedIdArrays = combinedInput(params, "", kWeightedIds);
  const auto integerWeightedIdArrays =
      combinedInput(params, "_integer", kIntegerWeightedIds);
  const auto presenceBits = combinedInput(params, "", kPresenceBits);

  // Cases.
  const auto add = caseAdder(cases, "sparseCombined");
  add("sparseCombined", ids, idArrays);
  add("sparseCombined", ids, integerIdArrays);
  add("sparseCombinedSchemaIndex", idsSchema, idArrays);
  add("sparseCombinedSchemaIndex", idsSchema, integerIdArrays);
  add("sparseWeightedCombined", weighted, weightedIdArrays);
  add("sparseWeightedCombined", weighted, integerWeightedIdArrays);
  add("sparseWeightedCombinedSchemaIndex", weightedSchema, weightedIdArrays);
  add("sparseWeightedCombinedSchemaIndex",
      weightedSchema,
      integerWeightedIdArrays);
  add("presenceBitmask", bitmask, presenceBits);
}

// ============================================================================
// Sequence events: a ROW of features "10", "11", ..., each an ARRAY of
// fixed-length ARRAY<BIGINT> events.
// ============================================================================

struct EventSizes {
  uint32_t numFeatures;
  vector_size_t eventsPerRow;
  vector_size_t elementsPerEvent;
};

VectorPtr makeSequenceEvents(vector_size_t rows, EventSizes sizes) {
  // Row offsets, the same for every feature.
  std::mt19937 rng(42);
  auto& maker = getMaker();
  std::vector<vector_size_t> offsets(rows);
  for (vector_size_t i = 0; i < rows; ++i) {
    offsets[i] = i * sizes.eventsPerRow;
  }

  // Features.
  std::vector<VectorPtr> features;
  for (uint32_t f = 0; f < sizes.numFeatures; ++f) {
    auto events = maker.arrayVector<int64_t>(
        rows * sizes.eventsPerRow,
        [&](auto) { return sizes.elementsPerEvent; },
        [&](auto) { return randomId(rng); });
    features.push_back(maker.arrayVector(offsets, events));
  }
  return numberedRow(std::move(features), 10);
}

// Multi-feature inputs use the jagged row count.
Input sequenceEventInput(
    const CaseParams& params,
    std::string suffix,
    EventSizes sizes) {
  return {
      .suffix = std::move(suffix),
      .key = fmt::format(
          "sequenceEvents_{}_{}_{}",
          sizes.numFeatures,
          sizes.eventsPerRow,
          sizes.elementsPerEvent),
      .batchSize =
          sizes.numFeatures > 1 ? params.jaggedBatchSize : params.batchSize,
      .generate =
          [sizes](vector_size_t rows) {
            return makeSequenceEvents(rows, sizes);
          },
      .bytesPerRow = static_cast<int64_t>(
          sizes.numFeatures * sizes.eventsPerRow * sizes.elementsPerEvent *
          sizeof(int64_t)),
  };
}

// A feature group of `numFeatures` EVENT features, as a sequence column is
// encoded: each its own dictionary entry with per-row lengths, null values
// skipped.
ColumnMetadata sequenceEventConfig(int64_t firstId, uint32_t numFeatures) {
  encoder::FeatureGroup group;
  for (uint32_t f = 0; f < numFeatures; ++f) {
    const int64_t id = firstId + f;
    group.addFeature(
        id,
        encoder::JaggedFeature()
            .valueEncoding(
                encoder::JaggedFeature().valueEncoding(
                    encoder::DenseFeature().skipNulls()))
            .dictOutput()
            .featureIds({id})
            .lengths()
            .build());
  }
  return group.build();
}

// Every feature combined into one jagged tensor of KJT events, with per-row
// lengths at both levels.
ColumnMetadata eventCombinedConfig() {
  return encoder::JaggedFeature()
      .combinedOutput()
      .lengths()
      .valueEncoding(
          encoder::JaggedFeature().valueEncoding(
              encoder::DenseFeature().noMask()))
      .build();
}

// The wide row is where the per-slice feature-id-to-child map, O(children),
// could cost something against the encode. The candidate events reproduce a
// production candidate id-list column (42 features, ~2.5 candidates per row).
void addSequenceEventCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs and inputs.
  constexpr EventSizes kEvents{1, 5, 10};
  constexpr EventSizes kWideEvents{50, 5, 10};
  constexpr EventSizes kCandidates{42, 3, 32};
  const auto events = sequenceEventInput(params, "", kEvents);
  const auto wideEvents = sequenceEventInput(params, "", kWideEvents);
  const auto candidates = sequenceEventInput(params, "", kCandidates);

  // Cases.
  const auto add = caseAdder(cases, "sequenceEvent");
  add("sequenceEvent", sequenceEventConfig(10, kEvents.numFeatures), events);
  add("sequenceEventWideRow",
      sequenceEventConfig(10, kWideEvents.numFeatures),
      wideEvents);
  add("sparseEventCombined", eventCombinedConfig(), candidates);
}

// ============================================================================
// Embedding features: a ROW of embedding features with fixed per-feature
// widths, at the widths production captures measured. Either one ARRAY<REAL>
// per row, or an ARRAY of candidates per row, a fifth of them empty, of REAL
// or of DOUBLE.
// ============================================================================

enum class EmbeddingFeatures { kRows, kCandidates, kCandidates64 };

const std::vector<uint32_t>& embeddingWidths(EmbeddingFeatures features) {
  static const std::vector<uint32_t> kRowWidths{64, 128, 1024};
  static const std::vector<uint32_t> kCandidateWidths{
      64, 100, 128, 100, 128, 100};
  return features == EmbeddingFeatures::kRows ? kRowWidths : kCandidateWidths;
}

// Up to 4 candidates per row.
constexpr uint32_t kMaxCandidates = 4;

VectorPtr makeEmbeddingFeatures(
    vector_size_t rows,
    EmbeddingFeatures features) {
  std::mt19937 rng(42);
  auto& maker = getMaker();
  std::vector<VectorPtr> children;
  for (auto width : embeddingWidths(features)) {
    // One embedding per row.
    const auto dim = static_cast<vector_size_t>(width);
    if (features == EmbeddingFeatures::kRows) {
      children.push_back(maker.arrayVector<float>(
          rows,
          [&](auto) { return dim; },
          [&](auto) { return randomValue(rng); }));
      continue;
    }

    // Candidates per row, a fifth of them empty.
    const auto [offsets, numCandidates] = randomOffsets(rows, [&] {
      return static_cast<vector_size_t>(
          std::uniform_int_distribution<uint32_t>(1, kMaxCandidates)(rng));
    });
    std::vector<vector_size_t> widths(numCandidates);
    for (auto& candidateWidth : widths) {
      candidateWidth =
          std::uniform_int_distribution<uint32_t>(0, 4)(rng) == 0 ? 0 : dim;
    }
    const auto sizeAt = [&](auto i) { return widths[i]; };
    const auto valueAt = [&](auto) { return randomValue(rng); };
    auto candidates = features == EmbeddingFeatures::kCandidates64
        ? maker.arrayVector<double>(numCandidates, sizeAt, valueAt)
        : maker.arrayVector<float>(numCandidates, sizeAt, valueAt);
    children.push_back(maker.arrayVector(offsets, candidates));
  }
  return numberedRow(std::move(children), 0);
}

// Candidates are jagged multi-feature rows: the jagged row count.
Input embeddingFeaturesInput(
    const CaseParams& params,
    std::string suffix,
    EmbeddingFeatures features) {
  // Values per row: the widths, times the mean non-empty candidates per row.
  const auto& widths = embeddingWidths(features);
  const auto widthSum = std::accumulate(widths.begin(), widths.end(), 0.0);
  const bool candidates = features != EmbeddingFeatures::kRows;
  const double valuesPerRow =
      candidates ? widthSum * (1 + kMaxCandidates) / 2 * 4 / 5 : widthSum;
  const auto valueBytes = features == EmbeddingFeatures::kCandidates64
      ? sizeof(double)
      : sizeof(float);
  return {
      .suffix = std::move(suffix),
      .key = fmt::format("embeddingFeatures_{}", static_cast<int>(features)),
      .batchSize = candidates ? params.jaggedBatchSize : params.batchSize,
      .generate =
          [features](vector_size_t rows) {
            return makeEmbeddingFeatures(rows, features);
          },
      .bytesPerRow = static_cast<int64_t>(valuesPerRow * valueBytes),
  };
}

// List output: one tensor per feature. Candidates have per-row lengths at both
// levels. kCandidates64 declares float64 values on the leaf.
ColumnMetadata embeddingFeaturesConfig(EmbeddingFeatures features) {
  if (features == EmbeddingFeatures::kRows) {
    return encoder::DenseFeature().embedding().listOutput().noMask().build();
  }
  auto values = encoder::DenseFeature().noMask().embedding();
  if (features == EmbeddingFeatures::kCandidates64) {
    values.valueType(encoder::TensorDtype::FLOAT64);
  }
  return encoder::JaggedFeature()
      .listOutput()
      .lengths()
      .valueEncoding(encoder::JaggedFeature().valueEncoding(std::move(values)))
      .build();
}

void addEmbeddingFeatureCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs and inputs.
  using enum EmbeddingFeatures;
  const auto rowsConfig = embeddingFeaturesConfig(kRows);
  const auto candidatesConfig = embeddingFeaturesConfig(kCandidates);
  const auto candidates64Config = embeddingFeaturesConfig(kCandidates64);
  const auto rows = embeddingFeaturesInput(params, "", kRows);
  const auto candidates = embeddingFeaturesInput(params, "", kCandidates);
  const auto candidates64 = embeddingFeaturesInput(params, "", kCandidates64);

  // Cases.
  const auto add = caseAdder(cases, "embeddingFeatures");
  add("rowEmbedding", rowsConfig, rows);
  add("candidateEmbedding", candidatesConfig, candidates);
  add("candidateEmbedding64", candidates64Config, candidates64);
}

// ============================================================================
// Id lists: numFeatures BIGINT id arrays per row, as id-list features
// arrive, in a MAP or a ROW. Null ids skipped, one entry per feature.
// ============================================================================

enum class IdListInput {
  // MAP<INT, ARRAY<BIGINT>>.
  kMap,
  // The same with about 14% and 90% null rows.
  kMapSomeNulls,
  kMapMostlyNulls,
  // Dictionary-encoded ids: the non-identity value gather.
  kMapDictIds,
  // A null buffer on the ids with no nulls set: hasNulls() normalizes it, so
  // the run takes the NeverNull bulk copy.
  kMapFlaggedClean,
  // Ids repeating within a row, for deduplication.
  kMapDuplicates,
  // ROW<ARRAY<BIGINT>...>.
  kRow,
  kRowFlaggedClean,
};

VectorPtr makeIdLists(
    vector_size_t rows,
    uint32_t numFeatures,
    uint32_t length,
    IdListInput input) {
  using enum IdListInput;
  const auto batchSize = static_cast<uint32_t>(rows);
  switch (input) {
    case kMap:
      return makeSparseMultiCatVector(
          batchSize, numFeatures, length, NullMode::NONE);
    case kMapSomeNulls:
      return makeSparseMultiCatVector(
          batchSize, numFeatures, length, NullMode::SOME);
    case kMapMostlyNulls:
      return makeSparseMultiCatVector(
          batchSize, numFeatures, length, NullMode::MOST);
    case kMapDictIds:
      return makeSparseMultiCatVectorDict(
          batchSize, numFeatures, length, NullMode::NONE);
    case kMapFlaggedClean:
      return flaggedClean(makeSparseMultiCatVector(
          batchSize, numFeatures, length, NullMode::NONE));
    case kMapDuplicates:
      return makeDeduplicatedSparseMultiCatVector(
          batchSize, numFeatures, length, NullMode::NONE);
    case kRow:
      return makeSparseMultiCatRowVector(
          batchSize, numFeatures, length, NullMode::NONE);
    case kRowFlaggedClean:
      return flaggedClean(makeSparseMultiCatRowVector(
          batchSize, numFeatures, length, NullMode::NONE));
  }
  return makeSparseMultiCatVector(
      batchSize, numFeatures, length, NullMode::NONE);
}

Input idListInput(
    const CaseParams& params,
    std::string suffix,
    IdListInput input) {
  const auto numFeatures = params.numFeatures;
  const auto length = params.rowLength;
  return {
      .suffix = std::move(suffix),
      .key = fmt::format(
          "idLists_{}_{}_{}", static_cast<int>(input), numFeatures, length),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [numFeatures, length, input](vector_size_t rows) {
            return makeIdLists(rows, numFeatures, length, input);
          },
      .bytesPerRow =
          static_cast<int64_t>(numFeatures * length * sizeof(int64_t)),
  };
}

// Dictionary output, deduplicating every feature.
ColumnMetadata dedupConfig(const CaseParams& params, bool weighted) {
  auto values = encoder::DenseFeature().skipNulls();
  if (weighted) {
    values.weighted();
  }
  const auto ids = featureIds(params.numFeatures);
  return encoder::JaggedFeature()
      .valueEncoding(std::move(values))
      .dictOutput()
      .featureIds(ids)
      .deduplicateFeatureIds(ids)
      .build();
}

void addIdListCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs.
  using encoder::FeatureOutputFormat;
  using encoder::NullHandling;
  const auto dict = jaggedMapConfig(params, NullHandling::SKIP);
  const auto list =
      jaggedMapConfig(params, NullHandling::SKIP, FeatureOutputFormat::LIST);
  const auto dedup = dedupConfig(params, /*weighted=*/false);

  // Inputs.
  using enum IdListInput;
  const auto map = idListInput(params, "_ids", kMap);
  const auto someNulls = idListInput(params, "_someNulls", kMapSomeNulls);
  const auto mostlyNulls = idListInput(params, "_mostlyNulls", kMapMostlyNulls);
  const auto dictIds = idListInput(params, "_dictIds", kMapDictIds);
  const auto flaggedClean =
      idListInput(params, "_flaggedClean", kMapFlaggedClean);
  const auto plain = idListInput(params, "", kMap);
  const auto duplicates = idListInput(params, "", kMapDuplicates);
  const auto row = idListInput(params, "", kRow);
  const auto rowFlaggedClean =
      idListInput(params, "_flaggedClean", kRowFlaggedClean);

  // Cases.
  const auto add = caseAdder(cases, "idLists");
  add("jaggedMapSkip", dict, map);
  add("jaggedMapSkip", dict, someNulls);
  add("jaggedMapSkip", dict, mostlyNulls);
  add("jaggedMapSkip", dict, dictIds);
  add("jaggedMapSkip", dict, flaggedClean);
  add("jaggedMapSkipList", list, plain);
  add("jaggedMapSkipDedup", dedup, duplicates);
  add("jaggedRowSkip", dict, row);
  add("jaggedRowSkip", dict, rowFlaggedClean);
}

// ============================================================================
// Weighted id lists: numFeatures weighted id maps per row, MAP<INT, MAP<INT,
// REAL>> or a ROW of them, in every output format. Null ids skipped.
// ============================================================================

enum class WeightedListInput {
  kMap,
  kMapSomeNulls,
  kMapMostlyNulls,
  // Null buffers on ids and weights with no nulls set.
  kMapFlaggedClean,
  kMapDuplicates,
  kRow,
};

VectorPtr makeWeightedLists(
    vector_size_t rows,
    uint32_t numFeatures,
    uint32_t length,
    WeightedListInput input) {
  using enum WeightedListInput;
  const auto batchSize = static_cast<uint32_t>(rows);
  switch (input) {
    case kMap:
      return makeSparseWeightedVector(
          batchSize, numFeatures, length, NullMode::NONE);
    case kMapSomeNulls:
      return makeSparseWeightedVector(
          batchSize, numFeatures, length, NullMode::SOME);
    case kMapMostlyNulls:
      return makeSparseWeightedVector(
          batchSize, numFeatures, length, NullMode::MOST);
    case kMapFlaggedClean:
      return flaggedClean(makeSparseWeightedVector(
          batchSize, numFeatures, length, NullMode::NONE));
    case kMapDuplicates:
      return makeDeduplicatedSparseWeightedVector(
          batchSize, numFeatures, length, NullMode::NONE);
    case kRow:
      return makeSparseWeightedRowVector(
          batchSize, numFeatures, length, NullMode::NONE);
  }
  return makeSparseWeightedVector(
      batchSize, numFeatures, length, NullMode::NONE);
}

Input weightedListInput(
    const CaseParams& params,
    std::string suffix,
    WeightedListInput input) {
  const auto numFeatures = params.numFeatures;
  const auto length = params.rowLength;
  return {
      .suffix = std::move(suffix),
      .key = fmt::format(
          "weightedLists_{}_{}_{}",
          static_cast<int>(input),
          numFeatures,
          length),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [numFeatures, length, input](vector_size_t rows) {
            return makeWeightedLists(rows, numFeatures, length, input);
          },
      .bytesPerRow = static_cast<int64_t>(
          numFeatures * length * (sizeof(int64_t) + sizeof(float))),
  };
}

// Weighted values with null ids skipped, in `outputFormat`. Single output
// takes the first feature.
ColumnMetadata weightedListConfig(
    const CaseParams& params,
    encoder::FeatureOutputFormat outputFormat) {
  const auto ids = outputFormat == encoder::FeatureOutputFormat::SINGLE
      ? std::vector<int64_t>{1}
      : featureIds(params.numFeatures);
  return encoder::JaggedFeature()
      .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
      .outputFormat(outputFormat)
      .featureIds(ids)
      .build();
}

void addWeightedListCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs.
  using encoder::FeatureOutputFormat;
  const auto dict = weightedListConfig(params, FeatureOutputFormat::DICT);
  const auto list = weightedListConfig(params, FeatureOutputFormat::LIST);
  const auto single = weightedListConfig(params, FeatureOutputFormat::SINGLE);
  const auto dedup = dedupConfig(params, /*weighted=*/true);

  // Inputs.
  using enum WeightedListInput;
  const auto map = weightedListInput(params, "", kMap);
  const auto someNulls = weightedListInput(params, "_someNulls", kMapSomeNulls);
  const auto mostlyNulls =
      weightedListInput(params, "_mostlyNulls", kMapMostlyNulls);
  const auto flaggedClean =
      weightedListInput(params, "_flaggedClean", kMapFlaggedClean);
  const auto duplicates = weightedListInput(params, "", kMapDuplicates);
  const auto row = weightedListInput(params, "", kRow);

  // Cases.
  const auto add = caseAdder(cases, "weightedLists");
  add("sparseWeighted", dict, someNulls);
  add("sparseWeighted", dict, mostlyNulls);
  add("sparseWeighted", dict, flaggedClean);
  add("sparseWeightedList", list, map);
  add("sparseWeightedSingle", single, map);
  add("sparseWeightedDedup", dedup, duplicates);
  add("sparseWeightedRow", dict, row);
}

// ============================================================================
// Event lists: per feature, an ARRAY of fixed-length BIGINT event arrays.
// Sequence columns read them from a MAP<INT, ARRAY<ARRAY<BIGINT>>>; top-level
// EVENT columns and combined candidate columns from a ROW of them, or one
// ARRAY for single output.
// ============================================================================

constexpr uint32_t kEventFeatures = 10;
constexpr uint32_t kEventsPerRow = 10;

enum class EventListInput {
  kMap,
  // About 14% and 90% null rows.
  kMapSomeNulls,
  kMapMostlyNulls,
  // About 14% and 90% null event values: the per-element SkipNulls gather
  // production sequence features take.
  kMapInnerSomeNulls,
  kMapInnerMostlyNulls,
  // Null values only in every 10th event, so most runs stay bulk-copyable.
  kMapInnerClumpyNulls,
  // ROW<ARRAY<ARRAY<BIGINT>>...>, and the same with null rows.
  kRow,
  kRowSomeNulls,
  // One ARRAY<ARRAY<BIGINT>> column.
  kArray,
  // ROW<ARRAY<MAP<BIGINT, REAL>>...>.
  kRowWeighted,
};

VectorPtr
makeEventLists(vector_size_t rows, uint32_t length, EventListInput input) {
  using enum EventListInput;
  const auto batchSize = static_cast<uint32_t>(rows);
  const auto mapEvents = [&](NullMode nulls, NullMode innerNulls) {
    return makeSequenceEventVector(
        batchSize, kEventFeatures, kEventsPerRow, length, nulls, innerNulls);
  };
  switch (input) {
    case kMap:
      return mapEvents(NullMode::NONE, NullMode::NONE);
    case kMapSomeNulls:
      return mapEvents(NullMode::SOME, NullMode::NONE);
    case kMapMostlyNulls:
      return mapEvents(NullMode::MOST, NullMode::NONE);
    case kMapInnerSomeNulls:
      return mapEvents(NullMode::NONE, NullMode::SOME);
    case kMapInnerMostlyNulls:
      return mapEvents(NullMode::NONE, NullMode::MOST);
    case kMapInnerClumpyNulls:
      return mapEvents(NullMode::NONE, NullMode::SOME_CLUMPY);
    case kRow:
      return makeJaggedNroSparseVector(
          batchSize, kEventFeatures, kEventsPerRow, length, NullMode::NONE);
    case kRowSomeNulls:
      return makeJaggedNroSparseVector(
          batchSize, kEventFeatures, kEventsPerRow, length, NullMode::SOME);
    case kArray:
      return makeJaggedNroSparseVector(
                 batchSize, 1, kEventsPerRow, length, NullMode::NONE)
          ->as<velox::RowVector>()
          ->childAt(0);
    case kRowWeighted:
      return makeJaggedNroWeightedSparseVector(
          batchSize, kEventFeatures, kEventsPerRow, length, NullMode::NONE);
  }
  return mapEvents(NullMode::NONE, NullMode::NONE);
}

Input eventListInput(
    const CaseParams& params,
    std::string suffix,
    EventListInput input) {
  const auto length = params.rowLength;
  const int64_t valueBytes = input == EventListInput::kRowWeighted
      ? sizeof(int64_t) + sizeof(float)
      : sizeof(int64_t);
  const int64_t numFeatures =
      input == EventListInput::kArray ? 1 : kEventFeatures;
  return {
      .suffix = std::move(suffix),
      .key = fmt::format("eventLists_{}_{}", static_cast<int>(input), length),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [length, input](vector_size_t rows) {
            return makeEventLists(rows, length, input);
          },
      .bytesPerRow = numFeatures * kEventsPerRow * length * valueBytes,
  };
}

// A top-level EVENT column in `outputFormat`, with per-row lengths at both
// levels: over the ROW's features, or the one ARRAY for single output. The
// encoder rejects DICT and LIST output for top-level EVENT columns.
ColumnMetadata eventListConfig(encoder::FeatureOutputFormat outputFormat) {
  encoder::JaggedFeature builder;
  builder
      .valueEncoding(
          encoder::JaggedFeature().valueEncoding(
              encoder::DenseFeature().skipNulls()))
      .outputFormat(outputFormat)
      .lengths();
  if (outputFormat != encoder::FeatureOutputFormat::SINGLE) {
    builder.featureIds(featureIds(kEventFeatures));
  }
  return builder.build();
}

// Every feature combined into one jagged tensor of weighted KJT events.
ColumnMetadata weightedEventCombinedConfig() {
  return encoder::JaggedFeature()
      .combinedOutput()
      .lengths()
      .valueEncoding(
          encoder::JaggedFeature().valueEncoding(
              encoder::DenseFeature().weighted().skipNulls()))
      .build();
}

void addEventListCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs.
  using encoder::FeatureOutputFormat;
  const auto single = eventListConfig(FeatureOutputFormat::SINGLE);
  const auto combined = eventListConfig(FeatureOutputFormat::COMBINED);
  const auto sequence = sequenceEventConfig(1, kEventFeatures);

  // Inputs.
  using enum EventListInput;
  const auto map = eventListInput(params, "", kMap);
  const auto someNulls = eventListInput(params, "_someNulls", kMapSomeNulls);
  const auto mostlyNulls =
      eventListInput(params, "_mostlyNulls", kMapMostlyNulls);
  const auto innerNulls =
      eventListInput(params, "_innerNulls", kMapInnerSomeNulls);
  const auto innerMostlyNulls =
      eventListInput(params, "_innerMostlyNulls", kMapInnerMostlyNulls);
  const auto innerClumpyNulls =
      eventListInput(params, "_innerClumpyNulls", kMapInnerClumpyNulls);
  const auto row = eventListInput(params, "", kRow);
  const auto rowSomeNulls = eventListInput(params, "_someNulls", kRowSomeNulls);
  const auto rowWeighted = eventListInput(params, "", kRowWeighted);
  const auto array = eventListInput(params, "", kArray);

  // Cases.
  const auto add = caseAdder(cases, "eventLists");
  add("sparseEventSingle", single, array);
  add("sparseEventCombinedSkip", combined, row);
  add("sequenceEventMap", sequence, map);
  add("sequenceEventMap", sequence, someNulls);
  add("sequenceEventMap", sequence, mostlyNulls);
  add("sequenceEventMap", sequence, innerNulls);
  add("sequenceEventMap", sequence, innerMostlyNulls);
  add("sequenceEventMap", sequence, innerClumpyNulls);
  add("sparseEventCombined", eventCombinedConfig(), rowSomeNulls);
  add("sparseWeightedEventCombined",
      weightedEventCombinedConfig(),
      rowWeighted);
}

// ============================================================================
// Dense sequences: a feature group column of dense sequence elements,
// one MAP of dense features per event: MAP<INT, ARRAY<MAP<INT, REAL>>>.
// ============================================================================

constexpr uint32_t kDenseElementFeatures = 10;

// kEventFeatures features, each kEventsPerRow events of kDenseElementFeatures
// dense values.
VectorPtr makeDenseSequence(vector_size_t rows) {
  // The events' dense maps.
  auto& maker = getMaker();
  std::mt19937 rng(42);
  const auto ids = featureIds(kDenseElementFeatures);
  const auto numEvents =
      rows * static_cast<vector_size_t>(kEventFeatures * kEventsPerRow);
  auto denseMaps = maker.mapVector<int32_t, float>(
      numEvents,
      [](auto) { return kDenseElementFeatures; },
      [&](auto i) {
        return static_cast<int32_t>(ids[i % kDenseElementFeatures]);
      },
      [&](auto) { return randomValue(rng); });

  // The feature map over arrays of them.
  std::vector<vector_size_t> eventOffsets(
      rows * static_cast<vector_size_t>(kEventFeatures));
  for (size_t i = 0; i < eventOffsets.size(); ++i) {
    eventOffsets[i] = static_cast<vector_size_t>(i * kEventsPerRow);
  }
  return makeOuterFeatureMap<int64_t>(
      static_cast<uint32_t>(rows),
      kEventFeatures,
      NullMode::NONE,
      maker.arrayVector(eventOffsets, denseMaps));
}

Input denseSequenceInput(const CaseParams& params, std::string suffix) {
  return {
      .suffix = std::move(suffix),
      .key = "denseSequence",
      .batchSize = params.jaggedBatchSize,
      .generate = makeDenseSequence,
      .bytesPerRow = static_cast<int64_t>(
          kEventFeatures * kEventsPerRow * kDenseElementFeatures *
          sizeof(float)),
  };
}

// A feature group of kEventFeatures dense elements: one
// combined dense row per event, with offsets.
ColumnMetadata denseSequenceConfig() {
  encoder::FeatureGroup group;
  for (auto id : featureIds(kEventFeatures)) {
    group.addFeature(
        id,
        encoder::JaggedFeature()
            .combinedOutput()
            .featureIds(featureIds(kDenseElementFeatures))
            .offsets()
            .valueEncoding(encoder::DenseFeature())
            .build());
  }
  return group.build();
}

void addDenseSequenceCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Config and input.
  const auto config = denseSequenceConfig();
  const auto events = denseSequenceInput(params, "");

  // Cases.
  const auto add = caseAdder(cases, "denseSequence");
  add("sequenceDenseMap", config, events);
}

// ============================================================================
// Fixed-length float features: numFeatures float arrays of rowLength per row,
// as tensor features (an embedding with a presence mask, in a MAP or a ROW) or
// as a single ARRAY<REAL> column without a mask.
// ============================================================================

enum class FloatArraysInput {
  // MAP<INT, ARRAY<REAL>>.
  kMap,
  kMapSomeNulls,
  // ROW<ARRAY<REAL>...>.
  kRow,
  kRowSomeNulls,
  // One ARRAY<REAL> column.
  kArray,
};

VectorPtr makeFloatArrays(
    vector_size_t rows,
    uint32_t numFeatures,
    uint32_t length,
    FloatArraysInput input) {
  using enum FloatArraysInput;
  const auto batchSize = static_cast<uint32_t>(rows);
  switch (input) {
    case kMap:
      return makeTensorFeatureMapVector(
          batchSize, numFeatures, length, NullMode::NONE);
    case kMapSomeNulls:
      return makeTensorFeatureMapVector(
          batchSize, numFeatures, length, NullMode::SOME);
    case kRow:
      return makeTensorFeatureRowVector(
          batchSize, numFeatures, length, NullMode::NONE);
    case kRowSomeNulls:
      return makeTensorFeatureRowVector(
          batchSize, numFeatures, length, NullMode::SOME);
    case kArray:
      return makeTensorFeatureRowVector(batchSize, 1, length, NullMode::NONE)
          ->as<velox::RowVector>()
          ->childAt(0);
  }
  return makeTensorFeatureMapVector(
      batchSize, numFeatures, length, NullMode::NONE);
}

Input floatArraysInput(
    const CaseParams& params,
    std::string suffix,
    FloatArraysInput input) {
  const auto numFeatures =
      input == FloatArraysInput::kArray ? 1 : params.numFeatures;
  const auto length = params.rowLength;
  return {
      .suffix = std::move(suffix),
      .key = fmt::format(
          "floatArrays_{}_{}_{}", static_cast<int>(input), numFeatures, length),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [numFeatures, length, input](vector_size_t rows) {
            return makeFloatArrays(rows, numFeatures, length, input);
          },
      .bytesPerRow = static_cast<int64_t>(numFeatures * length * sizeof(float)),
  };
}

// An embedding with a presence mask in `outputFormat`, as tensor
// features. Single output takes the first feature.
ColumnMetadata tensorFeatureConfig(
    const CaseParams& params,
    encoder::FeatureOutputFormat outputFormat) {
  const auto ids = outputFormat == encoder::FeatureOutputFormat::SINGLE
      ? std::vector<int64_t>{1}
      : featureIds(params.numFeatures);
  return encoder::DenseFeature()
      .embedding()
      .addMask()
      .outputFormat(outputFormat)
      .featureIds(ids)
      .build();
}

void addFloatArrayCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs.
  using encoder::FeatureOutputFormat;
  const auto dict = tensorFeatureConfig(params, FeatureOutputFormat::DICT);
  const auto list = tensorFeatureConfig(params, FeatureOutputFormat::LIST);
  const auto single = tensorFeatureConfig(params, FeatureOutputFormat::SINGLE);
  const auto arrayNoMask = encoder::DenseFeature().embedding().noMask().build();

  // Inputs.
  using enum FloatArraysInput;
  const auto map = floatArraysInput(params, "", kMap);
  const auto mapSomeNulls =
      floatArraysInput(params, "_someNulls", kMapSomeNulls);
  const auto row = floatArraysInput(params, "", kRow);
  const auto rowSomeNulls =
      floatArraysInput(params, "_someNulls", kRowSomeNulls);
  const auto array = floatArraysInput(params, "", kArray);

  // Cases.
  const auto add = caseAdder(cases, "floatArrays");
  add("embeddingMapDictMask", dict, map);
  add("embeddingMapDictMask", dict, mapSomeNulls);
  add("embeddingRowDictMask", dict, row);
  add("embeddingRowDictMask", dict, rowSomeNulls);
  add("embeddingRowListMask", list, row);
  add("embeddingRowSingleMask", single, row);
  add("embeddingArray", arrayNoMask, array);
}

// ============================================================================
// Variable-length float arrays: a ROW of them (one jagged tensor) or one
// ARRAY<REAL> column, with per-row lengths.
// ============================================================================

enum class JaggedFloatsInput { kRow, kRowSomeNulls, kArray };

// One ARRAY<REAL> of lengths uniform in [1, 2 * length).
VectorPtr makeJaggedFloatArray(vector_size_t rows, uint32_t length) {
  std::mt19937 rng(42);
  return getMaker().arrayVector<float>(
      rows,
      [&](auto) {
        return static_cast<vector_size_t>(
            std::uniform_int_distribution<uint32_t>(1, 2 * length - 1)(rng));
      },
      [&](auto) { return randomValue(rng); });
}

Input jaggedFloatsInput(
    const CaseParams& params,
    std::string suffix,
    JaggedFloatsInput input) {
  using enum JaggedFloatsInput;
  const auto numFeatures = input == kArray ? 1 : params.numFeatures;
  const auto length = params.rowLength;
  return {
      .suffix = std::move(suffix),
      .key = fmt::format(
          "jaggedFloats_{}_{}_{}",
          static_cast<int>(input),
          numFeatures,
          length),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [numFeatures, length, input](vector_size_t rows) {
            const auto batchSize = static_cast<uint32_t>(rows);
            if (input == kArray) {
              return makeJaggedFloatArray(rows, length);
            }
            return makeJaggedNroDenseVector(
                batchSize,
                numFeatures,
                length,
                input == kRowSomeNulls ? NullMode::SOME : NullMode::NONE);
          },
      .bytesPerRow = static_cast<int64_t>(numFeatures * length * sizeof(float)),
  };
}

// One combined jagged tensor without masks, or with value and short
// feature masks.
ColumnMetadata jaggedRowCombinedConfig(bool masks) {
  if (!masks) {
    return encoder::JaggedFeature()
        .combinedOutput()
        .lengths()
        .valueEncoding(encoder::DenseFeature().noMask())
        .build();
  }
  return encoder::JaggedFeature()
      .combinedOutput()
      .lengths()
      .maskShortFeatures()
      .valueEncoding(encoder::DenseFeature().addMask())
      .build();
}

void addJaggedFloatCases(
    std::vector<BenchmarkCase>& cases,
    const CaseParams& params) {
  // Configs.
  const auto combined = jaggedRowCombinedConfig(/*masks=*/false);
  const auto combinedMasks = jaggedRowCombinedConfig(/*masks=*/true);
  const auto arrayNoMask = encoder::JaggedFeature()
                               .lengths()
                               .valueEncoding(encoder::DenseFeature().noMask())
                               .build();

  // Inputs.
  using enum JaggedFloatsInput;
  const auto row = jaggedFloatsInput(params, "", kRow);
  const auto rowSomeNulls =
      jaggedFloatsInput(params, "_someNulls", kRowSomeNulls);
  const auto array = jaggedFloatsInput(params, "", kArray);

  // Cases.
  const auto add = caseAdder(cases, "jaggedFloats");
  add("jaggedRowCombined", combined, row);
  add("jaggedRowCombined", combined, rowSomeNulls);
  add("jaggedRowCombinedMask", combinedMasks, row);
  add("jaggedRowCombinedMask", combinedMasks, rowSomeNulls);
  add("jaggedArray", arrayNoMask, array);
}

// ============================================================================
// Text: VARCHAR features as generic non-tensor values, from a MAP<INT,
// VARCHAR> (single text), a MAP<INT, ARRAY<VARCHAR>> (multi text) or one
// VARCHAR column.
// ============================================================================

enum class TextInput { kMap, kMultiMap, kColumn };

VectorPtr makeText(vector_size_t rows, uint32_t numFeatures, TextInput input) {
  // One VARCHAR column.
  auto& maker = getMaker();
  const auto text = [](auto i) {
    return fmt::format("token_{}", static_cast<int64_t>(i) % 1000);
  };
  if (input == TextInput::kColumn) {
    return maker.flatVector<std::string>(rows, text);
  }

  // A map of numFeatures texts per row, or of numFeatures arrays of 3 texts.
  const auto numEntries = rows * static_cast<vector_size_t>(numFeatures);
  VectorPtr values;
  if (input == TextInput::kMap) {
    values = maker.flatVector<std::string>(numEntries, text);
  } else {
    values = maker.arrayVector<std::string>(
        numEntries, [](auto) { return 3; }, text);
  }
  return makeOuterFeatureMap<int32_t>(
      static_cast<uint32_t>(rows), numFeatures, NullMode::NONE, values);
}

Input textInput(const CaseParams& params, std::string suffix, TextInput input) {
  const auto numFeatures = params.numFeatures;
  const int64_t textsPerRow = input == TextInput::kColumn ? 1
      : input == TextInput::kMap                          ? numFeatures
                                                          : 3 * numFeatures;
  return {
      .suffix = std::move(suffix),
      .key = fmt::format("text_{}_{}", static_cast<int>(input), numFeatures),
      .batchSize = params.jaggedBatchSize,
      .generate =
          [numFeatures, input](vector_size_t rows) {
            return makeText(rows, numFeatures, input);
          },
      .bytesPerRow = textsPerRow * static_cast<int64_t>(sizeof("token_000")),
  };
}

// Generic values in `outputFormat`; single output takes the one column.
ColumnMetadata textConfig(
    const CaseParams& params,
    encoder::FeatureOutputFormat outputFormat) {
  if (outputFormat == encoder::FeatureOutputFormat::SINGLE) {
    return encoder::GenericFeature().build();
  }
  return encoder::GenericFeature()
      .outputFormat(outputFormat)
      .featureIds(featureIds(params.numFeatures))
      .build();
}

void addTextCases(std::vector<BenchmarkCase>& cases, const CaseParams& params) {
  // Configs.
  using encoder::FeatureOutputFormat;
  const auto dict = textConfig(params, FeatureOutputFormat::DICT);
  const auto list = textConfig(params, FeatureOutputFormat::LIST);
  const auto single = textConfig(params, FeatureOutputFormat::SINGLE);

  // Inputs.
  using enum TextInput;
  const auto map = textInput(params, "", kMap);
  const auto multiMap = textInput(params, "_multi", kMultiMap);
  const auto column = textInput(params, "", kColumn);

  // Cases.
  const auto add = caseAdder(cases, "text");
  add("textMap", dict, map);
  add("textMap", dict, multiMap);
  add("textMapList", list, map);
  add("text", single, column);
}

} // namespace

std::vector<BenchmarkCase> catalog(const CaseParams& params) {
  std::vector<BenchmarkCase> cases;
  addDensePrimitiveCases(cases, params);
  addDenseLayoutCases(cases, params);
  addDenseVariantCases(cases, params);
  addEmbeddingCases(cases, params);
  addPassthroughCases(cases, params);
  addJaggedMapCases(cases, params);
  addSparseCases(cases, params);
  addCombinedCases(cases, params);
  addSequenceEventCases(cases, params);
  addEmbeddingFeatureCases(cases, params);
  addIdListCases(cases, params);
  addWeightedListCases(cases, params);
  addEventListCases(cases, params);
  addDenseSequenceCases(cases, params);
  addFloatArrayCases(cases, params);
  addJaggedFloatCases(cases, params);
  addTextCases(cases, params);
  return cases;
}

} // namespace facebook::a11::bench
