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

#include <random>

#include <fmt/format.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/RebatchEncoder.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "a11/encoder/tests/VectorTestUtils.h"
#include "a11/fuzzer/TensorEquals.h"
#include "velox/common/testutil/RandomSeed.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

namespace {

const std::vector<velox::TypePtr> kPrimitiveTypes = {
    velox::BOOLEAN(),
    velox::TINYINT(),
    velox::SMALLINT(),
    velox::INTEGER(),
    velox::BIGINT(),
    velox::REAL(),
    velox::DOUBLE(),
};

constexpr int kIterations = 200;

class RebatchEncoderFuzzerTest : public ::testing::Test,
                                 public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    // Poison fresh CPU allocations so a kernel that fails to write an output
    // position is caught here rather than reading a coincidental zero.
    test::installPoisoningAllocator();
    velox::memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() override {
    seed_ = velox::common::testutil::getRandomSeed(42);
    LOG(INFO) << "RebatchEncoderFuzzer seed: " << seed_;
    rng_.seed(seed_);
  }

  static velox::VectorFuzzer::Options fuzzerOptions() {
    velox::VectorFuzzer::Options opts;
    opts.nullRatio = 0.2;
    opts.containerLength = 8;
    opts.containerVariableLength = true;
    opts.containerHasNulls = true;
    opts.normalizeMapKeys = true;
    opts.allowDictionaryVector = true;
    opts.allowConstantVector = true;
    opts.allowLazyVector = true;
    opts.allowSlice = true;
    return opts;
  }

  velox::VectorFuzzer makeFuzzer() {
    return velox::VectorFuzzer(fuzzerOptions(), pool(), seed_);
  }

  velox::TypePtr randPrimitiveType() {
    return kPrimitiveTypes[randInt(0, kPrimitiveTypes.size() - 1)];
  }

  size_t randInt(size_t lo, size_t hi) {
    return std::uniform_int_distribution<size_t>(lo, hi)(rng_);
  }

  velox::vector_size_t randBatchSize() {
    return static_cast<velox::vector_size_t>(randInt(1, 32));
  }

  bool randBool() {
    return std::uniform_int_distribution<int>(0, 1)(rng_);
  }

  // Generates 1-5 random RowVectors with random sizes (1-32 rows each).
  // Children are individually fuzzed and may use dictionary/constant/lazy
  // encoding.
  std::vector<velox::RowVectorPtr> generateInputs(
      velox::VectorFuzzer& fuzzer,
      const velox::RowTypePtr& rowType) {
    auto numInputs = randInt(1, 5);
    std::vector<velox::RowVectorPtr> inputs;
    inputs.reserve(numInputs);
    for (size_t n = 0; n < numInputs; ++n) {
      auto batchSize = randBatchSize();
      std::vector<velox::VectorPtr> children;
      children.reserve(rowType->size());
      for (size_t c = 0; c < rowType->size(); ++c) {
        children.push_back(fuzzer.fuzz(rowType->childAt(c), batchSize));
      }
      inputs.push_back(
          std::make_shared<velox::RowVector>(
              pool(), rowType, nullptr, batchSize, std::move(children)));
    }
    return inputs;
  }

  velox::vector_size_t totalRowCount(
      const std::vector<velox::RowVectorPtr>& inputs) {
    velox::vector_size_t total = 0;
    for (const auto& input : inputs) {
      total += input->size();
    }
    return total;
  }

  // Concatenates multiple RowVectors into a single RowVector.
  // For each child column, creates a flat copy of each input's child
  // via BaseVector::copy (static), then concatenates using the member
  // copy method.  The static copy preserves nested structure (important
  // for ARRAY<ARRAY<T>> used by feature group encoding).
  velox::RowVectorPtr concatenateRowVectors(
      const std::vector<velox::RowVectorPtr>& inputs) {
    auto totalSize = totalRowCount(inputs);
    auto rowType =
        std::dynamic_pointer_cast<const velox::RowType>(inputs[0]->type());

    auto result = velox::BaseVector::create(rowType, totalSize, pool());
    velox::vector_size_t offset = 0;
    for (const auto& input : inputs) {
      result->copy(input.get(), offset, 0, input->size());
      offset += input->size();
    }

    return std::dynamic_pointer_cast<velox::RowVector>(result);
  }

  // Verifies that encode() on the concatenated vector produces the same
  // tensors as feeding individual vectors through RebatchEncoder.
  // Runs the invariant in both boundary representations.  Lengths is what the
  // fused legacy unwrap asks for (A11Merger passes it when shouldUnwrap): the
  // streamed batch must match encode-once in that representation too, which
  // exercises the sink's lengths path on every case below -- including the
  // feature group EVENT one.
  void verifyRebatchInvariant(
      const std::vector<velox::RowVectorPtr>& inputs,
      const TensorEncodingMetadata& metadata,
      const velox::RowTypePtr& inputType,
      int64_t targetBatchSize) {
    for (auto boundaries :
         {encoder::BoundaryRepr::OFFSETS, encoder::BoundaryRepr::LENGTHS}) {
      verifyRebatchInvariantFor(
          inputs, metadata, inputType, targetBatchSize, boundaries);
      if (::testing::Test::HasFatalFailure()) {
        return;
      }
    }
  }

  // Verifies the invariant for a KeyedJaggedTensor column, which holds
  // lengths only and so declares LENGTHS.
  void verifyKeyedJaggedRebatchInvariant(
      const std::vector<velox::RowVectorPtr>& inputs,
      const TensorEncodingMetadata& metadata,
      const velox::RowTypePtr& inputType,
      int64_t targetBatchSize) {
    verifyRebatchInvariantFor(
        inputs,
        metadata,
        inputType,
        targetBatchSize,
        encoder::BoundaryRepr::LENGTHS);
  }

  void verifyRebatchInvariantFor(
      const std::vector<velox::RowVectorPtr>& inputs,
      TensorEncodingMetadata metadata,
      const velox::RowTypePtr& inputType,
      int64_t targetBatchSize,
      encoder::BoundaryRepr boundaries) {
    // The representation travels on the jagged encoding, so stamp it here --
    // before `cols` copies each column below, so the encoder and the reference
    // encode() are driven from the same declaration.  Only a jagged column has
    // boundaries to describe.
    for (auto& [columnName, column] : *metadata.columns()) {
      if (column.encoding()->getType() ==
          encoder::FeatureValueEncoding::Type::jagged) {
        column.encoding()->jagged_ref()->boundaryRepr() = boundaries;
      }
    }
    auto concatenated = concatenateRowVectors(inputs);
    auto totalRows = concatenated->size();

    struct ColInfo {
      std::string name;
      uint32_t childIdx;
      ColumnMetadata meta;
    };
    // Build the reference columns in INPUT SCHEMA order (filtered to columns
    // present in the metadata), mirroring RebatchEncoder's emit contract.
    std::vector<ColInfo> cols;
    const auto& columns = *metadata.columns();
    for (uint32_t childIdx = 0; childIdx < inputType->size(); ++childIdx) {
      const auto& name = inputType->nameOf(childIdx);
      auto it = columns.find(name);
      if (it == columns.end()) {
        continue;
      }
      cols.push_back({name, childIdx, it->second});
    }

    // Actual: feed inputs to RebatchEncoder.  Pass a copy so the
    // original metadata remains valid for expected encoding.
    auto metadataCopy = metadata;
    RebatchEncoder encoder(
        targetBatchSize,
        std::move(metadataCopy),
        inputType,
        /*arenaPool=*/nullptr);
    for (const auto& input : inputs) {
      encoder.add(input);
    }

    std::vector<EncodedBatch> batches;
    while (auto batch = encoder.takeNext()) {
      batches.push_back(std::move(*batch));
    }
    if (auto partial = encoder.flush()) {
      batches.push_back(std::move(*partial));
    }

    // Expected: encode() each column's child for the corresponding
    // row range.
    velox::vector_size_t offset = 0;
    for (const auto& batch : batches) {
      ASSERT_EQ(batch.tensors.size(), cols.size());
      auto batchRows =
          static_cast<velox::vector_size_t>(batch.tensors[0]->batchSize());

      for (size_t i = 0; i < cols.size(); ++i) {
        auto expected = encode(
            concatenated->childAt(cols[i].childIdx),
            &cols[i].meta,
            offset,
            batchRows);
        ASSERT_TRUE(tensorEquals(expected, batch.tensors[i]))
            << "Column '" << cols[i].name << "' at offset " << offset
            << " (boundaries="
            << (boundaries == encoder::BoundaryRepr::LENGTHS ? "lengths"
                                                             : "offsets")
            << "): " << tensorDiff(expected, batch.tensors[i]);

        // The column's declared schema is what it emits.
        auto schema = detail::resolveTensorSchema(
            cols[i].meta, inputType->childAt(cols[i].childIdx));
        ASSERT_TRUE(schema->matches(*expected))
            << "Column '" << cols[i].name << "': schema " << schema->toString()
            << " vs " << expected->toString();
      }
      offset += batchRows;
    }
    ASSERT_EQ(offset, totalRows);

    // Batch mode encodes each input as one batch, so each must match encode()
    // of that input.
    TensorEncoder batchEncoder(
        std::make_shared<const TensorEncodingMetadata>(metadata), inputType);
    for (size_t inputIdx = 0; inputIdx < inputs.size(); ++inputIdx) {
      const auto& input = inputs[inputIdx];
      ASSERT_EQ(batchEncoder.add(input), 1);
      auto batch = batchEncoder.next();
      ASSERT_TRUE(batch.has_value());
      ASSERT_EQ(batch->tensors.size(), cols.size());
      for (size_t i = 0; i < cols.size(); ++i) {
        auto expected = encode(input->childAt(cols[i].childIdx), &cols[i].meta);
        ASSERT_TRUE(tensorEquals(expected, batch->tensors[i]))
            << "Batch mode, column '" << cols[i].name << "' of input "
            << inputIdx << ": " << tensorDiff(expected, batch->tensors[i]);
      }
    }
  }

  // `widened` is `plain`, a LIST of NRO embedding features, with each
  // feature's embeddings converted to float64.
  static void expectWidenedEmbeddings(
      const TensorPtr& plain,
      const TensorPtr& widened) {
    const auto* plainList = as<const ListTensor>(plain.get());
    const auto* widenedList = as<const ListTensor>(widened.get());
    ASSERT_EQ(plainList->size(), widenedList->size());
    for (uint32_t f = 0; f < plainList->size(); ++f) {
      const auto* plainFeature = as<const JaggedTensor>(plainList->at(f).get());
      const auto* widenedFeature =
          as<const JaggedTensor>(widenedList->at(f).get());
      EXPECT_TRUE(
          plainFeature->boundaries().equal(widenedFeature->boundaries()));
      if (const auto* plainMasked =
              try_as<const DenseMaskedTensor>(plainFeature->values().get())) {
        const auto* widenedMasked =
            as<const DenseMaskedTensor>(widenedFeature->values().get());
        EXPECT_EQ(widenedMasked->tensor().scalar_type(), at::kDouble);
        EXPECT_TRUE(widenedMasked->tensor().equal(
            plainMasked->tensor().to(at::kDouble)))
            << "feature " << f;
        EXPECT_TRUE(widenedMasked->mask().equal(plainMasked->mask()))
            << "feature " << f;
      } else {
        const auto& plainValues =
            as<const DenseTensor>(plainFeature->values().get())->tensor();
        const auto& widenedValues =
            as<const DenseTensor>(widenedFeature->values().get())->tensor();
        EXPECT_EQ(widenedValues.scalar_type(), at::kDouble);
        EXPECT_TRUE(widenedValues.equal(plainValues.to(at::kDouble)))
            << "feature " << f;
      }
    }
  }

  unsigned int seed_{};
  std::mt19937 rng_;
};

// ---------------------------------------------------------------------------
// Dense primitive: FlatVector<T> -> DenseMaskedTensor [N]
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, densePrimitive) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto type = randPrimitiveType();
    bool useAddMask = randBool();
    auto inputType = velox::ROW({"col0"}, {type});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} type={} useAddMask={} inputs={} totalRows={} "
            "targetBatchSize={} seed={}",
            i,
            type->toString(),
            useAddMask,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "col0",
                            DenseFeature()
                                .combinedOutput()
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Dense ROW: RowVector -> DenseMaskedTensor [N, C] or [C, N]
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, denseRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));
    bool isColumnMajor = randBool();
    bool useAddMask = randBool();

    std::vector<velox::TypePtr> childTypes(numChildren, elemType);
    std::vector<std::string> names;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
    }
    auto rowChildType = velox::ROW(std::move(names), std::move(childTypes));
    auto inputType = velox::ROW({"col0"}, {rowChildType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} colMajor={} useAddMask={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            isColumnMajor,
            useAddMask,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "col0",
                            DenseFeature()
                                .combinedOutput()
                                .columnMajor(isColumnMajor)
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Dense MAP: MapVector<BIGINT, T> -> DenseMaskedTensor [N, F]
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, denseMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto valueType = randPrimitiveType();
    bool isColumnMajor = randBool();
    bool useAddMask = randBool();

    auto mapType = velox::MAP(velox::BIGINT(), valueType);
    auto inputType = velox::ROW({"col0"}, {mapType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto concatenated = concatenateRowVectors(inputs);
    auto featureIds = extractRandomFeatureIds(concatenated->childAt(0), rng_);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} valueType={} features={} colMajor={} useAddMask={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            valueType->toString(),
            featureIds.size(),
            isColumnMajor,
            useAddMask,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "col0",
                            DenseFeature()
                                .combinedOutput()
                                .columnMajor(isColumnMajor)
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .featureIds(featureIds)
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Jagged ARRAY: ArrayVector<T> -> JaggedTensor
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, jaggedArray) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto nullHandling = static_cast<NullHandling>(randInt(0, 2));

    auto arrayType = velox::ARRAY(elemType);
    auto inputType = velox::ROW({"col0"}, {arrayType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} nullHandling={} inputs={} totalRows={} "
            "targetBatchSize={} seed={}",
            i,
            elemType->toString(),
            static_cast<int>(nullHandling),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata =
        EncodingMetadata()
            .addColumn(
                "col0",
                JaggedFeature()
                    .dictOutput()
                    .valueEncoding(DenseFeature().nullHandling(nullHandling))
                    .build())
            .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Mixed dense + jagged columns
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, mixedDenseAndJagged) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto denseType = randPrimitiveType();
    auto jaggedElemType = randPrimitiveType();
    bool useAddMask = randBool();

    auto inputType = velox::ROW(
        {"dense_col", "jagged_col"}, {denseType, velox::ARRAY(jaggedElemType)});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} denseType={} jaggedElemType={} useAddMask={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            denseType->toString(),
            jaggedElemType->toString(),
            useAddMask,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "dense_col",
                            DenseFeature()
                                .combinedOutput()
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .build())
                        .addColumn(
                            "jagged_col",
                            JaggedFeature()
                                .dictOutput()
                                .valueEncoding(DenseFeature().skipNulls())
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Jagged FLAT MAP: MapVector<int, ARRAY<T>> -> DictTensor of JaggedTensors.
// Locks the streaming encodeJaggedFlatMapIntoImpl core against encode() (both
// go through emitJaggedArrayInto).  Randomizes int32/int64 keys to cover the
// key-dtype-preserving path.
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, jaggedFlatMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto keyType = randBool() ? velox::TypePtr(velox::INTEGER())
                              : velox::TypePtr(velox::BIGINT());
    auto nullHandling = static_cast<NullHandling>(randInt(0, 2));

    auto mapType = velox::MAP(keyType, velox::ARRAY(elemType));
    auto inputType = velox::ROW({"col0"}, {mapType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto concatenated = concatenateRowVectors(inputs);
    auto featureIds = extractRandomFeatureIds(concatenated->childAt(0), rng_);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} keyType={} elemType={} features={} nullHandling={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            keyType->toString(),
            elemType->toString(),
            featureIds.size(),
            static_cast<int>(nullHandling),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata =
        EncodingMetadata()
            .addColumn(
                "col0",
                JaggedFeature()
                    .dictOutput()
                    .featureIds(featureIds)
                    .valueEncoding(DenseFeature().nullHandling(nullHandling))
                    .build())
            .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Jagged FLAT_WEIGHTED MAP: MapVector<int, MAP<K, V>> -> DictTensor of
// JaggedTensor(DenseWeightedTensor).  Locks the streaming emitWeightedInto core
// (multi-feature path) against encode().  Randomizes outer/inner int32/int64
// keys.
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, jaggedWeightedMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto keyType = randBool() ? velox::TypePtr(velox::INTEGER())
                              : velox::TypePtr(velox::BIGINT());
    auto innerKeyType = randBool() ? velox::TypePtr(velox::INTEGER())
                                   : velox::TypePtr(velox::BIGINT());
    auto valueType = randPrimitiveType();

    auto mapType = velox::MAP(keyType, velox::MAP(innerKeyType, valueType));
    auto inputType = velox::ROW({"col0"}, {mapType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto concatenated = concatenateRowVectors(inputs);
    auto featureIds = extractRandomFeatureIds(concatenated->childAt(0), rng_);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} keyType={} innerKeyType={} valueType={} features={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            keyType->toString(),
            innerKeyType->toString(),
            valueType->toString(),
            featureIds.size(),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata =
        EncodingMetadata()
            .addColumn(
                "col0",
                JaggedFeature()
                    .dictOutput()
                    .featureIds(featureIds)
                    .valueEncoding(DenseFeature().weighted().skipNulls())
                    .build())
            .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Jagged FLAT_WEIGHTED SINGLE: MapVector<K, V> -> JaggedTensor(DenseWeighted).
// Locks the streaming weighted-SINGLE branch (encodeJaggedInto -> direct
// emitWeightedInto) against encode().
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, jaggedWeightedSingle) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto keyType = randBool() ? velox::TypePtr(velox::INTEGER())
                              : velox::TypePtr(velox::BIGINT());
    auto valueType = randPrimitiveType();

    auto mapType = velox::MAP(keyType, valueType);
    auto inputType = velox::ROW({"col0"}, {mapType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} keyType={} valueType={} inputs={} totalRows={} "
            "targetBatchSize={} seed={}",
            i,
            keyType->toString(),
            valueType->toString(),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata =
        EncodingMetadata()
            .addColumn(
                "col0",
                JaggedFeature()
                    .singleOutput()
                    .valueEncoding(DenseFeature().weighted().skipNulls())
                    .build())
            .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Jagged FLAT DICT ROW: ROW<ARRAY<T>...> -> DictTensor of
// JaggedTensor(Dense*).  Locks the streaming ROW path (encodeJaggedFlatInto)
// against encode().  Includes a guaranteed-missing feature id to exercise a
// missing feature's empty rows.
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, jaggedFlatDictRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto nullHandling = static_cast<NullHandling>(randInt(0, 2));
    auto numChildren = static_cast<int>(randInt(1, 5));

    std::vector<velox::TypePtr> childTypes(numChildren, velox::ARRAY(elemType));
    std::vector<std::string> names;
    std::vector<int64_t> featureIds;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
      featureIds.push_back(j);
    }
    // Request one id absent from the ROW to cover the empty-feature path.
    if (randBool()) {
      featureIds.push_back(numChildren);
    }
    auto rowChildType = velox::ROW(std::move(names), std::move(childTypes));
    auto inputType = velox::ROW({"col0"}, {rowChildType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} features={} nullHandling={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            featureIds.size(),
            static_cast<int>(nullHandling),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata =
        EncodingMetadata()
            .addColumn(
                "col0",
                JaggedFeature()
                    .dictOutput()
                    .featureIds(featureIds)
                    .valueEncoding(DenseFeature().nullHandling(nullHandling))
                    .build())
            .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Jagged FLAT_WEIGHTED DICT ROW: ROW<MAP<K, V>...> -> DictTensor of
// JaggedTensor(DenseWeightedTensor).  Locks the streaming weighted ROW path
// (encodeJaggedFlatInto) against encode().
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, jaggedWeightedDictRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto innerKeyType = randBool() ? velox::TypePtr(velox::INTEGER())
                                   : velox::TypePtr(velox::BIGINT());
    auto valueType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));

    std::vector<velox::TypePtr> childTypes(
        numChildren, velox::MAP(innerKeyType, valueType));
    std::vector<std::string> names;
    std::vector<int64_t> featureIds;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
      featureIds.push_back(j);
    }
    if (randBool()) {
      featureIds.push_back(numChildren);
    }
    auto rowChildType = velox::ROW(std::move(names), std::move(childTypes));
    auto inputType = velox::ROW({"col0"}, {rowChildType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} innerKeyType={} valueType={} children={} features={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            innerKeyType->toString(),
            valueType->toString(),
            numChildren,
            featureIds.size(),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata =
        EncodingMetadata()
            .addColumn(
                "col0",
                JaggedFeature()
                    .dictOutput()
                    .featureIds(featureIds)
                    .valueEncoding(DenseFeature().weighted().skipNulls())
                    .build())
            .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Dense DICT: ROW -> DictTensor of per-feature [N] tensors
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, denseDictRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));
    bool useAddMask = randBool();

    std::vector<velox::TypePtr> childTypes(numChildren, elemType);
    std::vector<std::string> names;
    std::vector<int64_t> featureIds;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
      featureIds.push_back(j);
    }
    auto rowChildType = velox::ROW(std::move(names), std::move(childTypes));
    auto inputType = velox::ROW({"col0"}, {rowChildType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} useAddMask={} inputs={} "
            "totalRows={} targetBatchSize={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            useAddMask,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "col0",
                            DenseFeature()
                                .dictOutput()
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .featureIds(featureIds)
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Dense DICT: MapVector<BIGINT, T> -> DictTensor of per-feature [N] tensors
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, denseDictMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto valueType = randPrimitiveType();
    bool useAddMask = randBool();

    auto mapType = velox::MAP(velox::BIGINT(), valueType);
    auto inputType = velox::ROW({"col0"}, {mapType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto concatenated = concatenateRowVectors(inputs);
    auto featureIds = extractRandomFeatureIds(concatenated->childAt(0), rng_);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} valueType={} features={} useAddMask={} inputs={} "
            "totalRows={} targetBatchSize={} seed={}",
            i,
            valueType->toString(),
            featureIds.size(),
            useAddMask,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "col0",
                            DenseFeature()
                                .dictOutput()
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .featureIds(featureIds)
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// SINGLE output on a one-feature ROW: the one-feature case of DICT.
TEST_F(RebatchEncoderFuzzerTest, denseSingleRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    bool useAddMask = randBool();
    bool columnMajor = randBool();
    bool withFeatureIds = randBool();

    auto inputType = velox::ROW({"col0"}, {velox::ROW({"7"}, {elemType})});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} useAddMask={} columnMajor={} "
            "withFeatureIds={} inputs={} totalRows={} targetBatchSize={} "
            "seed={}",
            i,
            elemType->toString(),
            useAddMask,
            columnMajor,
            withFeatureIds,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto feature =
        DenseFeature()
            .singleOutput()
            .columnMajor(columnMajor)
            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK);
    if (withFeatureIds) {
      feature.featureIds({7});
    }
    auto metadata =
        EncodingMetadata().addColumn("col0", feature.build()).build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// SINGLE output on a MAP with one requested feature id.
TEST_F(RebatchEncoderFuzzerTest, denseSingleMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto valueType = randPrimitiveType();
    bool useAddMask = randBool();
    bool columnMajor = randBool();

    auto inputType =
        velox::ROW({"col0"}, {velox::MAP(velox::BIGINT(), valueType)});
    auto inputs = generateInputs(fuzzer, inputType);
    auto concatenated = concatenateRowVectors(inputs);
    auto featureIds = extractRandomFeatureIds(concatenated->childAt(0), rng_);
    const int64_t featureId = featureIds.empty() ? 0 : featureIds.front();
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} valueType={} featureId={} useAddMask={} "
            "columnMajor={} inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            valueType->toString(),
            featureId,
            useAddMask,
            columnMajor,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "col0",
                            DenseFeature()
                                .singleOutput()
                                .columnMajor(columnMajor)
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .featureIds({featureId})
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Dense EMBEDDING: ROW<ARRAY<T>> -> DictTensor of [N, D] tensors
// ---------------------------------------------------------------------------

// Picks a per-feature output format an EMBEDDING column with `numFeatures`
// features accepts: LIST or DICT, or SINGLE when there is exactly one.
FeatureOutputFormat randEmbeddingOutputFormat(
    std::mt19937& rng,
    size_t numFeatures) {
  std::vector<FeatureOutputFormat> formats = {
      FeatureOutputFormat::LIST, FeatureOutputFormat::DICT};
  if (numFeatures == 1) {
    formats.push_back(FeatureOutputFormat::SINGLE);
  }
  return formats[std::uniform_int_distribution<size_t>(
      0, formats.size() - 1)(rng)];
}

TEST_F(RebatchEncoderFuzzerTest, denseEmbedding) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto numChildren = static_cast<int>(randInt(1, 5));
    bool useAddMask = randBool();

    // Half the time, request one id absent from the ROW to cover the
    // empty-feature path. A missing feature takes the other features' element
    // type, so they then share one; otherwise each child has its own.
    const bool requestAbsentId = randBool();
    const auto sharedElemType = randPrimitiveType();
    std::vector<velox::TypePtr> childTypes;
    std::vector<std::string> names;
    std::vector<int64_t> featureIds;
    for (int j = 0; j < numChildren; ++j) {
      childTypes.push_back(
          velox::ARRAY(requestAbsentId ? sharedElemType : randPrimitiveType()));
      names.push_back(std::to_string(j));
      featureIds.push_back(j);
    }
    if (requestAbsentId) {
      featureIds.push_back(numChildren);
    }
    auto outputFormat = randEmbeddingOutputFormat(rng_, featureIds.size());
    auto rowChildType = velox::ROW(std::move(names), std::move(childTypes));
    auto inputType = velox::ROW({"col0"}, {rowChildType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} rowType={} features={} useAddMask={} "
            "outputFormat={} inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            rowChildType->toString(),
            featureIds.size(),
            useAddMask,
            static_cast<int>(outputFormat),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "col0",
                            DenseFeature()
                                .embedding()
                                .outputFormat(outputFormat)
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .featureIds(featureIds)
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

TEST_F(RebatchEncoderFuzzerTest, denseEmbeddingMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    bool useAddMask = randBool();
    const velox::TypePtr keyType =
        randBool() ? velox::TypePtr{velox::INTEGER()} : velox::BIGINT();

    auto inputType =
        velox::ROW({"col0"}, {velox::MAP(keyType, velox::ARRAY(elemType))});
    auto inputs = generateInputs(fuzzer, inputType);
    auto concatenated = concatenateRowVectors(inputs);
    auto featureIds = extractRandomFeatureIds(concatenated->childAt(0), rng_);
    if (featureIds.empty()) {
      featureIds.push_back(0);
    }
    auto outputFormat = randEmbeddingOutputFormat(rng_, featureIds.size());
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} keyType={} elemType={} features={} useAddMask={} "
            "outputFormat={} inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            keyType->toString(),
            elemType->toString(),
            featureIds.size(),
            useAddMask,
            static_cast<int>(outputFormat),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata()
                        .addColumn(
                            "col0",
                            DenseFeature()
                                .embedding()
                                .outputFormat(outputFormat)
                                .nullHandling(
                                    useAddMask ? NullHandling::ADD_MASK
                                               : NullHandling::NO_MASK)
                                .featureIds(featureIds)
                                .build())
                        .build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// ---------------------------------------------------------------------------
// Feature group EVENT: ROW<ARRAY<ARRAY<T>>> -> DictTensor
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, featureGroupEvent) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numFeatures = static_cast<int>(randInt(1, 3));
    auto nullHandling = static_cast<NullHandling>(randInt(0, 2));

    auto childType = velox::ARRAY(velox::ARRAY(elemType));
    std::vector<std::string> childNames;
    std::vector<velox::TypePtr> childTypes;
    std::vector<int64_t> featureIds;
    for (int f = 0; f < numFeatures; ++f) {
      auto featureId = static_cast<int64_t>((f + 1) * 10);
      childNames.push_back(std::to_string(featureId));
      childTypes.push_back(childType);
      featureIds.push_back(featureId);
    }
    auto rowChildType =
        velox::ROW(std::move(childNames), std::move(childTypes));
    auto inputType = velox::ROW({"col0"}, {rowChildType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} numFeatures={} nullHandling={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            elemType->toString(),
            numFeatures,
            static_cast<int>(nullHandling),
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto featureGroup = FeatureGroup();
    for (auto id : featureIds) {
      featureGroup.addFeature(
          id,
          JaggedFeature()
              .valueEncoding(
                  JaggedFeature().valueEncoding(
                      DenseFeature().nullHandling(nullHandling)))
              .build());
    }
    auto metadata =
        EncodingMetadata().addColumn("col0", featureGroup.build()).build();

    verifyRebatchInvariant(
        inputs, std::move(metadata), inputType, targetBatchSize);
  }
}

// EVENT COMBINED: ROW<ARRAY<ARRAY<T>>...> ->
// JaggedTensor(KeyedJaggedTensor) over each row's candidate slots, the most
// events any feature has, under offsets or lengths, whatever null handling the
// leaf declares.
TEST_F(RebatchEncoderFuzzerTest, eventCombined) {
  auto fuzzer = makeFuzzer();
  const std::vector<velox::TypePtr> itemTypes{
      velox::INTEGER(), velox::BIGINT(), velox::REAL(), velox::DOUBLE()};
  for (int i = 0; i < kIterations; ++i) {
    const auto& itemType = itemTypes[randInt(0, itemTypes.size() - 1)];
    const auto numFeatures = static_cast<int>(randInt(1, 3));
    const auto nullHandling = static_cast<NullHandling>(randInt(0, 2));
    const bool lengths = randBool();

    std::vector<std::string> names;
    std::vector<velox::TypePtr> featureTypes;
    for (int f = 0; f < numFeatures; ++f) {
      names.push_back(std::to_string(f));
      featureTypes.push_back(velox::ARRAY(velox::ARRAY(itemType)));
    }
    auto inputType = velox::ROW(
        {"col0"}, {velox::ROW(std::move(names), std::move(featureTypes))});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} itemType={} numFeatures={} nullHandling={} "
            "lengths={} inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            itemType->toString(),
            numFeatures,
            static_cast<int>(nullHandling),
            lengths,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto events = JaggedFeature();
    if (lengths) {
      events.lengths();
    }
    auto column = events.combinedOutput()
                      .valueEncoding(
                          JaggedFeature().valueEncoding(
                              DenseFeature().nullHandling(nullHandling)))
                      .build();
    auto metadata =
        EncodingMetadata().addColumn("col0", std::move(column)).build();

    verifyRebatchInvariant(inputs, metadata, inputType, targetBatchSize);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

// Bitmask COMBINED (the JAGGED_SPARSE_BITMASK shape): a flat ROW<ARRAY<T>> or
// a grouped ROW<ROW<ARRAY<T>>...> -> KeyedJaggedTensor of presence bitmasks, a
// key per group. One feature per group: a group's features must share their
// array sizes, which random inputs do not, and the deterministic tests cover.
TEST_F(RebatchEncoderFuzzerTest, bitmask) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    const velox::TypePtr idType =
        randBool() ? velox::TypePtr{velox::INTEGER()} : velox::BIGINT();
    const bool grouped = randBool();
    const auto numGroups = grouped ? static_cast<int>(randInt(1, 3)) : 1;

    velox::TypePtr columnType = velox::ROW({"0"}, {velox::ARRAY(idType)});
    if (grouped) {
      std::vector<std::string> names;
      std::vector<velox::TypePtr> groupTypes;
      for (int g = 0; g < numGroups; ++g) {
        names.push_back(fmt::format("group{}", g));
        groupTypes.push_back(velox::ROW({"0"}, {velox::ARRAY(idType)}));
      }
      columnType = velox::ROW(std::move(names), std::move(groupTypes));
    }
    auto inputType = velox::ROW({"col0"}, {columnType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} idType={} grouped={} numGroups={} inputs={} "
            "totalRows={} targetBatchSize={} seed={}",
            i,
            idType->toString(),
            grouped,
            numGroups,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto column = JaggedFeature()
                      .combinedOutput()
                      .lengths()
                      .valueEncoding(BitmaskFeature())
                      .build();
    auto metadata =
        EncodingMetadata().addColumn("col0", std::move(column)).build();

    verifyKeyedJaggedRebatchInvariant(
        inputs, metadata, inputType, targetBatchSize);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

// A feature group over a ROW of mixed elements: EVENT over ARRAY<ARRAY<T>>,
// dense scalars, flat jagged over ARRAY<T>, and sometimes one the ROW lacks,
// each with its own null handling.
TEST_F(RebatchEncoderFuzzerTest, featureGroupMixed) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    const auto numElements = static_cast<int>(randInt(1, 4));
    const bool missing = randBool();

    // Each element's kind, child and encoding.
    std::vector<std::string> childNames;
    std::vector<velox::TypePtr> childTypes;
    auto group = FeatureGroup();
    std::string kinds;
    for (int f = 0; f < numElements; ++f) {
      const auto featureId = static_cast<int64_t>((f + 1) * 10);
      const auto nullHandling = static_cast<NullHandling>(randInt(0, 2));
      switch (randInt(0, 2)) {
        case 0:
          kinds += "E";
          childTypes.push_back(velox::ARRAY(velox::ARRAY(elemType)));
          group.addFeature(
              featureId,
              JaggedFeature()
                  .valueEncoding(
                      JaggedFeature().valueEncoding(
                          DenseFeature().nullHandling(nullHandling)))
                  .build());
          break;
        case 1:
          kinds += "D";
          childTypes.push_back(elemType);
          group.addFeature(
              featureId,
              DenseFeature()
                  .nullHandling(
                      nullHandling == NullHandling::SKIP ? NullHandling::NO_MASK
                                                         : nullHandling)
                  .build());
          break;
        default:
          kinds += "J";
          childTypes.push_back(velox::ARRAY(elemType));
          group.addFeature(
              featureId,
              JaggedFeature()
                  .valueEncoding(DenseFeature().nullHandling(nullHandling))
                  .build());
          break;
      }
      childNames.push_back(std::to_string(featureId));
    }
    if (missing) {
      kinds += "M";
      group.addFeature(
          999,
          JaggedFeature().valueEncoding(DenseFeature().skipNulls()).build());
    }
    auto inputType = velox::ROW(
        {"col0"}, {velox::ROW(std::move(childNames), std::move(childTypes))});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} kinds={} inputs={} totalRows={} "
            "targetBatchSize={} seed={}",
            i,
            elemType->toString(),
            kinds,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto metadata = EncodingMetadata().addColumn("col0", group.build()).build();
    verifyRebatchInvariant(inputs, metadata, inputType, targetBatchSize);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// EVENT with EMBEDDING leaf:
// ROW<ARRAY<ARRAY<REAL>>...> -> ListTensor / DictTensor of
// JaggedTensor(Dense[C, D]) over shared per-row candidate counts.  Each
// feature's D is the widest embedding among the batch's candidates, so a later
// slice can widen the batch's earlier ones, and C is known only once the batch
// is complete.  Features disagree on candidate counts, and rows, lists and
// embeddings can be null, so a slot past a feature's list or in a null list is
// padding.
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, eventEmbedding) {
  velox::VectorFuzzer::Options opts;
  opts.nullRatio = 0.1;
  opts.containerLength = 8;
  opts.containerVariableLength = true;
  velox::VectorFuzzer fuzzer(opts, pool(), seed_);

  for (int i = 0; i < kIterations; ++i) {
    // 1 to 3 features.
    const auto numFeatures = randInt(1, 3);
    std::vector<std::string> names;
    std::vector<int64_t> ids;
    for (size_t f = 0; f < numFeatures; ++f) {
      ids.push_back(10 + static_cast<int64_t>(f));
      names.push_back(std::to_string(ids.back()));
    }
    auto rowChildType = velox::ROW(
        names,
        std::vector<velox::TypePtr>(
            numFeatures, velox::ARRAY(velox::ARRAY(velox::REAL()))));
    auto inputType = velox::ROW({"col0"}, {rowChildType});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    const auto concatenated = concatenateRowVectors(inputs);
    for (const bool addMask : {false, true}) {
      auto leaf = [&](std::optional<TensorDtype> valueType = std::nullopt) {
        auto embedding =
            DenseFeature().featureType(DenseFeatureType::EMBEDDING);
        if (valueType.has_value()) {
          embedding.valueType(*valueType);
        }
        if (addMask) {
          embedding.addMask();
        } else {
          embedding.noMask();
        }
        return JaggedFeature().valueEncoding(embedding);
      };
      std::vector<TensorEncodingMetadata> metadatas;
      for (const auto valueType :
           {std::optional<TensorDtype>{},
            std::optional{TensorDtype::FLOAT64}}) {
        metadatas.push_back(
            EncodingMetadata()
                .addColumn(
                    "col0",
                    JaggedFeature()
                        .listOutput()
                        .valueEncoding(leaf(valueType))
                        .build())
                .build());
        metadatas.push_back(
            EncodingMetadata()
                .addColumn(
                    "col0",
                    JaggedFeature()
                        .dictOutput()
                        .featureIds(ids)
                        .valueEncoding(leaf(valueType))
                        .build())
                .build());
      }

      for (size_t m = 0; m < metadatas.size(); ++m) {
        SCOPED_TRACE(
            fmt::format(
                "iteration={} output={} addMask={} valueType={} features={} "
                "inputs={} totalRows={} targetBatchSize={} seed={}",
                i,
                m % 2 == 0 ? "list" : "dict",
                addMask,
                m < 2 ? "unset" : "FLOAT64",
                numFeatures,
                inputs.size(),
                totalRows,
                targetBatchSize,
                seed_));
        verifyRebatchInvariant(
            inputs, metadatas[m], inputType, targetBatchSize);
        if (::testing::Test::HasFatalFailure()) {
          return;
        }
      }

      // The declared type changes the values' dtype and nothing else: each
      // feature's embeddings are the undeclared column's, widened.
      expectWidenedEmbeddings(
          encode(concatenated->childAt(0), &metadatas[0].columns()->at("col0")),
          encode(
              concatenated->childAt(0), &metadatas[2].columns()->at("col0")));
      if (::testing::Test::HasFatalFailure()) {
        return;
      }
    }
  }
}

// A bare ARRAY<ARRAY<REAL>> with an EMBEDDING leaf, one feature: SINGLE under
// the leaf's candidates (EVENT), or flat, under offsets or lengths, masked or
// not.
TEST_F(RebatchEncoderFuzzerTest, bareArrayEmbedding) {
  velox::VectorFuzzer::Options opts;
  opts.nullRatio = 0.1;
  opts.containerLength = 8;
  opts.containerVariableLength = true;
  velox::VectorFuzzer fuzzer(opts, pool(), seed_);

  for (int i = 0; i < kIterations; ++i) {
    const auto inputType =
        velox::ROW({"col0"}, {velox::ARRAY(velox::ARRAY(velox::REAL()))});
    auto inputs = generateInputs(fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));
    const bool event = randBool();
    const bool addMask = randBool();
    const bool lengths = randBool();

    SCOPED_TRACE(
        fmt::format(
            "iteration={} event={} addMask={} lengths={} inputs={} "
            "totalRows={} targetBatchSize={} seed={}",
            i,
            event,
            addMask,
            lengths,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto embedding = DenseFeature().featureType(DenseFeatureType::EMBEDDING);
    if (addMask) {
      embedding.addMask();
    } else {
      embedding.noMask();
    }
    auto column = JaggedFeature();
    if (lengths) {
      column.lengths();
    }
    if (event) {
      column.valueEncoding(JaggedFeature().valueEncoding(embedding));
    } else {
      column.valueEncoding(embedding);
    }
    auto metadata =
        EncodingMetadata().addColumn("col0", column.build()).build();

    verifyRebatchInvariant(inputs, metadata, inputType, targetBatchSize);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// Flat COMBINED SKIP, unweighted or weighted:
// ROW<ARRAY<T>...> or ROW<ARRAY<ROW<T, REAL>>...> -> KeyedJaggedTensor, whose
// lengths (and weighted ids) take T's type under indexType=SCHEMA and int64
// under INT64. The fused side streams an unweighted column one key per stream
// and joins weighted fragments with KeyedJaggedTensor::cat; either would
// promote lengths typed differently from encode-once, which the dtype-strict
// comparison catches.
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, flatKjtIndexTypes) {
  auto fuzzer = makeFuzzer();
  // The weighted path reads its pair ROW elements without decoding them, so
  // weighted inputs are generated without dictionary or constant wrappers. It
  // also checks only the key and weight children for nulls, never the pair
  // struct's own null bit, so an input with null pairs and its flat copy (the
  // reference below) can encode differently -- with INT64 too. Weighted
  // inputs therefore carry no nulls inside the arrays; null entries are
  // covered by the deterministic encoder and parity tests.
  auto unwrappedOptions = fuzzerOptions();
  unwrappedOptions.allowDictionaryVector = false;
  unwrappedOptions.allowConstantVector = false;
  unwrappedOptions.containerHasNulls = false;
  velox::VectorFuzzer unwrappedFuzzer(unwrappedOptions, pool(), seed_);

  for (int i = 0; i < kIterations; ++i) {
    // One id type for every feature: SCHEMA rejects a column that mixes them.
    const velox::TypePtr idType =
        randBool() ? velox::TypePtr{velox::INTEGER()} : velox::BIGINT();
    const bool weighted = randBool();
    const auto indexType =
        randBool() ? KjtIndexType::SCHEMA : KjtIndexType::INT64;
    // At least one feature: a KeyedJaggedTensor without keys reports a batch
    // size of 0, which the row accounting below relies on.
    const auto numFeatures = randInt(1, 3);
    // Weighted ids each from a MAP or from ARRAY<ROW<K, V>> pairs, so a
    // column may mix them.
    std::vector<std::string> names;
    std::vector<velox::TypePtr> featureTypes;
    for (size_t f = 0; f < numFeatures; ++f) {
      names.push_back(std::to_string(f));
      if (!weighted) {
        featureTypes.push_back(velox::ARRAY(idType));
      } else if (randBool()) {
        featureTypes.push_back(velox::MAP(idType, velox::REAL()));
      } else {
        featureTypes.push_back(
            velox::ARRAY(velox::ROW({idType, velox::REAL()})));
      }
    }
    auto inputType = velox::ROW(
        {"col0"}, {velox::ROW(std::move(names), std::move(featureTypes))});
    auto inputs =
        generateInputs(weighted ? unwrappedFuzzer : fuzzer, inputType);
    auto totalRows = totalRowCount(inputs);
    auto targetBatchSize = static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} inputType={} indexType={} inputs={} totalRows={} "
            "targetBatchSize={} seed={}",
            i,
            inputType->toString(),
            indexType == KjtIndexType::SCHEMA ? "SCHEMA" : "INT64",
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto column = JaggedFeature()
                      .combinedOutput()
                      .lengths()
                      .valueEncoding(
                          weighted ? DenseFeature().weighted().skipNulls()
                                   : DenseFeature().skipNulls())
                      .build();
    setColumnKjtIndexType(column, indexType);
    auto metadata =
        EncodingMetadata().addColumn("col0", std::move(column)).build();

    verifyKeyedJaggedRebatchInvariant(
        inputs, metadata, inputType, targetBatchSize);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// Weighted string-keyed jagged encoding:
//   MAP<INTEGER|BIGINT, MAP<VARCHAR, T>>, ROW<MAP<VARCHAR, T>...>,
//   and bare MAP<VARCHAR, T> SINGLE
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderFuzzerTest, jaggedWeightedStringMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    const velox::TypePtr outerKeyType =
        randBool() ? velox::TypePtr{velox::INTEGER()} : velox::BIGINT();
    const auto weightType = randPrimitiveType();
    const bool useLengths = randBool();
    const auto inputType = velox::ROW(
        {"col0"},
        {velox::MAP(outerKeyType, velox::MAP(velox::VARCHAR(), weightType))});
    auto inputs = generateInputs(fuzzer, inputType);
    auto concatenated = concatenateRowVectors(inputs);
    auto featureIds = extractRandomFeatureIds(concatenated->childAt(0), rng_);
    auto format = FeatureOutputFormat::DICT;
    if (featureIds.size() == 1 && randBool()) {
      format = FeatureOutputFormat::SINGLE;
    } else if (randBool()) {
      format = FeatureOutputFormat::LIST;
    }
    const auto totalRows = totalRowCount(inputs);
    const auto targetBatchSize =
        static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} outerKey={} weightType={} features={} format={} "
            "lengths={} inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            outerKeyType->toString(),
            weightType->toString(),
            featureIds.size(),
            static_cast<int>(format),
            useLengths,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto colBuilder = JaggedFeature()
                          .outputFormat(format)
                          .featureIds(featureIds)
                          .valueEncoding(WeightedStringFeature());
    if (useLengths) {
      colBuilder.lengths();
    }
    auto metadata =
        EncodingMetadata().addColumn("col0", colBuilder.build()).build();

    verifyRebatchInvariant(inputs, metadata, inputType, targetBatchSize);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

TEST_F(RebatchEncoderFuzzerTest, jaggedWeightedStringRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    const auto numChildren = static_cast<int>(randInt(1, 4));
    const bool useLengths = randBool();
    const bool includeMissing = randBool();
    std::vector<std::string> names;
    std::vector<velox::TypePtr> childTypes;
    std::vector<int64_t> featureIds;
    for (int f = 0; f < numChildren; ++f) {
      const auto id = static_cast<int64_t>((f + 1) * 10);
      names.push_back(std::to_string(id));
      featureIds.push_back(id);
      childTypes.push_back(velox::MAP(velox::VARCHAR(), randPrimitiveType()));
    }
    if (includeMissing) {
      featureIds.push_back(999);
    }

    auto format = FeatureOutputFormat::DICT;
    if (featureIds.size() == 1 && randBool()) {
      format = FeatureOutputFormat::SINGLE;
    } else if (randBool()) {
      format = FeatureOutputFormat::LIST;
    }

    const auto inputType = velox::ROW(
        {"col0"}, {velox::ROW(std::move(names), std::move(childTypes))});
    auto inputs = generateInputs(fuzzer, inputType);
    const auto totalRows = totalRowCount(inputs);
    const auto targetBatchSize =
        static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} inputType={} features={} format={} lengths={} "
            "inputs={} totalRows={} targetBatchSize={} seed={}",
            i,
            inputType->toString(),
            featureIds.size(),
            static_cast<int>(format),
            useLengths,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto colBuilder = JaggedFeature()
                          .outputFormat(format)
                          .featureIds(featureIds)
                          .valueEncoding(WeightedStringFeature());
    if (useLengths) {
      colBuilder.lengths();
    }
    auto metadata =
        EncodingMetadata().addColumn("col0", colBuilder.build()).build();

    verifyRebatchInvariant(inputs, metadata, inputType, targetBatchSize);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

TEST_F(RebatchEncoderFuzzerTest, jaggedWeightedStringSingleMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    const auto weightType = randPrimitiveType();
    const bool useLengths = randBool();
    const auto inputType =
        velox::ROW({"col0"}, {velox::MAP(velox::VARCHAR(), weightType)});
    auto inputs = generateInputs(fuzzer, inputType);
    const auto totalRows = totalRowCount(inputs);
    const auto targetBatchSize =
        static_cast<int64_t>(randInt(1, totalRows * 2));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} weightType={} lengths={} inputs={} totalRows={} "
            "targetBatchSize={} seed={}",
            i,
            weightType->toString(),
            useLengths,
            inputs.size(),
            totalRows,
            targetBatchSize,
            seed_));

    auto colBuilder =
        JaggedFeature().singleOutput().valueEncoding(WeightedStringFeature());
    if (useLengths) {
      colBuilder.lengths();
    }
    auto metadata =
        EncodingMetadata().addColumn("col0", colBuilder.build()).build();

    verifyRebatchInvariant(inputs, metadata, inputType, targetBatchSize);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

} // namespace
} // namespace facebook::a11::encoder
