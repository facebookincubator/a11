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

#include <cstring>
#include <random>
#include <set>

#include <fmt/format.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/TensorSerialization.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "a11/encoder/tests/VectorTestUtils.h"
#include "a11/fuzzer/TensorEquals.h"
#include "velox/common/testutil/RandomSeed.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11 {

using encoder::DenseFeature;
using encoder::FeatureGroup;
using encoder::JaggedFeature;
using encoder::NullHandling;
using encoder::WeightedStringFeature;

namespace {

// Primitive types supported by the encoder's toScalarType().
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

class EncoderFuzzerTest : public ::testing::Test,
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
    LOG(INFO) << "EncoderFuzzer seed: " << seed_;
    rng_.seed(seed_);
  }

  // Children the tiled dense path can consume: no indirection. One dictionary
  // child among the dozens a wide iteration generates would send the whole
  // column group to the fallback and the widening would never be exercised --
  // at ~50% dictionary per child that is a certainty, not a risk, which is why
  // it cannot be left to iteration count. Constants ARE allowed, since the
  // adapter expands them into contiguous streams the tiled kernel accepts.
  velox::VectorFuzzer makeTileableFuzzer() {
    velox::VectorFuzzer::Options opts;
    opts.nullRatio = 0.2;
    opts.containerLength = 8;
    opts.containerVariableLength = true;
    opts.containerHasNulls = true;
    opts.normalizeMapKeys = true;
    opts.allowDictionaryVector = false;
    opts.allowConstantVector = true;
    opts.allowLazyVector = false;
    opts.allowSlice = false;
    return velox::VectorFuzzer(opts, pool(), seed_);
  }

  velox::VectorFuzzer makeFuzzer() {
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
    return velox::VectorFuzzer(opts, pool(), seed_);
  }

  velox::TypePtr randPrimitiveType() {
    return kPrimitiveTypes[randInt(0, kPrimitiveTypes.size() - 1)];
  }

  size_t randInt(size_t lo, size_t hi) {
    return std::uniform_int_distribution<size_t>(lo, hi)(rng_);
  }

  velox::vector_size_t randBatchSize() {
    return static_cast<velox::vector_size_t>(randInt(1, 64));
  }

  bool randBool() {
    return std::uniform_int_distribution<int>(0, 1)(rng_);
  }

  // Verifies batch size matches, serialization round-trips, and that
  // encode(v) == encode(flatten(v)) — the output must be the same
  // regardless of input encoding.
  void verifyBasicInvariants(
      const velox::VectorPtr& vector,
      const TensorPtr& result,
      const encoder::ColumnMetadata* metadata = nullptr) {
    ASSERT_EQ(result->batchSize(), vector->size());

    auto deserialized = tensorFromIValue(result->toIValue());
    ASSERT_TRUE(tensorEquals(result, deserialized))
        << tensorDiff(result, deserialized);

    // Invariant: encode(v) == encode(flatten(v)).
    auto flat = velox::BaseVector::copy(*vector, pool());
    auto flatResult = encode(flat, metadata);
    ASSERT_TRUE(tensorEquals(result, flatResult))
        << "encode(v) != encode(flatten(v))\n"
        << tensorDiff(result, flatResult);
    // Invariant: the column's declared schema is what it emits.
    if (metadata != nullptr) {
      auto schema = detail::resolveTensorSchema(*metadata, vector->type());
      ASSERT_TRUE(schema->matches(*result))
          << "schema " << schema->toString() << " vs " << result->toString();
    }
  }

  // Verifies that null positions in a DenseMaskedTensor have zero data values.
  // No-op for DenseTensor or non-dense results.
  void verifyDenseNullZeroing(const TensorPtr& result) {
    auto* dense = dynamic_cast<const DenseMaskedTensor*>(result.get());
    if (!dense) {
      return;
    }
    auto nullMask = ~dense->mask();
    if (nullMask.any().item<bool>()) {
      auto nullValues = dense->tensor().masked_select(nullMask);
      ASSERT_TRUE(nullValues.eq(0).all().item<bool>())
          << "Non-zero data at null positions";
    }
  }

  unsigned int seed_{};
  std::mt19937 rng_;
};

// ---------------------------------------------------------------------------
// Dense primitive encoding: FlatVector<T> -> DenseMaskedTensor [N]
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, densePrimitive) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto type = randPrimitiveType();
    auto batchSize = randBatchSize();
    auto vector = fuzzer.fuzz(type, batchSize);
    bool useAddMask = randBool();

    SCOPED_TRACE(
        fmt::format(
            "iteration={} type={} batchSize={} useAddMask={} seed={}",
            i,
            type->toString(),
            batchSize,
            useAddMask,
            seed_));

    auto meta =
        DenseFeature()
            .combinedOutput()
            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
            .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
    verifyDenseNullZeroing(result);

    auto* base = as<const DenseBaseTensor>(result.get());
    ASSERT_EQ(base->tensor().dim(), 1);
    ASSERT_EQ(base->tensor().size(0), batchSize);
  }
}

// ---------------------------------------------------------------------------
// Dense ROW encoding: RowVector -> DenseMaskedTensor [N, C] or [C, N]
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, denseRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));
    auto batchSize = randBatchSize();
    bool isColumnMajor = randBool();
    bool useAddMask = randBool();

    std::vector<velox::TypePtr> childTypes(numChildren, elemType);
    std::vector<std::string> names;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    auto vector = fuzzer.fuzz(rowType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} batchSize={} "
            "colMajor={} useAddMask={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            batchSize,
            isColumnMajor,
            useAddMask,
            seed_));

    auto meta =
        DenseFeature()
            .combinedOutput()
            .columnMajor(isColumnMajor)
            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
            .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
    verifyDenseNullZeroing(result);

    auto* base = as<const DenseBaseTensor>(result.get());
    if (isColumnMajor) {
      ASSERT_EQ(base->tensor().size(0), numChildren);
      ASSERT_EQ(base->tensor().size(1), batchSize);
    } else {
      ASSERT_EQ(base->tensor().size(0), batchSize);
      ASSERT_EQ(base->tensor().size(1), numChildren);
    }
  }
}

// Verifies that row-major and column-major ROW encodings are transposes.
TEST_F(EncoderFuzzerTest, denseRowColumnMajorTranspose) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));
    auto batchSize = randBatchSize();

    std::vector<velox::TypePtr> childTypes(numChildren, elemType);
    std::vector<std::string> names;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    auto vector = fuzzer.fuzz(rowType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} batchSize={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            batchSize,
            seed_));

    // Row-major (default).
    auto rowResult = encode(vector);

    // Column-major.
    auto colMeta = DenseFeature().combinedOutput().columnMajor().build();
    auto colResult = encode(vector, &colMeta);

    auto* rowDenseMaskedTensor = as<const DenseMaskedTensor>(rowResult.get());
    auto* colDenseMaskedTensor = as<const DenseMaskedTensor>(colResult.get());
    ASSERT_TRUE(
        at::equal(
            rowDenseMaskedTensor->tensor(), colDenseMaskedTensor->tensor().t()))
        << "Data tensors are not transposes of each other";
    ASSERT_TRUE(
        at::equal(
            rowDenseMaskedTensor->mask(), colDenseMaskedTensor->mask().t()))
        << "Mask tensors are not transposes of each other";
  }
}

// Dense ROW with featureIds: select/reorder children by name.
TEST_F(EncoderFuzzerTest, denseRowWithFeatureIds) {
  auto fuzzer = makeFuzzer();
  auto tileableFuzzer = makeTileableFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    // Every 25th iteration goes wide and tall enough to clear the tiled
    // kernel's size floor (>= 64 output columns, >= 128 rows). Without this
    // the fuzzer only ever exercises the per-column fallback, and the tiled
    // path would be covered by a single hand-written test.
    const bool tileable = (i % 25) == 0;
    // Sample the wide iterations from tile-boundary values rather than a
    // uniform range: exact multiples and one-off edges are where the
    // write-out's ragged handling can go wrong, and a uniform draw would
    // reach them only by chance.
    static constexpr int kTileableCols[] = {64, 65, 96, 129};
    static constexpr int kTileableRows[] = {128, 129, 192, 257};
    auto numChildren = tileable ? kTileableCols[randInt(0, 3)]
                                : static_cast<int>(randInt(2, 6));
    auto batchSize = tileable
        ? static_cast<velox::vector_size_t>(kTileableRows[randInt(0, 3)])
        : randBatchSize();
    bool isColumnMajor = randBool();

    std::vector<velox::TypePtr> childTypes(numChildren, elemType);
    std::vector<std::string> names;
    std::vector<int64_t> allIds;
    for (int j = 0; j < numChildren; ++j) {
      auto id = static_cast<int64_t>(j * 10);
      names.push_back(std::to_string(id));
      allIds.push_back(id);
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    // The tiled path requires a null-free ROW, so the wide iterations must
    // suppress top-level nulls to reach it.
    auto vector = tileable
        ? tileableFuzzer.fuzzRow(
              rowType, batchSize, /*allowTopLevelNulls=*/false)
        : fuzzer.fuzz(rowType, batchSize);

    // Select a random subset, possibly add a non-existent feature.
    std::shuffle(allIds.begin(), allIds.end(), rng_);
    auto numSelected = randInt(0, allIds.size());
    std::vector<int64_t> selectedIds(
        allIds.begin(), allIds.begin() + numSelected);
    if (randBool()) {
      selectedIds.push_back(999);
    }

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} selected={} "
            "batchSize={} colMajor={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            selectedIds.size(),
            batchSize,
            isColumnMajor,
            seed_));

    auto meta = DenseFeature()
                    .combinedOutput()
                    .columnMajor(isColumnMajor)
                    .featureIds(selectedIds)
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
    verifyDenseNullZeroing(result);

    auto* base = as<const DenseBaseTensor>(result.get());
    auto numFeatures = static_cast<int64_t>(selectedIds.size());
    if (isColumnMajor) {
      ASSERT_EQ(base->tensor().size(0), numFeatures);
      ASSERT_EQ(base->tensor().size(1), batchSize);
    } else {
      ASSERT_EQ(base->tensor().size(0), batchSize);
      ASSERT_EQ(base->tensor().size(1), numFeatures);
    }
  }
}

// ---------------------------------------------------------------------------
// Dense MAP encoding: MAP<BIGINT, T> -> DenseMaskedTensor [N, F] or [F, N]
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, denseMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto valueType = randPrimitiveType();
    auto batchSize = randBatchSize();
    bool isColumnMajor = randBool();
    bool useAddMask = randBool();

    auto mapType = velox::MAP(velox::BIGINT(), valueType);
    auto vector = fuzzer.fuzz(mapType, batchSize);
    auto featureIds = extractRandomFeatureIds(vector, rng_);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} valueType={} batchSize={} features={} "
            "colMajor={} useAddMask={} seed={}",
            i,
            valueType->toString(),
            batchSize,
            featureIds.size(),
            isColumnMajor,
            useAddMask,
            seed_));

    auto meta =
        DenseFeature()
            .combinedOutput()
            .columnMajor(isColumnMajor)
            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
            .featureIds(featureIds)
            .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
    verifyDenseNullZeroing(result);

    auto* base = as<const DenseBaseTensor>(result.get());
    auto numFeatures = static_cast<int64_t>(featureIds.size());
    if (isColumnMajor) {
      ASSERT_EQ(base->tensor().size(0), numFeatures);
      ASSERT_EQ(base->tensor().size(1), batchSize);
    } else {
      ASSERT_EQ(base->tensor().size(0), batchSize);
      ASSERT_EQ(base->tensor().size(1), numFeatures);
    }
  }
}

// ---------------------------------------------------------------------------
// Dense SINGLE ROW encoding: RowVector(1 child) -> DenseMaskedTensor [N]
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, denseSingleRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto batchSize = randBatchSize();
    bool useAddMask = randBool();

    auto rowType = velox::ROW({"0"}, {elemType});
    auto vector = fuzzer.fuzz(rowType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} batchSize={} useAddMask={} seed={}",
            i,
            elemType->toString(),
            batchSize,
            useAddMask,
            seed_));

    // Without featureIds: single child extracted directly.
    auto meta =
        DenseFeature()
            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
            .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
    verifyDenseNullZeroing(result);

    auto* base = as<const DenseBaseTensor>(result.get());
    ASSERT_EQ(base->tensor().dim(), 1);
    ASSERT_EQ(base->tensor().size(0), batchSize);
  }
}

TEST_F(EncoderFuzzerTest, denseSingleRowWithFeatureId) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));
    auto batchSize = randBatchSize();
    bool useAddMask = randBool();

    std::vector<velox::TypePtr> childTypes(numChildren, elemType);
    std::vector<std::string> names;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    auto vector = fuzzer.fuzz(rowType, batchSize);

    // Pick a random child index as the single feature ID to extract.
    auto targetChild = static_cast<int>(randInt(0, numChildren - 1));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} target={} batchSize={} "
            "useAddMask={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            targetChild,
            batchSize,
            useAddMask,
            seed_));

    auto meta =
        DenseFeature()

            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
            .featureIds({targetChild})
            .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
    verifyDenseNullZeroing(result);

    auto* base = as<const DenseBaseTensor>(result.get());
    ASSERT_EQ(base->tensor().dim(), 1);
    ASSERT_EQ(base->tensor().size(0), batchSize);
  }
}

// ---------------------------------------------------------------------------
// Dense DICT encoding: ROW<T, T, ...> -> DictTensor<[N], [N], ...>
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, denseDictRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));
    auto batchSize = randBatchSize();
    bool useAddMask = randBool();

    std::vector<velox::TypePtr> childTypes(numChildren, elemType);
    std::vector<std::string> names;
    std::vector<int64_t> featureIds;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
      featureIds.push_back(j);
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    auto vector = fuzzer.fuzz(rowType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} batchSize={} useAddMask={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            batchSize,
            useAddMask,
            seed_));

    auto meta =
        DenseFeature()
            .dictOutput()
            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
            .featureIds(featureIds)
            .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* dict = as<const DictTensor<int64_t>>(result.get());
    ASSERT_EQ(dict->size(), numChildren);
    for (int c = 0; c < numChildren; ++c) {
      EXPECT_EQ(dict->keyAt(c), c);
      auto* inner = as<const DenseBaseTensor>(dict->valueAt(c).get());
      ASSERT_EQ(inner->tensor().dim(), 1);
      ASSERT_EQ(inner->tensor().size(0), batchSize);
    }
  }
}

TEST_F(EncoderFuzzerTest, denseDictRowNoFeatureIds) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));
    auto batchSize = randBatchSize();
    bool useAddMask = randBool();

    std::vector<velox::TypePtr> childTypes(numChildren, elemType);
    std::vector<std::string> names;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    auto vector = fuzzer.fuzz(rowType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} batchSize={} useAddMask={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            batchSize,
            useAddMask,
            seed_));

    auto meta =
        DenseFeature()
            .dictOutput()
            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
            .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* dict = as<const DictTensor<int64_t>>(result.get());
    ASSERT_EQ(dict->size(), numChildren);
    for (int c = 0; c < numChildren; ++c) {
      EXPECT_EQ(dict->keyAt(c), c);
      auto* inner = as<const DenseBaseTensor>(dict->valueAt(c).get());
      ASSERT_EQ(inner->tensor().dim(), 1);
      ASSERT_EQ(inner->tensor().size(0), batchSize);
    }
  }
}

// ---------------------------------------------------------------------------
// Dense EMBEDDING encoding: ROW<ARRAY<T>...> -> DictTensor of [N, D] tensors
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, denseEmbedding) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto numChildren = static_cast<int>(randInt(1, 5));
    auto batchSize = randBatchSize();

    std::vector<velox::TypePtr> childTypes(numChildren, velox::ARRAY(elemType));
    std::vector<std::string> names;
    std::vector<int64_t> featureIds;
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
      featureIds.push_back(j);
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    auto vector = fuzzer.fuzz(rowType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} children={} batchSize={} seed={}",
            i,
            elemType->toString(),
            numChildren,
            batchSize,
            seed_));

    auto meta = DenseFeature()
                    .embedding()
                    .listOutput()
                    .noMask()
                    .featureIds(featureIds)
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* list = as<const ListTensor>(result.get());
    ASSERT_EQ(list->size(), numChildren);
    for (uint32_t c = 0; c < list->size(); ++c) {
      auto* inner = as<const DenseTensor>(list->at(c).get());
      ASSERT_EQ(inner->tensor().dim(), 2);
      ASSERT_EQ(inner->tensor().size(0), batchSize);
    }
  }
}

// ---------------------------------------------------------------------------
// Jagged COMBINED encoding: ROW<ARRAY<T>...> -> JaggedTensor([N, F])
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, jaggedCombined) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = velox::REAL();
    auto numChildren = static_cast<int>(randInt(1, 5));
    auto batchSize = randBatchSize();

    std::vector<velox::TypePtr> childTypes(numChildren, velox::ARRAY(elemType));
    std::vector<std::string> names;
    names.reserve(numChildren);
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    auto vector = fuzzer.fuzz(rowType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} children={} batchSize={} seed={}",
            i,
            numChildren,
            batchSize,
            seed_));

    auto meta = JaggedFeature()
                    .combinedOutput()
                    .valueEncoding(DenseFeature().noMask())
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* jagged = as<const JaggedTensor>(result.get());
    EXPECT_EQ(jagged->batchSize(), batchSize);

    auto* inner = as<const DenseTensor>(jagged->values().get());
    ASSERT_EQ(inner->tensor().dim(), 2);
    ASSERT_EQ(inner->tensor().size(1), numChildren);
  }
}

TEST_F(EncoderFuzzerTest, jaggedCombinedWithMask) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = velox::REAL();
    auto numChildren = static_cast<int>(randInt(1, 5));
    auto batchSize = randBatchSize();

    std::vector<velox::TypePtr> childTypes(numChildren, velox::ARRAY(elemType));
    std::vector<std::string> names;
    names.reserve(numChildren);
    for (int j = 0; j < numChildren; ++j) {
      names.push_back(std::to_string(j));
    }
    auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    auto vector = fuzzer.fuzz(rowType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} children={} batchSize={} seed={}",
            i,
            numChildren,
            batchSize,
            seed_));

    auto meta = JaggedFeature()
                    .combinedOutput()
                    .valueEncoding(DenseFeature().addMask())
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* jagged = as<const JaggedTensor>(result.get());
    EXPECT_EQ(jagged->batchSize(), batchSize);

    auto* inner = as<const DenseMaskedTensor>(jagged->values().get());
    ASSERT_EQ(inner->tensor().dim(), 2);
    ASSERT_EQ(inner->tensor().size(1), numChildren);
    ASSERT_EQ(inner->mask().sizes(), inner->tensor().sizes());
    ASSERT_EQ(inner->mask().scalar_type(), at::kBool);
  }
}

// ---------------------------------------------------------------------------
// Dense DICT MAP encoding: MAP<int, T> + DICT -> DictTensor of [N] tensors
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, denseDictMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto valueType = randPrimitiveType();
    auto batchSize = randBatchSize();
    bool useAddMask = randBool();

    auto mapType = velox::MAP(velox::BIGINT(), valueType);
    auto vector = fuzzer.fuzz(mapType, batchSize);
    auto featureIds = extractRandomFeatureIds(vector, rng_);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} valueType={} batchSize={} features={} "
            "useAddMask={} seed={}",
            i,
            valueType->toString(),
            batchSize,
            featureIds.size(),
            useAddMask,
            seed_));

    auto meta =
        DenseFeature()
            .dictOutput()
            .nullHandling(
                useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
            .featureIds(featureIds)
            .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* dict = as<const DictTensor<int64_t>>(result.get());
    ASSERT_EQ(dict->size(), featureIds.size());
    for (size_t c = 0; c < featureIds.size(); ++c) {
      EXPECT_EQ(dict->keyAt(c), featureIds[c]);
      auto* inner = as<const DenseBaseTensor>(dict->valueAt(c).get());
      ASSERT_EQ(inner->tensor().dim(), 1);
      ASSERT_EQ(inner->tensor().size(0), batchSize);
    }
  }
}

// ---------------------------------------------------------------------------
// Jagged ARRAY encoding: ARRAY<T> -> JaggedTensor(DenseMaskedTensor)
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, jaggedArray) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto batchSize = randBatchSize();
    auto nullHandling = static_cast<encoder::NullHandling>(randInt(0, 2));

    auto arrayType = velox::ARRAY(elemType);
    auto vector = fuzzer.fuzz(arrayType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} batchSize={} nullHandling={} seed={}",
            i,
            elemType->toString(),
            batchSize,
            static_cast<int>(nullHandling),
            seed_));

    auto meta = JaggedFeature()
                    .dictOutput()
                    .valueEncoding(DenseFeature().nullHandling(nullHandling))
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* jaggedTensor = as<const JaggedTensor>(result.get());
    ASSERT_EQ(jaggedTensor->offsets().dim(), 1);
    ASSERT_EQ(jaggedTensor->offsets().size(0), batchSize);
  }
}

// ---------------------------------------------------------------------------
// Jagged MAP DICT encoding: MAP<BIGINT, ARRAY<T>> -> DictTensor
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, jaggedMapDict) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto batchSize = randBatchSize();
    auto nullHandling = static_cast<encoder::NullHandling>(randInt(0, 2));

    auto mapType = velox::MAP(velox::BIGINT(), velox::ARRAY(elemType));
    auto vector = fuzzer.fuzz(mapType, batchSize);
    auto featureIds = extractRandomFeatureIds(vector, rng_);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} batchSize={} features={} "
            "nullHandling={} seed={}",
            i,
            elemType->toString(),
            batchSize,
            featureIds.size(),
            static_cast<int>(nullHandling),
            seed_));

    auto meta = JaggedFeature()
                    .dictOutput()
                    .featureIds(featureIds)
                    .valueEncoding(DenseFeature().nullHandling(nullHandling))
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    ASSERT_EQ(result->batchSize(), batchSize);
  }
}

// ---------------------------------------------------------------------------
// Weighted jagged MAP encoding: MAP<K, V> -> JaggedTensor(DenseWeightedTensor)
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, weightedJaggedMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto keyType = randPrimitiveType();
    auto valueType = randPrimitiveType();
    auto batchSize = randBatchSize();

    auto mapType = velox::MAP(keyType, valueType);
    auto vector = fuzzer.fuzz(mapType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} keyType={} valueType={} batchSize={} seed={}",
            i,
            keyType->toString(),
            valueType->toString(),
            batchSize,
            seed_));

    auto meta = JaggedFeature()
                    .valueEncoding(DenseFeature().weighted().skipNulls())
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* jaggedTensor = as<const JaggedTensor>(result.get());
    ASSERT_EQ(jaggedTensor->offsets().dim(), 1);
    ASSERT_EQ(jaggedTensor->offsets().size(0), batchSize);
  }
}

// ---------------------------------------------------------------------------
// Weighted jagged MAP DICT: MAP<BIGINT, MAP<K, V>> -> DictTensor
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, weightedJaggedMapDict) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto keyType = randPrimitiveType();
    auto valueType = randPrimitiveType();
    auto batchSize = randBatchSize();

    auto innerMapType = velox::MAP(keyType, valueType);
    auto outerMapType = velox::MAP(velox::BIGINT(), innerMapType);
    auto vector = fuzzer.fuzz(outerMapType, batchSize);
    auto featureIds = extractRandomFeatureIds(vector, rng_);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} keyType={} valueType={} batchSize={} "
            "features={} seed={}",
            i,
            keyType->toString(),
            valueType->toString(),
            batchSize,
            featureIds.size(),
            seed_));

    auto meta = JaggedFeature()
                    .dictOutput()
                    .featureIds(featureIds)
                    .valueEncoding(DenseFeature().weighted().skipNulls())
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    ASSERT_EQ(result->batchSize(), batchSize);
  }
}

// ---------------------------------------------------------------------------
// Event jagged encoding: ARRAY<ARRAY<T>> -> JaggedTensor(JaggedTensor(...))
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, eventJagged) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto batchSize = randBatchSize();
    auto nullHandling = static_cast<encoder::NullHandling>(randInt(0, 2));

    auto arrayType = velox::ARRAY(velox::ARRAY(elemType));
    auto vector = fuzzer.fuzz(arrayType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} batchSize={} nullHandling={} seed={}",
            i,
            elemType->toString(),
            batchSize,
            static_cast<int>(nullHandling),
            seed_));

    auto meta = JaggedFeature()
                    .valueEncoding(
                        JaggedFeature().valueEncoding(
                            DenseFeature().nullHandling(nullHandling)))
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* outerJagged = as<const JaggedTensor>(result.get());
    ASSERT_EQ(outerJagged->offsets().dim(), 1);
    ASSERT_EQ(outerJagged->offsets().size(0), batchSize);
  }
}

// ---------------------------------------------------------------------------
// Event COMBINED encoding: ROW<ARRAY<ARRAY<T>>...> -> JaggedTensor(KJT)
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, eventCombined) {
  // AT_DISPATCH_ALL_TYPES inside encodeKeyedJaggedTensor does not support Bool.
  const std::vector<velox::TypePtr> kNumericTypes = {
      velox::TINYINT(),
      velox::SMALLINT(),
      velox::INTEGER(),
      velox::BIGINT(),
      velox::REAL(),
      velox::DOUBLE(),
  };
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = kNumericTypes[randInt(0, kNumericTypes.size() - 1)];
    auto batchSize = randBatchSize();
    auto numFeatures = static_cast<int>(randInt(1, 5));

    auto childType = velox::ARRAY(velox::ARRAY(elemType));
    std::vector<std::string> childNames;
    std::vector<velox::VectorPtr> children;
    for (int f = 0; f < numFeatures; ++f) {
      childNames.push_back(std::to_string(f));
      children.push_back(fuzzer.fuzz(childType, batchSize));
    }

    auto rowType = velox::ROW(
        std::move(childNames),
        std::vector<velox::TypePtr>(numFeatures, childType));
    auto vector = std::make_shared<velox::RowVector>(
        pool(), rowType, nullptr, batchSize, std::move(children));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} batchSize={} numFeatures={} seed={}",
            i,
            elemType->toString(),
            batchSize,
            numFeatures,
            seed_));

    auto meta = JaggedFeature()
                    .combinedOutput()
                    .valueEncoding(
                        JaggedFeature().valueEncoding(DenseFeature().noMask()))
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* jagged = as<const JaggedTensor>(result.get());
    ASSERT_EQ(jagged->offsets().dim(), 1);
    ASSERT_EQ(jagged->offsets().size(0), batchSize);

    auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
    ASSERT_NE(kjt, nullptr);
    ASSERT_EQ(kjt->numKeys(), numFeatures);
  }
}

// ---------------------------------------------------------------------------
// Event COMBINED WEIGHTED: ROW<ARRAY<MAP<K,V>>...> ->
// JaggedTensor(KeyedJaggedTensor(DenseWeightedTensor))
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, eventCombinedWeighted) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto batchSize = randBatchSize();
    auto numFeatures = static_cast<int>(randInt(1, 5));

    auto childType = velox::ARRAY(velox::MAP(velox::BIGINT(), velox::REAL()));
    std::vector<std::string> childNames;
    std::vector<velox::VectorPtr> children;
    for (int f = 0; f < numFeatures; ++f) {
      childNames.push_back(std::to_string(f));
      children.push_back(fuzzer.fuzz(childType, batchSize));
    }

    auto rowType = velox::ROW(
        std::move(childNames),
        std::vector<velox::TypePtr>(numFeatures, childType));
    auto vector = std::make_shared<velox::RowVector>(
        pool(), rowType, nullptr, batchSize, std::move(children));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} numFeatures={} seed={}",
            i,
            batchSize,
            numFeatures,
            seed_));

    auto meta = JaggedFeature()
                    .combinedOutput()
                    .valueEncoding(
                        JaggedFeature().valueEncoding(
                            DenseFeature().weighted().skipNulls()))
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* jagged = as<const JaggedTensor>(result.get());
    ASSERT_EQ(jagged->offsets().dim(), 1);
    ASSERT_EQ(jagged->offsets().size(0), batchSize);

    auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
    ASSERT_NE(kjt, nullptr);
    ASSERT_EQ(kjt->numKeys(), numFeatures);

    auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
    ASSERT_NE(weighted, nullptr);
    ASSERT_EQ(weighted->tensor().size(0), weighted->weights().size(0));
  }
}

// ---------------------------------------------------------------------------
// Event DICT encoding: ROW<ARRAY<ARRAY<T>>...> -> DictTensor(JaggedTensor)
// Each feature's inner arrays are encoded as dense [N, D] embeddings.
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, eventDict) {
  const std::vector<velox::TypePtr> kNumericTypes = {
      velox::TINYINT(),
      velox::SMALLINT(),
      velox::INTEGER(),
      velox::BIGINT(),
      velox::REAL(),
      velox::DOUBLE(),
  };
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = kNumericTypes[randInt(0, kNumericTypes.size() - 1)];
    auto batchSize = randBatchSize();
    auto numFeatures = static_cast<int>(randInt(1, 5));

    auto childType = velox::ARRAY(velox::ARRAY(elemType));
    std::vector<std::string> childNames;
    std::vector<velox::VectorPtr> children;
    std::vector<int64_t> featureIds;
    for (int f = 0; f < numFeatures; ++f) {
      auto featureId = static_cast<int64_t>((f + 1) * 10);
      childNames.push_back(std::to_string(featureId));
      featureIds.push_back(featureId);
      children.push_back(fuzzer.fuzz(childType, batchSize));
    }

    auto rowType = velox::ROW(
        std::move(childNames),
        std::vector<velox::TypePtr>(numFeatures, childType));
    auto vector = std::make_shared<velox::RowVector>(
        pool(), rowType, nullptr, batchSize, std::move(children));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} batchSize={} numFeatures={} seed={}",
            i,
            elemType->toString(),
            batchSize,
            numFeatures,
            seed_));

    auto meta = JaggedFeature()
                    .dictOutput()
                    .valueEncoding(
                        JaggedFeature().valueEncoding(
                            DenseFeature().noMask().featureType(
                                encoder::DenseFeatureType::EMBEDDING)))
                    .featureIds(featureIds)
                    .build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* dict = as<const DictTensor<int64_t>>(result.get());
    ASSERT_NE(dict, nullptr);
    ASSERT_EQ(dict->size(), numFeatures);

    for (int f = 0; f < numFeatures; ++f) {
      EXPECT_EQ(dict->keyAt(f), featureIds[f]);
      auto* jagged = as<const JaggedTensor>(dict->valueAt(f).get());
      ASSERT_NE(jagged, nullptr);
      ASSERT_EQ(jagged->offsets().dim(), 1);
      ASSERT_EQ(jagged->offsets().size(0), batchSize);
    }
  }
}

// ---------------------------------------------------------------------------
// Feature group event ROW encoding: ROW<ARRAY<ARRAY<T>>, ...> -> DictTensor
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, featureGroupEventRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto batchSize = randBatchSize();
    auto numFeatures = static_cast<int>(randInt(1, 5));
    auto nullHandling = static_cast<encoder::NullHandling>(randInt(0, 2));

    // Build ROW children: each is ARRAY<ARRAY<elemType>>.
    auto childType = velox::ARRAY(velox::ARRAY(elemType));
    std::vector<std::string> childNames;
    std::vector<velox::VectorPtr> children;
    std::vector<int64_t> featureIds;
    for (int f = 0; f < numFeatures; ++f) {
      auto featureId = static_cast<int64_t>((f + 1) * 10);
      childNames.push_back(std::to_string(featureId));
      featureIds.push_back(featureId);
      children.push_back(fuzzer.fuzz(childType, batchSize));
    }

    auto rowType = velox::ROW(
        std::move(childNames),
        std::vector<velox::TypePtr>(numFeatures, childType));
    auto vector = std::make_shared<velox::RowVector>(
        pool(), rowType, nullptr, batchSize, std::move(children));

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} batchSize={} numFeatures={} "
            "nullHandling={} seed={}",
            i,
            elemType->toString(),
            batchSize,
            numFeatures,
            static_cast<int>(nullHandling),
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
    auto meta = featureGroup.build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* dict = as<const DictTensor<int64_t>>(result.get());
    ASSERT_NE(dict, nullptr);
    ASSERT_EQ(dict->size(), numFeatures);

    for (int f = 0; f < numFeatures; ++f) {
      EXPECT_EQ(dict->keyAt(f), featureIds[f]);
      auto* outerJagged = as<const JaggedTensor>(dict->valueAt(f).get());
      ASSERT_NE(outerJagged, nullptr);
      ASSERT_EQ(outerJagged->offsets().dim(), 1);
      ASSERT_EQ(outerJagged->offsets().size(0), batchSize);
    }
  }
}

// ---------------------------------------------------------------------------
// Feature group event MAP encoding: MAP<BIGINT, ARRAY<ARRAY<T>>> -> DictTensor
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, featureGroupEventMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    auto elemType = randPrimitiveType();
    auto batchSize = randBatchSize();
    auto nullHandling = static_cast<encoder::NullHandling>(randInt(0, 2));

    auto innerArrayType = velox::ARRAY(velox::ARRAY(elemType));
    auto mapType = velox::MAP(velox::BIGINT(), innerArrayType);
    auto vector = fuzzer.fuzz(mapType, batchSize);
    auto featureIds = extractRandomFeatureIds(vector, rng_);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elemType={} batchSize={} features={} "
            "nullHandling={} seed={}",
            i,
            elemType->toString(),
            batchSize,
            featureIds.size(),
            static_cast<int>(nullHandling),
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
    auto meta = featureGroup.build();

    auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);

    auto* dict = as<const DictTensor<int64_t>>(result.get());
    ASSERT_NE(dict, nullptr);
    ASSERT_EQ(dict->size(), featureIds.size());

    for (size_t f = 0; f < featureIds.size(); ++f) {
      EXPECT_EQ(dict->keyAt(f), featureIds[f]);
      auto* outerJagged = as<const JaggedTensor>(dict->valueAt(f).get());
      ASSERT_NE(outerJagged, nullptr);
      ASSERT_EQ(outerJagged->offsets().dim(), 1);
      ASSERT_EQ(outerJagged->offsets().size(0), batchSize);
    }
  }
}

// ---------------------------------------------------------------------------
// Jagged FLAT ROW against its input: ROW<ARRAY<T>...> -> DictTensor or
// ListTensor of JaggedTensor, each feature checked row by row against the
// input vector itself rather than against another encode, under every null
// handling.
// ---------------------------------------------------------------------------

// Checks `jagged` against ARRAY child `child` of `row`, row by row: a null row
// or array is empty; a null element is dropped under SKIP, and otherwise reads
// 0, masked out under ADD_MASK.
template <typename T>
void expectJaggedMatchesInput(
    const velox::BaseVector& row,
    velox::column_index_t child,
    encoder::NullHandling nullHandling,
    const JaggedTensor& jagged) {
  // The row's arrays and their elements, through Velox's own decodes.
  velox::DecodedVector rows(row);
  velox::DecodedVector arrays(
      *rows.base()->as<velox::RowVector>()->childAt(child));
  const auto* arrayBase = arrays.base()->as<velox::ArrayVector>();
  velox::DecodedVector elements(*arrayBase->elements());

  // The lengths, values and mask the input calls for.
  std::vector<int64_t> lengths;
  std::vector<T> values;
  std::vector<bool> mask;
  for (velox::vector_size_t r = 0; r < row.size(); ++r) {
    int64_t length = 0;
    if (!rows.isNullAt(r) && !arrays.isNullAt(rows.index(r))) {
      const auto array = arrays.index(rows.index(r));
      const auto begin = arrayBase->offsetAt(array);
      for (auto j = begin; j < begin + arrayBase->sizeAt(array); ++j) {
        const bool isNull = elements.isNullAt(j);
        if (isNull && nullHandling == encoder::NullHandling::SKIP) {
          continue;
        }
        values.push_back(isNull ? T{} : elements.valueAt<T>(j));
        mask.push_back(!isNull);
        ++length;
      }
    }
    lengths.push_back(length);
  }

  // The encoded lengths.
  const auto encodedLengths =
      jagged.offsets_to_lengths().to(at::kLong).contiguous();
  ASSERT_EQ(encodedLengths.numel(), row.size());
  EXPECT_EQ(
      std::vector<int64_t>(
          encodedLengths.data_ptr<int64_t>(),
          encodedLengths.data_ptr<int64_t>() + encodedLengths.numel()),
      lengths);

  // The encoded values, compared bitwise so a NaN matches itself, and the
  // mask under ADD_MASK.
  at::Tensor data;
  if (nullHandling == encoder::NullHandling::ADD_MASK) {
    const auto* masked = as<const DenseMaskedTensor>(jagged.values().get());
    data = masked->tensor().contiguous();
    const auto encodedMask = masked->mask().contiguous();
    ASSERT_EQ(encodedMask.numel(), static_cast<int64_t>(mask.size()));
    for (size_t i = 0; i < mask.size(); ++i) {
      EXPECT_EQ(encodedMask.data_ptr<bool>()[i], mask[i]) << "element " << i;
    }
  } else {
    data = as<const DenseTensor>(jagged.values().get())->tensor().contiguous();
  }
  ASSERT_EQ(data.numel(), static_cast<int64_t>(values.size()));
  const auto* encoded = data.data_ptr<T>();
  for (size_t i = 0; i < values.size(); ++i) {
    const T expected = values[i];
    EXPECT_EQ(std::memcmp(&encoded[i], &expected, sizeof(T)), 0)
        << "element " << i;
  }
}

void expectJaggedMatchesInput(
    const velox::TypePtr& elementType,
    const velox::BaseVector& row,
    velox::column_index_t child,
    encoder::NullHandling nullHandling,
    const JaggedTensor& jagged) {
  switch (elementType->kind()) {
    case velox::TypeKind::BOOLEAN:
      return expectJaggedMatchesInput<bool>(row, child, nullHandling, jagged);
    case velox::TypeKind::TINYINT:
      return expectJaggedMatchesInput<int8_t>(row, child, nullHandling, jagged);
    case velox::TypeKind::SMALLINT:
      return expectJaggedMatchesInput<int16_t>(
          row, child, nullHandling, jagged);
    case velox::TypeKind::INTEGER:
      return expectJaggedMatchesInput<int32_t>(
          row, child, nullHandling, jagged);
    case velox::TypeKind::BIGINT:
      return expectJaggedMatchesInput<int64_t>(
          row, child, nullHandling, jagged);
    case velox::TypeKind::REAL:
      return expectJaggedMatchesInput<float>(row, child, nullHandling, jagged);
    case velox::TypeKind::DOUBLE:
      return expectJaggedMatchesInput<double>(row, child, nullHandling, jagged);
    default:
      FAIL() << "unexpected element type " << elementType->toString();
  }
}

TEST_F(EncoderFuzzerTest, jaggedRowMatchesInput) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    // A ROW of 1-4 ARRAY<T> features, possibly wrapped, with nulls at every
    // level.
    const auto elementType = randPrimitiveType();
    const auto numFeatures = static_cast<int>(randInt(1, 4));
    const auto batchSize = randBatchSize();
    const auto nullHandling = static_cast<encoder::NullHandling>(randInt(0, 2));
    const bool dict = randBool();
    std::vector<std::string> names;
    std::vector<int64_t> ids;
    for (int f = 0; f < numFeatures; ++f) {
      ids.push_back(10 + f);
      names.push_back(std::to_string(ids.back()));
    }
    const auto vector = fuzzer.fuzz(
        velox::ROW(
            names,
            std::vector<velox::TypePtr>(
                numFeatures, velox::ARRAY(elementType))),
        batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} elementType={} features={} batchSize={} "
            "nullHandling={} dict={} seed={}",
            i,
            elementType->toString(),
            numFeatures,
            batchSize,
            static_cast<int>(nullHandling),
            dict,
            seed_));

    // Encode as DICT or LIST.
    auto column = JaggedFeature().featureIds(ids).valueEncoding(
        DenseFeature().nullHandling(nullHandling));
    if (dict) {
      column.dictOutput();
    } else {
      column.listOutput();
    }
    const auto meta = column.build();
    const auto result = encode(vector, &meta);

    // Each feature against a flat, loaded copy of the input.
    const auto input = velox::BaseVector::copy(*vector, pool());
    for (int f = 0; f < numFeatures; ++f) {
      const auto& feature = dict
          ? as<const DictTensor<int64_t>>(result.get())->get(ids[f])
          : as<const ListTensor>(result.get())->at(f);
      expectJaggedMatchesInput(
          elementType,
          *input,
          f,
          nullHandling,
          *as<const JaggedTensor>(feature.get()));
      if (::testing::Test::HasFatalFailure()) {
        return;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Weighted string-keyed jagged encoding:
//   MAP<INTEGER|BIGINT, MAP<VARCHAR, T>> / ROW<MAP<VARCHAR, T>...> /
//   MAP<VARCHAR, T> -> JaggedTensor(ListTensor({GenericNonTensor,
//   DenseTensor}))
// ---------------------------------------------------------------------------

TEST_F(EncoderFuzzerTest, jaggedWeightedStringMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    const velox::TypePtr outerKeyType =
        randBool() ? velox::TypePtr{velox::INTEGER()} : velox::BIGINT();
    const auto weightType = randPrimitiveType();
    const auto batchSize = randBatchSize();
    const bool useLengths = randBool();

    const auto outerMapType =
        velox::MAP(outerKeyType, velox::MAP(velox::VARCHAR(), weightType));
    const auto vector = fuzzer.fuzz(outerMapType, batchSize);
    auto featureIds = extractRandomFeatureIds(vector, rng_);

    auto format = encoder::FeatureOutputFormat::DICT;
    if (featureIds.size() == 1 && randBool()) {
      format = encoder::FeatureOutputFormat::SINGLE;
    } else if (randBool()) {
      format = encoder::FeatureOutputFormat::LIST;
    }

    SCOPED_TRACE(
        fmt::format(
            "iteration={} outerKey={} weightType={} batchSize={} features={} "
            "format={} lengths={} seed={}",
            i,
            outerKeyType->toString(),
            weightType->toString(),
            batchSize,
            featureIds.size(),
            static_cast<int>(format),
            useLengths,
            seed_));

    auto builder = JaggedFeature()
                       .outputFormat(format)
                       .featureIds(featureIds)
                       .valueEncoding(WeightedStringFeature());
    if (useLengths) {
      builder.lengths();
    }
    const auto meta = builder.build();
    const auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
  }
}

TEST_F(EncoderFuzzerTest, jaggedWeightedStringRow) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    const auto numChildren = static_cast<int>(randInt(1, 4));
    const auto batchSize = randBatchSize();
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

    const auto rowType = velox::ROW(std::move(names), std::move(childTypes));
    const auto vector = fuzzer.fuzz(rowType, batchSize);

    auto format = encoder::FeatureOutputFormat::DICT;
    if (featureIds.size() == 1 && randBool()) {
      format = encoder::FeatureOutputFormat::SINGLE;
    } else if (randBool()) {
      format = encoder::FeatureOutputFormat::LIST;
    }

    SCOPED_TRACE(
        fmt::format(
            "iteration={} rowType={} batchSize={} features={} format={} "
            "lengths={} seed={}",
            i,
            rowType->toString(),
            batchSize,
            featureIds.size(),
            static_cast<int>(format),
            useLengths,
            seed_));

    auto builder = JaggedFeature()
                       .outputFormat(format)
                       .featureIds(featureIds)
                       .valueEncoding(WeightedStringFeature());
    if (useLengths) {
      builder.lengths();
    }
    const auto meta = builder.build();
    const auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
  }
}

TEST_F(EncoderFuzzerTest, jaggedWeightedStringSingleMap) {
  auto fuzzer = makeFuzzer();
  for (int i = 0; i < kIterations; ++i) {
    const auto weightType = randPrimitiveType();
    const auto batchSize = randBatchSize();
    const bool useLengths = randBool();

    const auto mapType = velox::MAP(velox::VARCHAR(), weightType);
    const auto vector = fuzzer.fuzz(mapType, batchSize);

    SCOPED_TRACE(
        fmt::format(
            "iteration={} weightType={} batchSize={} lengths={} seed={}",
            i,
            weightType->toString(),
            batchSize,
            useLengths,
            seed_));

    auto builder =
        JaggedFeature().singleOutput().valueEncoding(WeightedStringFeature());
    if (useLengths) {
      builder.lengths();
    }
    const auto meta = builder.build();
    const auto result = encode(vector, &meta);
    verifyBasicInvariants(vector, result, &meta);
  }
}

} // namespace
} // namespace facebook::a11
