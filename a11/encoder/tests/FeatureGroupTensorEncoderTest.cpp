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

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/encoder/FeatureGroupEncoder.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "a11/encoder/tests/VectorTestUtils.h"
#include "a11/fuzzer/TensorEquals.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11 {

class FeatureGroupTensorEncoderTest : public ::testing::Test,
                                      public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    // Poison fresh CPU allocations so a kernel that fails to write an
    // output position is caught here rather than reading a stale zero.
    test::installPoisoningAllocator();
    velox::memory::MemoryManager::testingSetInstance({});
  }

  encoder::ColumnMetadata featureGroupEventMetadata(
      const std::vector<int64_t>& featureIds,
      encoder::NullHandling nullHandling = encoder::NullHandling::ADD_MASK,
      encoder::BoundaryRepr boundaryRepr = encoder::BoundaryRepr::OFFSETS) {
    encoder::FeatureGroup featureGroup;
    for (auto id : featureIds) {
      featureGroup.addFeature(
          id,
          encoder::JaggedFeature()
              .boundaryRepr(boundaryRepr)
              .valueEncoding(
                  encoder::JaggedFeature().valueEncoding(
                      encoder::DenseFeature().nullHandling(nullHandling)))
              .build());
    }
    return featureGroup.build();
  }
};

// LENGTHS must reach EVERY level of a nested EVENT column, not just
// the outer one.  The inner buffer holds one entry per event rather than per
// row, so it is normally the larger of the two: leaving it as offsets silently
// costs the bigger half of the optimization while still producing correct
// output, which is exactly the kind of hole a values-only assertion cannot see.
TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventMapAsLengths) {
  // Same input as encodeFeatureGroupEventMap.
  auto flatValues = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8, 9});
  auto innerArray = makeArrayVector({0, 2, 3, 4, 5, 7}, flatValues);
  auto outerArray = makeArrayVector({0, 2, 3, 4}, innerArray);
  auto outerKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto vector = makeMapVector({0, 2}, outerKeys, outerArray);

  auto meta = featureGroupEventMetadata(
      {10, 20},
      encoder::NullHandling::ADD_MASK,
      encoder::BoundaryRepr::LENGTHS);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: row 0 has 2 events ([1,2] and [3]), row 1 has 1 event ([5]).
  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  EXPECT_EQ(outer10->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(outer10->boundaries().equal(at::tensor({2, 1}, at::kInt)));

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  EXPECT_EQ(inner10->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(inner10->boundaries().equal(at::tensor({2, 1, 1}, at::kInt)));

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_TRUE(values10->tensor().equal(at::tensor({1L, 2L, 3L, 5L})));

  // Feature 20: row 0 has 1 event ([4]), row 1 has 2 ([6,7] and [8,9]).
  auto outer20 = as<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(outer20, nullptr);
  EXPECT_EQ(outer20->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(outer20->boundaries().equal(at::tensor({1, 2}, at::kInt)));

  auto inner20 = as<const JaggedTensor>(outer20->values());
  ASSERT_NE(inner20, nullptr);
  EXPECT_EQ(inner20->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(inner20->boundaries().equal(at::tensor({1, 2, 2}, at::kInt)));

  auto values20 = as<const DenseMaskedTensor>(inner20->values());
  ASSERT_NE(values20, nullptr);
  EXPECT_TRUE(values20->tensor().equal(at::tensor({4L, 6L, 7L, 8L, 9L})));
}

// FEATURE GROUP EVENT MAP: MAP<K, ARRAY<ARRAY<T>>> →
// DictTensor(JaggedTensor(JaggedTensor(Dense*Tensor))...).

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventMap) {
  // MAP<int, ARRAY<ARRAY<int>>>
  // Row 0: {10: [[1, 2], [3]], 20: [[4]]}
  // Row 1: {10: [[5]],         20: [[6, 7], [8, 9]]}
  auto flatValues = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8, 9});
  // Inner arrays: [1,2], [3], [4], [5], [6,7], [8,9]
  auto innerArray = makeArrayVector({0, 2, 3, 4, 5, 7}, flatValues);
  // Outer arrays (events per map entry):
  //   entry 0 (feat 10, row 0): [[1,2], [3]]       → indices 0..1
  //   entry 1 (feat 20, row 0): [[4]]               → index 2
  //   entry 2 (feat 10, row 1): [[5]]               → index 3
  //   entry 3 (feat 20, row 1): [[6,7], [8,9]]      → indices 4..5
  auto outerArray = makeArrayVector({0, 2, 3, 4}, innerArray);

  auto outerKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto vector = makeMapVector({0, 2}, outerKeys, outerArray);

  auto meta = featureGroupEventMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10:
  //   Row 0: [[1,2], [3]] → 2 events
  //   Row 1: [[5]]        → 1 event
  EXPECT_EQ(dict->keyAt(0), 10);
  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  // Outer offsets: row 0 has 2 events, row 1 has 1 event.
  auto expectedOuterOffsets10 = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(outer10->offsets().equal(expectedOuterOffsets10));

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  // Inner offsets: event 0 has 2 elements, event 1 has 1, event 2 has 1.
  auto expectedInnerOffsets10 = at::tensor({0, 2, 3}, at::kInt);
  EXPECT_TRUE(inner10->offsets().equal(expectedInnerOffsets10));

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues10 = at::tensor({1L, 2L, 3L, 5L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues10));

  // Feature 20:
  //   Row 0: [[4]]          → 1 event
  //   Row 1: [[6,7], [8,9]] → 2 events
  EXPECT_EQ(dict->keyAt(1), 20);
  auto outer20 = as<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(outer20, nullptr);
  auto expectedOuterOffsets20 = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(outer20->offsets().equal(expectedOuterOffsets20));

  auto inner20 = as<const JaggedTensor>(outer20->values());
  ASSERT_NE(inner20, nullptr);
  auto expectedInnerOffsets20 = at::tensor({0, 1, 3}, at::kInt);
  EXPECT_TRUE(inner20->offsets().equal(expectedInnerOffsets20));

  auto values20 = as<const DenseMaskedTensor>(inner20->values());
  ASSERT_NE(values20, nullptr);
  auto expectedValues20 = at::tensor({4L, 6L, 7L, 8L, 9L});
  EXPECT_TRUE(values20->tensor().equal(expectedValues20));
}

TEST_F(FeatureGroupTensorEncoderTest, rejectsWeightedInnerEncoding) {
  // A feature group element whose innermost dense is WEIGHTED is not supported.
  // The ROW path says so with A11_NYI; without a matching guard here the MAP
  // payload reached toScalarType and surfaced as a bare "Unsupported Velox
  // TypeKind: 31" from three frames down, naming neither the feature nor the
  // reason.
  auto maps = makeMapVector<int64_t, float>(
      {{{1, 0.5f}, {2, 0.3f}}, {{3, 0.7f}}, {{4, 0.9f}}});
  auto innerArray = makeArrayVector({0, 2}, maps);
  auto outerArray = makeArrayVector({0}, innerArray);
  auto outerKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, outerKeys, outerArray);

  encoder::FeatureGroup featureGroup;
  featureGroup.addFeature(
      10,
      encoder::JaggedFeature()
          .valueEncoding(
              encoder::JaggedFeature().valueEncoding(
                  encoder::DenseFeature().weighted().skipNulls()))
          .build());
  auto meta = featureGroup.build();

  try {
    encode(vector, &meta);
    ADD_FAILURE() << "expected WEIGHTED inner encoding to be rejected";
  } catch (const ErrorNotImplemented& error) {
    // "WEIGHTED inner dense encoding" alone would also match JaggedEncoder's
    // own NYI for this feature type, so match the part unique to this guard.
    EXPECT_NE(
        std::string(error.what())
            .find("WEIGHTED inner dense encoding in a feature group element"),
        std::string::npos)
        << "message was: " << error.what();
  } catch (const std::exception& error) {
    ADD_FAILURE() << "expected ErrorNotImplemented, got: " << error.what();
  }
}

TEST_F(FeatureGroupTensorEncoderTest, rejectsNonJaggedElementOverMap) {
  // A bare Dense element describes one dense value per row, which MAP input
  // cannot produce yet; it must not be read as Jagged(Dense) instead.
  auto innerMap = makeMapVector<int32_t, float>({{{10, 1.0f}}});
  auto vector = makeMapVector(
      {0}, makeFlatVector<int64_t>({10}), makeArrayVector({0}, innerMap));

  encoder::FeatureGroup featureGroup;
  featureGroup.addFeature(
      10, encoder::DenseFeature().featureIds({10}).combinedOutput().build());
  auto meta = featureGroup.build();

  try {
    encode(vector, &meta);
    ADD_FAILURE() << "expected a non-jagged element to be rejected";
  } catch (const ErrorNotImplemented& error) {
    EXPECT_NE(
        std::string(error.what()).find("non-jagged feature group element 10"),
        std::string::npos)
        << "message was: " << error.what();
  } catch (const std::exception& error) {
    ADD_FAILURE() << "expected ErrorNotImplemented, got: " << error.what();
  }
}

TEST_F(
    FeatureGroupTensorEncoderTest,
    encodeFeatureGroupEventMapMissingFeature) {
  // Feature 99 not present in any row → empty nested JaggedTensor.
  auto flatValues = makeFlatVector<int64_t>({1, 2});
  auto innerArray = makeArrayVector({0}, flatValues);
  auto outerArray = makeArrayVector({0}, innerArray);

  auto outerKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, outerKeys, outerArray);

  auto meta = featureGroupEventMetadata({10, 99});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10 has data.
  EXPECT_EQ(dict->keyAt(0), 10);
  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  EXPECT_EQ(outer10->offsets().size(0), 1);

  // Feature 99: absent but offsets has one entry per batch row.
  EXPECT_EQ(dict->keyAt(1), 99);
  auto outer99 = as<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(outer99, nullptr);
  auto expectedOuterOffsets99 = at::tensor({0}, at::kInt);
  EXPECT_TRUE(outer99->offsets().equal(expectedOuterOffsets99));
  auto inner99 = as<const JaggedTensor>(outer99->values());
  ASSERT_NE(inner99, nullptr);
  EXPECT_EQ(inner99->offsets().size(0), 0);
}

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventMapSkipNulls) {
  // Inner array elements with nulls and SKIP null handling.
  // Row 0: {10: [[1, null, 3]]}
  auto flatValues = makeNullableFlatVector<int64_t>({1, std::nullopt, 3});
  auto innerArray = makeArrayVector({0}, flatValues);
  auto outerArray = makeArrayVector({0}, innerArray);

  auto outerKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, outerKeys, outerArray);

  auto meta = featureGroupEventMetadata({10}, encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);

  // Null element skipped: only values 1 and 3 survive.
  auto values10 = as<const DenseTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues = at::tensor({1L, 3L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
}

TEST_F(
    FeatureGroupTensorEncoderTest,
    encodeFeatureGroupEventMapEmptyInnerArrays) {
  // Row 0: {10: [[], [1, 2]]} — first event is empty.
  auto flatValues = makeFlatVector<int64_t>({1, 2});
  auto innerArray = makeArrayVector({0, 0}, flatValues); // [], [1,2]
  auto outerArray = makeArrayVector({0}, innerArray); // [[], [1,2]]

  auto outerKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, outerKeys, outerArray);

  auto meta = featureGroupEventMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  // 1 row with 2 events.
  auto expectedOuterOffsets = at::tensor({0}, at::kInt);
  EXPECT_TRUE(outer10->offsets().equal(expectedOuterOffsets));

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  // Event 0: 0 elements, event 1: 2 elements.
  auto expectedInnerOffsets = at::tensor({0, 0}, at::kInt);
  EXPECT_TRUE(inner10->offsets().equal(expectedInnerOffsets));

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues = at::tensor({1L, 2L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
}

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventMapNullRow) {
  // Row 0: {10: [[1, 2]]}
  // Row 1: null
  // Row 2: {10: [[3]]}
  auto flatValues = makeFlatVector<int64_t>({1, 2, 3});
  auto innerArray = makeArrayVector({0, 2}, flatValues);
  auto outerArray = makeArrayVector({0, 1}, innerArray);

  auto outerKeys = makeFlatVector<int64_t>({10, 10});
  auto mapOffsets = velox::allocateOffsets(3, pool());
  auto mapSizes = velox::allocateSizes(3, pool());
  auto* rawOffsets = mapOffsets->asMutable<velox::vector_size_t>();
  auto* rawSizes = mapSizes->asMutable<velox::vector_size_t>();
  // Row 0: offset 0, size 1. Row 1: null. Row 2: offset 1, size 1.
  rawOffsets[0] = 0;
  rawSizes[0] = 1;
  rawOffsets[1] = 0;
  rawSizes[1] = 0;
  rawOffsets[2] = 1;
  rawSizes[2] = 1;

  auto nulls = velox::allocateNulls(3, pool());
  auto* rawNulls = nulls->asMutable<uint64_t>();
  velox::bits::setBit(rawNulls, 0, true); // valid
  velox::bits::setBit(rawNulls, 1, false); // null
  velox::bits::setBit(rawNulls, 2, true); // valid

  auto vector = std::make_shared<velox::MapVector>(
      pool(),
      velox::MAP(velox::BIGINT(), outerArray->type()),
      std::move(nulls),
      3,
      std::move(mapOffsets),
      std::move(mapSizes),
      outerKeys,
      outerArray);

  auto meta = featureGroupEventMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  // Feature 10: rows 0 and 2 matched (row 1 is null).
  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  // 3 batch rows: row 0 has 1 event, row 1 is null (0 events), row 2 has 1.
  auto expectedOuterOffsets = at::tensor({0, 1, 1}, at::kInt);
  EXPECT_TRUE(outer10->offsets().equal(expectedOuterOffsets));

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  auto expectedInnerOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(inner10->offsets().equal(expectedInnerOffsets));

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues = at::tensor({1L, 2L, 3L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
}

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventMapNonContiguous) {
  // Feature 10 present in rows 0 and 2 but not row 1.
  // Row 0: {10: [[1]]}
  // Row 1: {20: [[2]]}
  // Row 2: {10: [[3, 4]]}
  auto flatValues = makeFlatVector<int64_t>({1, 2, 3, 4});
  auto innerArray = makeArrayVector({0, 1, 2}, flatValues);
  auto outerArray = makeArrayVector({0, 1, 2}, innerArray);

  auto outerKeys = makeFlatVector<int64_t>({10, 20, 10});
  auto vector = makeMapVector({0, 1, 2}, outerKeys, outerArray);

  auto meta = featureGroupEventMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: rows 0 and 2. Row 1 absent (0 events).
  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  auto expectedOuterOffsets10 = at::tensor({0, 1, 1}, at::kInt);
  EXPECT_TRUE(outer10->offsets().equal(expectedOuterOffsets10));

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  auto expectedInnerOffsets10 = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(inner10->offsets().equal(expectedInnerOffsets10));

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues10 = at::tensor({1L, 3L, 4L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues10));

  // Feature 20: only in row 1. Rows 0 and 2 absent (0 events).
  auto outer20 = as<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(outer20, nullptr);
  auto expectedOuterOffsets20 = at::tensor({0, 0, 1}, at::kInt);
  EXPECT_TRUE(outer20->offsets().equal(expectedOuterOffsets20));

  auto inner20 = as<const JaggedTensor>(outer20->values());
  ASSERT_NE(inner20, nullptr);
  auto expectedInnerOffsets20 = at::tensor({0}, at::kInt);
  EXPECT_TRUE(inner20->offsets().equal(expectedInnerOffsets20));

  auto values20 = as<const DenseMaskedTensor>(inner20->values());
  ASSERT_NE(values20, nullptr);
  auto expectedValues20 = at::tensor({2L});
  EXPECT_TRUE(values20->tensor().equal(expectedValues20));
}

TEST_F(
    FeatureGroupTensorEncoderTest,
    encodeFeatureGroupEventMapEmptyOuterArray) {
  // Row 0: {10: []} — feature present but with zero events.
  // Build an empty ARRAY<ARRAY<BIGINT>>: 0 inner arrays, 1 outer row of size 0.
  auto flatValues = makeFlatVector<int64_t>({});
  // innerArray has 0 rows (no events exist).
  auto innerArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      0,
      velox::allocateOffsets(0, pool()),
      velox::allocateSizes(0, pool()),
      flatValues);

  // outerArray has 1 row of size 0 (no events).
  auto outerArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(innerArray->type()),
      nullptr,
      1,
      velox::allocateOffsets(1, pool()),
      velox::allocateSizes(1, pool()),
      innerArray);

  auto outerKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, outerKeys, outerArray);

  auto meta = featureGroupEventMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  // 1 row with 0 events.
  auto expectedOuterOffsets = at::tensor({0}, at::kInt);
  EXPECT_TRUE(outer10->offsets().equal(expectedOuterOffsets));

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  // No events → no inner offsets.
  EXPECT_EQ(inner10->offsets().size(0), 0);

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_EQ(values10->tensor().size(0), 0);
}

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventMapNullsAddMask) {
  // Inner array elements with nulls and ADD_MASK handling (default).
  // Row 0: {10: [[1, null, 3]]}
  auto flatValues = makeNullableFlatVector<int64_t>({1, std::nullopt, 3});
  auto innerArray = makeArrayVector({0}, flatValues);
  auto outerArray = makeArrayVector({0}, innerArray);

  auto outerKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, outerKeys, outerArray);

  auto meta = featureGroupEventMetadata({10}, encoder::NullHandling::ADD_MASK);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  // All 3 elements kept (null is zeroed, not skipped).
  auto expectedInnerOffsets = at::tensor({0}, at::kInt);
  EXPECT_TRUE(inner10->offsets().equal(expectedInnerOffsets));

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues = at::tensor({1L, 0L, 3L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
  ASSERT_EQ(values10->mask().size(0), 3);
  EXPECT_TRUE(values10->mask()[0].item<bool>());
  EXPECT_FALSE(values10->mask()[1].item<bool>());
  EXPECT_TRUE(values10->mask()[2].item<bool>());
}

// FEATURE GROUP EVENT ROW: ROW<ARRAY<ARRAY<T>>, ...> →
// DictTensor(JaggedTensor(JaggedTensor(Dense*Tensor))...).
// Child names are integer feature IDs.

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventRow) {
  // ROW with children "10" and "20", each ARRAY<ARRAY<int64>>.
  // Row 0: {10: [[1, 2], [3]], 20: [[4]]}
  // Row 1: {10: [[5]],         20: [[6, 7], [8, 9]]}
  auto flatValues = makeFlatVector<int64_t>({1, 2, 3, 5, 4, 6, 7, 8, 9});
  // Child "10": inner arrays [1,2], [3], [5]
  auto innerArray10 = makeArrayVector({0, 2, 3}, flatValues->slice(0, 4));
  // Outer array for child "10": row 0 has 2 events, row 1 has 1
  auto outerArray10 = makeArrayVector({0, 2}, innerArray10);

  // Child "20": inner arrays [4], [6,7], [8,9]
  auto innerArray20 = makeArrayVector({0, 1, 3}, flatValues->slice(4, 5));
  // Outer array for child "20": row 0 has 1 event, row 1 has 2
  auto outerArray20 = makeArrayVector({0, 1}, innerArray20);

  auto vector = makeRowVector({"10", "20"}, {outerArray10, outerArray20});

  auto meta = featureGroupEventMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10:
  //   Row 0: [[1,2], [3]] → 2 events
  //   Row 1: [[5]]        → 1 event
  EXPECT_EQ(dict->keyAt(0), 10);
  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  auto expectedOuterOffsets10 = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(outer10->offsets().equal(expectedOuterOffsets10));

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  auto expectedInnerOffsets10 = at::tensor({0, 2, 3}, at::kInt);
  EXPECT_TRUE(inner10->offsets().equal(expectedInnerOffsets10));

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues10 = at::tensor({1L, 2L, 3L, 5L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues10));

  // Feature 20:
  //   Row 0: [[4]]          → 1 event
  //   Row 1: [[6,7], [8,9]] → 2 events
  EXPECT_EQ(dict->keyAt(1), 20);
  auto outer20 = as<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(outer20, nullptr);
  auto expectedOuterOffsets20 = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(outer20->offsets().equal(expectedOuterOffsets20));

  auto inner20 = as<const JaggedTensor>(outer20->values());
  ASSERT_NE(inner20, nullptr);
  auto expectedInnerOffsets20 = at::tensor({0, 1, 3}, at::kInt);
  EXPECT_TRUE(inner20->offsets().equal(expectedInnerOffsets20));

  auto values20 = as<const DenseMaskedTensor>(inner20->values());
  ASSERT_NE(values20, nullptr);
  auto expectedValues20 = at::tensor({4L, 6L, 7L, 8L, 9L});
  EXPECT_TRUE(values20->tensor().equal(expectedValues20));
}

TEST_F(
    FeatureGroupTensorEncoderTest,
    encodeFeatureGroupEventRowMissingFeature) {
  // ROW has child "10" but metadata also asks for feature 99.
  // Row 0: {10: [[1, 2]]}
  auto flatValues = makeFlatVector<int64_t>({1, 2});
  auto innerArray = makeArrayVector({0}, flatValues);
  auto outerArray = makeArrayVector({0}, innerArray);

  auto vector = makeRowVector({"10"}, {outerArray});

  auto meta = featureGroupEventMetadata({10, 99});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10 has data.
  EXPECT_EQ(dict->keyAt(0), 10);
  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  EXPECT_EQ(outer10->offsets().size(0), 1); // 1 batch row

  // Feature 99: absent — an empty nested JaggedTensor, of the inner element
  // type of feature 10, the first requested EVENT child.
  EXPECT_EQ(dict->keyAt(1), 99);
  auto outer99 = as<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(outer99, nullptr);
  // 1 batch row, all zeros.
  auto expectedOuterOffsets99 = at::tensor({0}, at::kInt);
  EXPECT_TRUE(outer99->offsets().equal(expectedOuterOffsets99));
  auto inner99 = as<const JaggedTensor>(outer99->values());
  ASSERT_NE(inner99, nullptr);
  EXPECT_EQ(inner99->offsets().size(0), 0); // no events at all
  const auto values99 = as<const DenseMaskedTensor>(inner99->values());
  ASSERT_NE(values99, nullptr);
  EXPECT_EQ(values99->tensor().scalar_type(), at::kLong);
}

TEST_F(
    FeatureGroupTensorEncoderTest,
    encodeFeatureGroupEventRowEmptyWindowPreservesValueType) {
  auto flatValues = makeFlatVector<float>({1.5});
  auto innerArray = makeArrayVector({0}, flatValues);
  auto outerArray = makeArrayVector({0}, innerArray);
  auto vector = makeRowVector({"10"}, {outerArray});
  auto meta = featureGroupEventMetadata({10}, encoder::NullHandling::NO_MASK);

  auto result = encode(vector, &meta, /*inputOffset=*/0, /*inputLength=*/0);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_NE(dict, nullptr);
  EXPECT_EQ(dict->batchSize(), 0);
  const auto* outer = as<const JaggedTensor>(dict->get(10).get());
  const auto* inner = as<const JaggedTensor>(outer->values().get());
  const auto* values = as<const DenseTensor>(inner->values().get());
  EXPECT_EQ(values->tensor().scalar_type(), at::kFloat);
}

TEST_F(
    FeatureGroupTensorEncoderTest,
    encodeFeatureGroupEventRowEmptyFeatureSetPreservesBatchSize) {
  auto flatValues = makeFlatVector<int64_t>({1, 2});
  auto innerArray = makeArrayVector({0, 1}, flatValues);
  auto outerArray = makeArrayVector({0, 1}, innerArray);
  auto vector = makeRowVector({"10"}, {outerArray});
  auto meta = encoder::FeatureGroup().build();

  const auto result = encode(vector, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_NE(dict, nullptr);
  EXPECT_EQ(dict->size(), 0);
  EXPECT_EQ(dict->batchSize(), 2);
}

TEST_F(
    FeatureGroupTensorEncoderTest,
    encodeFeatureGroupEventRowEmptyInnerArrays) {
  // Row 0: {10: [[], [1]]}  — first event has no elements.
  auto flatValues = makeFlatVector<int64_t>({1});
  auto innerArray = makeArrayVector({0, 0}, flatValues);
  auto outerArray = makeArrayVector({0}, innerArray);

  auto vector = makeRowVector({"10"}, {outerArray});

  auto meta = featureGroupEventMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  // 1 row with 2 events.
  auto expectedOuterOffsets = at::tensor({0}, at::kInt);
  EXPECT_TRUE(outer10->offsets().equal(expectedOuterOffsets));

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  // Event 0 has 0 elements, event 1 has 1 element.
  auto expectedInnerOffsets = at::tensor({0, 0}, at::kInt);
  EXPECT_TRUE(inner10->offsets().equal(expectedInnerOffsets));

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues = at::tensor({1L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
}

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventRowNullsAddMask) {
  // Row 0: {10: [[1, null, 3]]}
  auto flatValues = makeNullableFlatVector<int64_t>({1, std::nullopt, 3});
  auto innerArray = makeArrayVector({0}, flatValues);
  auto outerArray = makeArrayVector({0}, innerArray);

  auto vector = makeRowVector({"10"}, {outerArray});

  auto meta = featureGroupEventMetadata({10}, encoder::NullHandling::ADD_MASK);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);

  auto values10 = as<const DenseMaskedTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues = at::tensor({1L, 0L, 3L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
  ASSERT_EQ(values10->mask().size(0), 3);
  EXPECT_TRUE(values10->mask()[0].item<bool>());
  EXPECT_FALSE(values10->mask()[1].item<bool>());
  EXPECT_TRUE(values10->mask()[2].item<bool>());
}

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventRowSkipNulls) {
  // Row 0: {10: [[1, null, 3]]}
  auto flatValues = makeNullableFlatVector<int64_t>({1, std::nullopt, 3});
  auto innerArray = makeArrayVector({0}, flatValues);
  auto outerArray = makeArrayVector({0}, innerArray);

  auto vector = makeRowVector({"10"}, {outerArray});

  auto meta = featureGroupEventMetadata({10}, encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);

  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);

  auto values10 = as<const DenseTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  // Null element skipped, only 2 values remain.
  auto expectedValues = at::tensor({1L, 3L});
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
}

// Production shape: SKIP nullHandling over a ROW feature group whose leaf
// elements carry an all-valid null buffer (mayHaveNulls flagged, zero nulls).
// This is exactly the event_based_features regime that the clean+contiguous
// fast path in encodeJaggedArray targets (reached via encodeInnerJaggedValues).
// With two features, feature "20"'s inner elements start past offset 0, so the
// fast path's firstOffset normalization is exercised. Output must be
// byte-identical to the non-flagged encodeFeatureGroupEventRow case.
TEST_F(
    FeatureGroupTensorEncoderTest,
    encodeFeatureGroupEventRowSkipFlaggedClean) {
  // Row 0: {10: [[1, 2], [3]], 20: [[4]]}
  // Row 1: {10: [[5]],         20: [[6, 7], [8, 9]]}
  auto flatValues10 = makeFlatVector<int64_t>({1, 2, 3, 5});
  auto innerArray10 = makeArrayVector({0, 2, 3}, flatValues10);
  auto outerArray10 = makeArrayVector({0, 2}, innerArray10);

  auto flatValues20 = makeFlatVector<int64_t>({4, 6, 7, 8, 9});
  auto innerArray20 = makeArrayVector({0, 1, 3}, flatValues20);
  auto outerArray20 = makeArrayVector({0, 1}, innerArray20);

  auto vector = makeRowVector({"10", "20"}, {outerArray10, outerArray20});
  flagLeafElementsAllValid(vector);
  ASSERT_TRUE(innerArray10->elements()->mayHaveNulls());
  ASSERT_TRUE(innerArray20->elements()->mayHaveNulls());

  auto meta = featureGroupEventMetadata({10, 20}, encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: values [1,2,3,5], inner offsets [0,2,3], outer offsets [0,2].
  EXPECT_EQ(dict->keyAt(0), 10);
  auto outer10 = as<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(outer10, nullptr);
  EXPECT_TRUE(outer10->offsets().equal(at::tensor({0, 2}, at::kInt)));
  auto inner10 = as<const JaggedTensor>(outer10->values());
  ASSERT_NE(inner10, nullptr);
  EXPECT_TRUE(inner10->offsets().equal(at::tensor({0, 2, 3}, at::kInt)));
  auto values10 = as<const DenseTensor>(inner10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_TRUE(values10->tensor().equal(at::tensor({1L, 2L, 3L, 5L})));

  // Feature 20: values [4,6,7,8,9], inner offsets [0,1,3], outer offsets [0,1].
  EXPECT_EQ(dict->keyAt(1), 20);
  auto outer20 = as<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(outer20, nullptr);
  EXPECT_TRUE(outer20->offsets().equal(at::tensor({0, 1}, at::kInt)));
  auto inner20 = as<const JaggedTensor>(outer20->values());
  ASSERT_NE(inner20, nullptr);
  EXPECT_TRUE(inner20->offsets().equal(at::tensor({0, 1, 3}, at::kInt)));
  auto values20 = as<const DenseTensor>(inner20->values());
  ASSERT_NE(values20, nullptr);
  EXPECT_TRUE(values20->tensor().equal(at::tensor({4L, 6L, 7L, 8L, 9L})));
}

// FEATURE GROUP EVENT ROW vs MAP equivalence: verify that encoding equivalent
// ROW and MAP inputs with the same metadata produces identical output.

TEST_F(FeatureGroupTensorEncoderTest, encodeFeatureGroupEventRowMatchesMap) {
  // Build equivalent ROW and MAP representations of the same data:
  // Row 0: {10: [[1, 2], [3]], 20: [[4]]}
  // Row 1: {10: [[5]],         20: [[6, 7], [8, 9]]}

  // --- MAP version ---
  auto mapFlatValues = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8, 9});
  auto mapInnerArray = makeArrayVector({0, 2, 3, 4, 5, 7}, mapFlatValues);
  auto mapOuterArray = makeArrayVector({0, 2, 3, 4}, mapInnerArray);
  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto mapVector = makeMapVector({0, 2}, mapKeys, mapOuterArray);

  // --- ROW version ---
  // Child "10": rows [[1,2],[3]] and [[5]].
  auto flatValues10 = makeFlatVector<int64_t>({1, 2, 3, 5});
  auto innerArray10 = makeArrayVector({0, 2, 3}, flatValues10);
  auto outerArray10 = makeArrayVector({0, 2}, innerArray10);

  // Child "20": rows [[4]] and [[6,7],[8,9]].
  auto flatValues20 = makeFlatVector<int64_t>({4, 6, 7, 8, 9});
  auto innerArray20 = makeArrayVector({0, 1, 3}, flatValues20);
  auto outerArray20 = makeArrayVector({0, 1}, innerArray20);

  auto rowVector = makeRowVector({"10", "20"}, {outerArray10, outerArray20});

  auto meta = featureGroupEventMetadata({10, 20});

  auto mapResult = encode(mapVector, &meta);
  auto rowResult = encode(rowVector, &meta);

  ASSERT_TRUE(tensorEquals(mapResult, rowResult))
      << tensorDiff(mapResult, rowResult);
}

// The rows several input ranges cover take consecutive output rows, the same as
// encoding a vector of just those rows. A null row keeps its output row, empty.
TEST_F(FeatureGroupTensorEncoderTest, featureGroupRowOverSeveralRanges) {
  auto events = makeArrayVector(
      {0, 1, 2, 3}, makeArrayVector<int64_t>({{1, 2}, {3}, {4, 5, 6}, {7}}));
  auto denseEvents = makeArrayVector(
      {0, 1, 2, 3},
      makeMapVector<int32_t, float>(
          {{{20, 1.0f}}, {{20, 2.0f}}, {{20, 3.0f}}, {{20, 4.0f}}}));
  auto vector = makeRowVector({"10", "20"}, {events, denseEvents});
  vector->setNull(2, true);

  // Rows 0, 2 and 3, as two ranges. Row 2 is null, so compacting it away would
  // move row 3 up a row.
  const std::vector<detail::VectorRange> ranges{{0, 1}, {2, 2}};
  auto selected = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({0, 2, 3}), 3, vector);

  auto eventElement = [] {
    return encoder::JaggedFeature()
        .valueEncoding(
            encoder::JaggedFeature().valueEncoding(encoder::DenseFeature()))
        .build();
  };
  auto expectMatchesSelected = [&](const encoder::ColumnMetadata& meta) {
    const auto expected = encode(selected, &meta);
    const auto actual = detail::encodeFeatureGroup(
        vector,
        *meta.encoding()->group(),
        detail::RowRangesView::implicitOutputRows(ranges));
    EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
  };

  // EVENT only: the single-range reference streams through the planner, while
  // several ranges take the general path.
  expectMatchesSelected(
      encoder::FeatureGroup().addFeature(10, eventElement()).build());

  // EVENT, dense and a declared-but-absent feature: every ROW sub-path.
  expectMatchesSelected(
      encoder::FeatureGroup()
          .addFeature(10, eventElement())
          .addFeature(
              20,
              encoder::JaggedFeature()
                  .featureIds({20})
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature())
                  .build())
          .addFeature(99, eventElement())
          .build());
}

TEST_F(FeatureGroupTensorEncoderTest, featureGroupDenseRowMatchesMap) {
  // The same data as ROW and as MAP, with null values in both features:
  // Row 0: {10: [{10: 1, 20: 2}, {10: null}], 20: [{20: 3}]}
  // Row 1: {10: [{20: 4}],                    20: [{10: 5, 20: 6}, {30: 7}]}
  auto mapInnerMaps = makeNullableMapVector<int32_t, float>({
      {{{10, 1.0f}, {20, 2.0f}}},
      {{{10, std::nullopt}}},
      {{{20, 3.0f}}},
      {{{20, 4.0f}}},
      {{{10, 5.0f}, {20, 6.0f}}},
      {{{30, 7.0f}}},
  });
  auto mapVector = makeMapVector(
      {0, 2},
      makeFlatVector<int64_t>({10, 20, 10, 20}),
      makeArrayVector({0, 2, 3, 4}, mapInnerMaps));

  auto innerMaps10 = makeNullableMapVector<int32_t, float>({
      {{{10, 1.0f}, {20, 2.0f}}},
      {{{10, std::nullopt}}},
      {{{20, 4.0f}}},
  });
  auto innerMaps20 = makeNullableMapVector<int32_t, float>({
      {{{20, 3.0f}}},
      {{{10, 5.0f}, {20, 6.0f}}},
      {{{30, 7.0f}}},
  });
  auto rowVector = makeRowVector(
      {"10", "20"},
      {makeArrayVector({0, 2}, innerMaps10),
       makeArrayVector({0, 1}, innerMaps20)});

  encoder::FeatureGroup featureGroup;
  for (const int64_t id : {10, 20}) {
    featureGroup.addFeature(
        id,
        encoder::JaggedFeature()
            .featureIds({10, 20})
            .combinedOutput()
            .valueEncoding(encoder::DenseFeature())
            .build());
  }
  auto meta = featureGroup.build();

  auto mapResult = encode(mapVector, &meta);
  auto rowResult = encode(rowVector, &meta);

  ASSERT_TRUE(tensorEquals(mapResult, rowResult))
      << tensorDiff(mapResult, rowResult);
}

// Verifies that encoding a sub-range with non-zero inputOffset produces
// correct offsets (regression test for 0-based row index fix).
TEST_F(FeatureGroupTensorEncoderTest, featureGroupEventRowSubRange) {
  // 3 rows: row 0 has 1 event [10,20], row 1 has 2 events [30],[40,50],
  // row 2 has 1 event [60].
  auto flatValues = makeFlatVector<int64_t>({10, 20, 30, 40, 50, 60});
  auto innerArray = makeArrayVector({0, 2, 3, 5}, flatValues);
  auto outerArray = makeArrayVector({0, 1, 3}, innerArray);
  auto rowVector = makeRowVector({"10"}, {outerArray});

  auto meta = featureGroupEventMetadata({10});

  // Encode only row 2 (inputOffset=2, inputLength=1).
  auto result = encode(rowVector, &meta, 2, 1);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 1);

  const auto* outerJagged = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(outerJagged->batchSize(), 1);
  EXPECT_EQ(outerJagged->offsets()[0].item<int64_t>(), 0);

  // Row 2 has 1 event with 1 element [60].
  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());
  EXPECT_EQ(innerJagged->batchSize(), 1);

  // Encode rows 1-2 (inputOffset=1, inputLength=2).
  auto result12 = encode(rowVector, &meta, 1, 2);
  const auto* dict12 = as<const DictTensor<int64_t>>(result12.get());
  const auto* jagged12 = as<const JaggedTensor>(dict12->valueAt(0).get());
  EXPECT_EQ(jagged12->batchSize(), 2);
  // Row 1 has 2 events, row 2 has 1 event.
  EXPECT_EQ(jagged12->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged12->offsets()[1].item<int64_t>(), 2);
}

// Verifies that encoding a dictionary-wrapped RowVector produces correct
// results (regression test for decoded.index() mapping fix).
TEST_F(FeatureGroupTensorEncoderTest, featureGroupEventRowDictionaryWrapped) {
  // Base: 2 rows. Row 0 has 1 event [1,2], row 1 has 1 event [3,4,5].
  auto flatValues = makeFlatVector<int64_t>({1, 2, 3, 4, 5});
  auto innerArray = makeArrayVector({0, 2}, flatValues);
  auto outerArray = makeArrayVector({0, 1}, innerArray);
  auto baseRow = makeRowVector({"10"}, {outerArray});

  // Dictionary-wrap to 4 rows: [row1, row0, row1, row0].
  auto indices = makeIndices({1, 0, 1, 0});
  auto dictRow =
      velox::BaseVector::wrapInDictionary(nullptr, indices, 4, baseRow);

  auto meta = featureGroupEventMetadata({10});
  auto result = encode(dictRow, &meta);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  const auto* jagged = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(jagged->batchSize(), 4);

  // Outer offsets: each row has 1 event.
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 1);
  EXPECT_EQ(jagged->offsets()[2].item<int64_t>(), 2);
  EXPECT_EQ(jagged->offsets()[3].item<int64_t>(), 3);

  // Inner: row 0 (base 1) has 3 elements, row 1 (base 0) has 2 elements, etc.
  const auto* innerJagged = as<const JaggedTensor>(jagged->values().get());
  EXPECT_EQ(innerJagged->batchSize(), 4);
  EXPECT_EQ(innerJagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(innerJagged->offsets()[1].item<int64_t>(), 3);
  EXPECT_EQ(innerJagged->offsets()[2].item<int64_t>(), 5);
  EXPECT_EQ(innerJagged->offsets()[3].item<int64_t>(), 8);
}

// Verifies that null RowVector rows are skipped during feature group encoding
// (regression test: null rows have undefined child data, so accessing
// their children produced non-deterministic results).
// The bug requires dictionary/constant wrapping: the null row maps to
// a base row that has real events.  Without the fix, encode() processes
// those phantom events.  With flat vectors, the null row's child data
// is consistent between original and copy, so the bug isn't visible.
TEST_F(FeatureGroupTensorEncoderTest, featureGroupEventRowNullRows) {
  // Base: 2 rows.
  //   Row 0: [[1, 2]]     — 1 event, 2 elements
  //   Row 1: [[10], [20]] — 2 events (different event count from row 0)
  auto innerElems = makeFlatVector<int64_t>({1, 2, 10, 20});
  auto innerArrays = makeArrayVector({0, 2, 3}, innerElems);
  auto outerArrays = makeArrayVector({0, 1}, innerArrays);
  auto baseRow = makeRowVector({"10"}, {outerArrays});

  // Dictionary-wrap to 3 rows: [base0, NULL, base0].
  // Row 1 maps to base row 0 but is marked null.  Without the fix,
  // encode() maps row 1 to base row 0 and processes base row 0's
  // events — producing a phantom event for the null row.
  auto indices = makeIndices({0, 0, 0});
  auto nulls = velox::AlignedBuffer::allocate<bool>(3, pool(), true);
  velox::bits::setNull(nulls->asMutable<uint64_t>(), 1, true);
  auto dictRow =
      velox::BaseVector::wrapInDictionary(nulls, indices, 3, baseRow);

  auto meta = featureGroupEventMetadata({10}, encoder::NullHandling::SKIP);
  auto result = encode(dictRow, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 1);
  const auto* outer = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(outer->batchSize(), 3);
  // Row 0: 1 event, Row 1: null (0 events), Row 2: 1 event.
  // Total inner events = 2 (not 3 — null row must not contribute).
  EXPECT_EQ(outer->values()->batchSize(), 2);

  // encode(v) == encode(copy(v)).
  auto flatCopy = velox::BaseVector::copy(*dictRow, pool());
  auto encCopy = encode(flatCopy, &meta);
  ASSERT_TRUE(tensorEquals(result, encCopy))
      << "encode(v) != encode(copy(v)) with null rows: "
      << tensorDiff(result, encCopy);
}

// ===========================================================================
// Feature group dense ROW: ROW<ARRAY<MAP<int, scalar>>> →
// DictTensor(JaggedTensor(DenseMaskedTensor))
// ===========================================================================

TEST_F(FeatureGroupTensorEncoderTest, featureGroupDenseRowBasic) {
  auto innerMap = makeMapVector<int32_t, float>(
      {{{10, 1.0f}, {20, 2.0f}}, {{10, 3.0f}, {20, 4.0f}}});
  auto innerArray = makeArrayVector({0}, innerMap);
  auto vector = makeRowVector({"10"}, {innerArray});

  encoder::FeatureGroup featureGroup;
  featureGroup.addFeature(
      10,
      encoder::JaggedFeature()
          .featureIds({10, 20})
          .combinedOutput()
          .valueEncoding(encoder::DenseFeature())
          .build());
  auto meta = featureGroup.build();
  auto result = encode(vector, &meta);

  const auto* dict = as<const DictIntTensor>(result.get());
  ASSERT_EQ(dict->size(), 1);
  EXPECT_EQ(dict->keyAt(0), 10);

  const auto* jagged = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(jagged->offsets().size(0), 1);

  const auto* dense = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 4.0f);
}

// A dense element declares its outer level the way an EVENT element does, so it
// can ask for per-row lengths too.
TEST_F(FeatureGroupTensorEncoderTest, featureGroupDenseRowAsLengths) {
  // Row 0 holds two events, row 1 holds one.
  auto innerMap =
      makeMapVector<int32_t, float>({{{10, 1.0f}}, {{10, 2.0f}}, {{10, 3.0f}}});
  auto innerArray = makeArrayVector({0, 2}, innerMap);
  auto vector = makeRowVector({"10"}, {innerArray});

  encoder::FeatureGroup featureGroup;
  featureGroup.addFeature(
      10,
      encoder::JaggedFeature()
          .featureIds({10})
          .combinedOutput()
          .lengths()
          .valueEncoding(encoder::DenseFeature())
          .build());
  auto meta = featureGroup.build();
  auto result = encode(vector, &meta);

  const auto* dict = as<const DictIntTensor>(result.get());
  const auto* jagged = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(jagged->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(
      jagged->boundaries().to(at::kLong).equal(at::tensor({2, 1}, at::kLong)));
}

TEST_F(FeatureGroupTensorEncoderTest, featureGroupDenseRowMissingFeature) {
  auto innerMap = makeMapVector<int32_t, float>({{{10, 1.0f}}});
  auto innerArray = makeArrayVector({0}, innerMap);
  auto vector = makeRowVector({"10"}, {innerArray});

  encoder::FeatureGroup featureGroup;
  featureGroup.addFeature(
      10,
      encoder::JaggedFeature()
          .featureIds({10})
          .combinedOutput()
          .valueEncoding(encoder::DenseFeature())
          .build());
  featureGroup.addFeature(
      99,
      encoder::JaggedFeature()
          .featureIds({99})
          .combinedOutput()
          .valueEncoding(encoder::DenseFeature())
          .build());
  auto meta = featureGroup.build();
  auto result = encode(vector, &meta);

  const auto* dict = as<const DictIntTensor>(result.get());
  ASSERT_EQ(dict->size(), 2);

  const auto* jagged99 = as<const JaggedTensor>(dict->valueAt(1).get());
  const auto* dense99 = as<const DenseMaskedTensor>(jagged99->values().get());
  EXPECT_EQ(dense99->tensor().numel(), 0);
}

// ===========================================================================
// Feature group ROW, other elements: each child is encoded as its element's
// own metadata describes it, one output row per input row.
// ===========================================================================

TEST_F(FeatureGroupTensorEncoderTest, featureGroupRowNonEventElements) {
  // Row 1 is null, so every element reads it as absent.
  auto vector = makeRowVector(
      {"10", "20", "30"},
      {makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
       makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}}),
       makeArrayVector<int64_t>({{7, 8}, {9}, {10}})});
  vector->setNull(1, true);

  auto meta =
      encoder::FeatureGroup()
          .addFeature(10, encoder::DenseFeature().build())
          .addFeature(20, encoder::DenseFeature().embedding().noMask().build())
          .addFeature(
              30,
              encoder::JaggedFeature()
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build())
          .build();
  auto result = encode(vector, &meta);

  // Dense over a scalar is Dense[N], an embedding is Dense[N, D], and
  // Jagged(Dense) over ARRAY<T> is a plain jagged tensor.
  auto expected = std::make_shared<DictTensor<int64_t>>(
      std::vector<std::pair<int64_t, TensorPtr>>{
          {10,
           std::make_shared<DenseMaskedTensor>(
               at::tensor({1.0f, 0.0f, 3.0f}),
               at::tensor({1, 0, 1}).to(at::kBool),
               0)},
          {20,
           std::make_shared<DenseTensor>(
               at::tensor({1.0f, 2.0f, 0.0f, 0.0f, 5.0f, 6.0f}).view({3, 2}),
               0)},
          {30,
           std::make_shared<JaggedTensor>(
               std::make_shared<DenseTensor>(at::tensor({7L, 8L, 10L}), 0),
               at::tensor({0L, 2L, 2L}))}},
      3);
  EXPECT_TRUE(tensorEquals(expected, result)) << tensorDiff(expected, result);
}

// The streaming planner leaves these elements to encode() rather than
// rejecting their non-ARRAY children, so they mix with EVENT elements.
TEST_F(FeatureGroupTensorEncoderTest, featureGroupRowEventAndScalarElements) {
  auto vector = makeRowVector(
      {"10", "20"},
      {makeArrayVector(
           {0, 1}, makeArrayVector<int64_t>({{1, 2}, {3}, {4, 5, 6}})),
       makeFlatVector<float>({1.0f, 2.0f})});

  auto eventElement = encoder::JaggedFeature()
                          .valueEncoding(
                              encoder::JaggedFeature().valueEncoding(
                                  encoder::DenseFeature().noMask()))
                          .build();
  auto eventOnly = encoder::FeatureGroup().addFeature(10, eventElement).build();
  auto mixed = encoder::FeatureGroup()
                   .addFeature(10, eventElement)
                   .addFeature(20, encoder::DenseFeature().noMask().build())
                   .build();
  auto result = encode(vector, &mixed);

  // The EVENT entry matches the group of just that element, and the scalar one
  // holds the child's values.
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);
  const auto eventResult = encode(vector, &eventOnly);
  const auto* eventDict = as<const DictTensor<int64_t>>(eventResult.get());
  EXPECT_TRUE(tensorEquals(eventDict->valueAt(0), dict->valueAt(0)))
      << tensorDiff(eventDict->valueAt(0), dict->valueAt(0));
  const TensorPtr expectedScalar =
      std::make_shared<DenseTensor>(at::tensor({1.0f, 2.0f}), 0);
  EXPECT_TRUE(tensorEquals(expectedScalar, dict->valueAt(1)))
      << tensorDiff(expectedScalar, dict->valueAt(1));
}

// An element whose encoding cannot be inner values says which encoding it is,
// rather than reading as an unknown type.
TEST_F(
    FeatureGroupTensorEncoderTest,
    rejectsElementEncodingWithoutInnerValues) {
  auto vector = makeRowVector({"10"}, {makeFlatVector<float>({1.0f, 2.0f})});
  auto meta = encoder::FeatureGroup()
                  .addFeature(10, encoder::PassthroughFeature().build())
                  .build();

  try {
    encode(vector, &meta);
    ADD_FAILURE() << "expected a passthrough element to be rejected";
  } catch (const ErrorNotImplemented& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("passthrough valueEncoding as inner values"),
        std::string::npos)
        << "message was: " << error.what();
  } catch (const std::exception& error) {
    ADD_FAILURE() << "expected ErrorNotImplemented, got: " << error.what();
  }
}

TEST_F(FeatureGroupTensorEncoderTest, rejectsScalarElementOverArray) {
  auto vector =
      makeRowVector({"10"}, {makeArrayVector<float>({{1.0f}, {2.0f}})});
  auto meta = encoder::FeatureGroup()
                  .addFeature(10, encoder::DenseFeature().build())
                  .build();

  try {
    encode(vector, &meta);
    ADD_FAILURE() << "expected a scalar element over ARRAY to be rejected";
  } catch (const std::exception& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("Dense primitive encoding needs primitive values, got ARRAY"),
        std::string::npos)
        << "message was: " << error.what();
  }
}

// ===========================================================================
// Jagged feature group: ARRAY<ROW<...>> -> JaggedTensor(DictTensor), the
// array elements (each row's candidates) encoded as one feature group.
// ===========================================================================

namespace {

// A scalar, an embedding and an id list per candidate.
encoder::ColumnMetadata candidateGroupMetadata() {
  return encoder::JaggedFeature()
      .valueEncoding(
          encoder::FeatureGroup()
              .addFeature(10, encoder::DenseFeature().build())
              .addFeature(
                  20, encoder::DenseFeature().embedding().noMask().build())
              .addFeature(
                  30,
                  encoder::JaggedFeature()
                      .valueEncoding(encoder::DenseFeature().noMask())
                      .build()))
      .build();
}

} // namespace

TEST_F(FeatureGroupTensorEncoderTest, eventEmbeddingElementIsEachEventsRow) {
  // An EVENT element of EMBEDDING items absorbs the events' level, over a ROW
  // or a MAP: each event's inner array is one [D] row, as an EVENT SINGLE
  // column of the same events has it.
  auto events = makeArrayVector(
      {0, 2},
      makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f}, {5.0f, 6.0f}}));
  auto element = [] {
    return encoder::JaggedFeature()
        .valueEncoding(
            encoder::JaggedFeature().valueEncoding(
                encoder::DenseFeature().noMask().embedding()))
        .build();
  };
  auto single = element();
  const auto expected = encode(events, &single);
  auto group = encoder::FeatureGroup().addFeature(10, element()).build();

  auto overRow = encode(makeRowVector({"10"}, {events}), &group);
  EXPECT_TRUE(
      tensorEquals(expected, as<const DictIntTensor>(overRow.get())->get(10)))
      << tensorDiff(expected, as<const DictIntTensor>(overRow.get())->get(10));

  auto overMap = encode(
      makeMapVector({0, 1}, makeFlatVector<int64_t>({10, 10}), events), &group);
  EXPECT_TRUE(
      tensorEquals(expected, as<const DictIntTensor>(overMap.get())->get(10)))
      << tensorDiff(expected, as<const DictIntTensor>(overMap.get())->get(10));
}

TEST_F(FeatureGroupTensorEncoderTest, jaggedGroupOverCandidates) {
  // Rows hold 2, 0 and 3 candidates; candidate 3 is null.
  auto candidates = makeRowVector(
      {"10", "20", "30"},
      {makeFlatVector<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f}),
       makeArrayVector<float>(
           {{1.0f, 2.0f},
            {3.0f, 4.0f},
            {5.0f, 6.0f},
            {7.0f, 8.0f},
            {9.0f, 10.0f}}),
       makeArrayVector<int64_t>({{1}, {2, 3}, {}, {4}, {5, 6}})});
  candidates->setNull(3, true);
  auto vector = makeArrayVector({0, 2, 2}, candidates);

  auto meta = candidateGroupMetadata();
  auto result = encode(vector, &meta);

  // One boundaries tensor for every feature, and five candidate rows each; the
  // null candidate reads as absent: zero and masked, a zero row, an empty list.
  auto features = std::make_shared<DictTensor<int64_t>>(
      std::vector<std::pair<int64_t, TensorPtr>>{
          {10,
           std::make_shared<DenseMaskedTensor>(
               at::tensor({1.0f, 2.0f, 3.0f, 0.0f, 5.0f}),
               at::tensor({1, 1, 1, 0, 1}, at::kInt).to(at::kBool),
               0)},
          {20,
           std::make_shared<DenseTensor>(
               at::tensor({1.0f,
                           2.0f,
                           3.0f,
                           4.0f,
                           5.0f,
                           6.0f,
                           0.0f,
                           0.0f,
                           9.0f,
                           10.0f})
                   .view({5, 2}),
               0)},
          {30,
           std::make_shared<JaggedTensor>(
               std::make_shared<DenseTensor>(
                   at::tensor({1L, 2L, 3L, 5L, 6L}), 0),
               at::tensor({0L, 1L, 3L, 3L, 3L}))}},
      5);
  const TensorPtr expected =
      std::make_shared<JaggedTensor>(features, at::tensor({0L, 2L, 2L}));
  EXPECT_TRUE(tensorEquals(expected, result)) << tensorDiff(expected, result);
}

// The candidates of the surviving rows are encoded exactly as a ROW group over
// just those candidates would be; a null row contributes none.
TEST_F(FeatureGroupTensorEncoderTest, jaggedGroupMatchesGroupOverCandidates) {
  auto candidates = makeRowVector(
      {"10", "20", "30"},
      {makeNullableFlatVector<float>(
           {1.0f, std::nullopt, 3.0f, 4.0f, 5.0f, 6.0f}),
       makeArrayVector<float>(
           {{1.0f}, {2.0f, 3.0f}, {4.0f}, {5.0f, 6.0f}, {7.0f}, {8.0f, 9.0f}}),
       makeArrayVector<int64_t>({{1}, {}, {2, 3}, {4}, {5}, {6, 7}})});
  // Rows hold candidates [0, 2), [2, 3) and [3, 6); row 1 is null.
  auto vector = makeArrayVector({0, 2, 3}, candidates);
  vector->setNull(1, true);

  auto meta = candidateGroupMetadata();
  auto result = encode(vector, &meta);

  // Rows 0 and 2 survive: candidates 0, 1, 3, 4, 5.
  const auto* jagged = as<const JaggedTensor>(result.get());
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->boundaries().equal(at::tensor({0L, 2L, 2L})));

  auto survivors = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({0, 1, 3, 4, 5}), 5, candidates);
  encoder::ColumnMetadata groupMeta;
  groupMeta.encoding() = *meta.encoding()->jagged()->valueEncoding();
  const auto expected = encode(survivors, &groupMeta);
  EXPECT_TRUE(tensorEquals(expected, jagged->values()))
      << tensorDiff(expected, jagged->values());
}

TEST_F(FeatureGroupTensorEncoderTest, jaggedGroupAsLengths) {
  auto candidates =
      makeRowVector({"10"}, {makeFlatVector<float>({1.0f, 2.0f, 3.0f})});
  auto vector = makeArrayVector({0, 2, 2}, candidates);
  auto meta = encoder::JaggedFeature()
                  .lengths()
                  .valueEncoding(
                      encoder::FeatureGroup().addFeature(
                          10, encoder::DenseFeature().noMask().build()))
                  .build();

  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(jagged->boundaries().equal(at::tensor({2L, 0L, 1L})));
}

TEST_F(FeatureGroupTensorEncoderTest, jaggedGroupWithoutCandidates) {
  auto candidates =
      makeRowVector({"10"}, {makeFlatVector<float>(std::vector<float>{})});
  auto vector = makeArrayVector({0, 0}, candidates);
  auto meta = encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::FeatureGroup().addFeature(
                          10, encoder::DenseFeature().noMask().build()))
                  .build();

  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_TRUE(jagged->boundaries().equal(at::tensor({0L, 0L})));
  EXPECT_EQ(jagged->values()->batchSize(), 0);
}

TEST_F(FeatureGroupTensorEncoderTest, jaggedGroupRejectsOtherShapes) {
  auto candidates =
      makeRowVector({"10"}, {makeFlatVector<float>({1.0f, 2.0f})});
  auto group = [] {
    return encoder::FeatureGroup().addFeature(
        10, encoder::DenseFeature().noMask().build());
  };

  // The group names its own features, so only one jagged tensor comes out.
  auto combined =
      encoder::JaggedFeature().combinedOutput().valueEncoding(group()).build();
  EXPECT_THROW(
      encode(makeArrayVector({0, 1}, candidates), &combined),
      ErrorNotImplemented);

  // The rows' candidates come from an array.
  auto single = encoder::JaggedFeature().valueEncoding(group()).build();
  EXPECT_THROW(encode(candidates, &single), Error);
}

} // namespace facebook::a11
