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

#include "a11/encoder/ResolveTensorSchema.h"

#include <gtest/gtest.h>

#include "a11/Exceptions.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {
namespace {

// Examples of the schemas resolveTensorSchema() declares, each checked
// against what encode() emits for a sample of the column. The fuzzers check the
// same over generated inputs; these name the rules.
class ResolveTensorSchemaTest : public ::testing::Test,
                                public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
  }

  // `column`'s schema, which must exist and match encode() of `vector`.
  detail::TensorSchemaPtr expectSchema(
      const ColumnMetadata& column,
      const velox::VectorPtr& vector) {
    auto schema = detail::resolveTensorSchema(column, vector->type());
    auto encoded = encode(vector, &column);
    EXPECT_TRUE(schema->matches(*encoded))
        << schema->toString() << " vs " << encoded->toString();
    return schema;
  }
};

TEST_F(ResolveTensorSchemaTest, denseRowCombinedIsOneTensorOfEveryFeature) {
  auto row = makeRowVector(
      {"10", "20"},
      {makeFlatVector<float>({1, 2}), makeFlatVector<float>({3, 4})});
  auto schema =
      expectSchema(DenseFeature().combinedOutput().addMask().build(), row);
  EXPECT_EQ(schema->toString(), "DENSE_MASKED(Float[?, 2], batchDim=0)");
}

TEST_F(ResolveTensorSchemaTest, denseRowDictIsEachFeatureByItsId) {
  auto row = makeRowVector(
      {"10", "20"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({3, 4})});
  auto schema = expectSchema(
      DenseFeature().dictOutput().featureIds({20, 10}).build(), row);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({20: DENSE_MASKED(Long[?], batchDim=0), "
      "10: DENSE_MASKED(Long[?], batchDim=0)})");
}

TEST_F(
    ResolveTensorSchemaTest,
    denseEmbeddingMissingFeatureTakesTheAgreedType) {
  // Feature 99 is missing: it takes the type the ARRAY children agree on.
  auto row = makeRowVector({"10"}, {makeArrayVector<int32_t>({{1, 2}, {3}})});
  auto schema = expectSchema(
      DenseFeature().embedding().listOutput().featureIds({10, 99}).build(),
      row);
  EXPECT_EQ(
      schema->toString(),
      "LIST({DENSE_MASKED(Int[?, ?], batchDim=0), "
      "DENSE_MASKED(Int[?, ?], batchDim=0)})");
}

TEST_F(ResolveTensorSchemaTest, denseEmbeddingArrayIsItsOneFeature) {
  auto arrays = makeArrayVector<int64_t>({{1, 2, 3}, {4}});
  auto schema =
      expectSchema(DenseFeature().embedding().noMask().build(), arrays);
  EXPECT_EQ(schema->toString(), "DENSE(Long[?, ?], batchDim=0)");

  // An ARRAY column is one feature, so it has no LIST of them.
  EXPECT_EQ(
      detail::tryResolveTensorSchema(
          DenseFeature().embedding().listOutput().build(), arrays->type()),
      nullptr);
}

TEST_F(ResolveTensorSchemaTest, jaggedArrayIsBareWhateverItsFormat) {
  auto arrays = makeArrayVector<int64_t>({{1, 2}, {3}});
  auto schema = expectSchema(
      JaggedFeature()
          .dictOutput()
          .featureIds({7})
          .valueEncoding(DenseFeature().skipNulls())
          .build(),
      arrays);
  EXPECT_EQ(
      schema->toString(), "JAGGED(DENSE(Long[?], batchDim=0), OFFSETS Long)");
}

TEST_F(ResolveTensorSchemaTest, jaggedRowMissingFeatureTakesItsSiblingsType) {
  // Feature 99 is missing: it takes the first requested ARRAY child's type.
  auto row = makeRowVector({"10"}, {makeArrayVector<int32_t>({{1}, {2, 3}})});
  auto schema = expectSchema(
      JaggedFeature()
          .listOutput()
          .featureIds({10, 99})
          .valueEncoding(DenseFeature().addMask())
          .build(),
      row);
  EXPECT_EQ(
      schema->toString(),
      "LIST({JAGGED(DENSE_MASKED(Int[?], batchDim=0), OFFSETS Long), "
      "JAGGED(DENSE_MASKED(Int[?], batchDim=0), OFFSETS Long)})");
}

TEST_F(ResolveTensorSchemaTest, weightedSingleMapIsItsKeysWeightedByItsValues) {
  auto map = makeMapVector<int64_t, float>({{{1, 0.5f}}, {{2, 1.5f}}});
  auto schema = expectSchema(
      JaggedFeature()
          .valueEncoding(DenseFeature().weighted().skipNulls())
          .build(),
      map);
  EXPECT_EQ(
      schema->toString(),
      "JAGGED(DENSE_WEIGHTED(Long[?], weights=Float, batchDim=0), "
      "OFFSETS Long)");
}

TEST_F(ResolveTensorSchemaTest, jaggedMapDeduplicatedFeatureIsItsDistinctRows) {
  // The distinct rows' boundaries are offsets even in a LENGTHS column.
  auto map = makeMapVector(
      {0, 2},
      makeFlatVector<int64_t>({10, 20, 10}),
      makeArrayVector<int64_t>({{1, 2}, {3}, {1, 2}}));
  auto schema = expectSchema(
      JaggedFeature()
          .dictOutput()
          .lengths()
          .featureIds({10, 20})
          .deduplicateFeatureIds({10})
          .valueEncoding(DenseFeature().noMask())
          .build(),
      map);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({10: DEDUP(JAGGED(DENSE(Long[?], batchDim=0), OFFSETS "
      "Long)), 20: JAGGED(DENSE(Long[?], batchDim=0), LENGTHS Long)})");
}

TEST_F(ResolveTensorSchemaTest, jaggedArrayOfEmbeddingsIsEachRowsEmbeddings) {
  auto arrays =
      makeNestedArrayVectorFromJson<float>({"[[1, 2, 3], [4]]", "[[5, 6]]"});
  auto schema = expectSchema(
      JaggedFeature().valueEncoding(DenseFeature().embedding()).build(),
      arrays);
  EXPECT_EQ(
      schema->toString(),
      "JAGGED(DENSE_MASKED(Float[?, ?], batchDim=0), OFFSETS Long)");
}

TEST_F(ResolveTensorSchemaTest, jaggedRowCombinedIsOneKeyedJaggedTensor) {
  // Under indexType=SCHEMA, INTEGER ids give int32 lengths.
  auto row = makeRowVector(
      {"a", "b"},
      {makeArrayVector<int32_t>({{1, 2}, {3}}),
       makeArrayVector<int32_t>({{4}, {}})});
  auto column = JaggedFeature()
                    .combinedOutput()
                    .lengths()
                    .valueEncoding(DenseFeature().skipNulls())
                    .build();
  encoder::setColumnKjtIndexType(column, encoder::KjtIndexType::SCHEMA);
  auto schema = expectSchema(column, row);
  EXPECT_EQ(
      schema->toString(),
      "KEYED_JAGGED(DENSE(Int[?], batchDim=0), keys={a, b}, index=Int)");
}

TEST_F(
    ResolveTensorSchemaTest,
    jaggedRowCombinedWithMaskIsItemsAcrossFeatures) {
  auto row = makeRowVector(
      {"10", "20"},
      {makeArrayVector<float>({{1, 2}, {3}}),
       makeArrayVector<float>({{4}, {5, 6}})});
  auto schema = expectSchema(
      JaggedFeature()
          .combinedOutput()
          .valueEncoding(DenseFeature().addMask())
          .build(),
      row);
  EXPECT_EQ(
      schema->toString(),
      "JAGGED(DENSE_MASKED(Float[?, 2], batchDim=0), OFFSETS Long)");
}

TEST_F(ResolveTensorSchemaTest, eventCombinedOfMapsIsWeightedIdsPerEvent) {
  auto events = makeArrayVector(
      {0, 1},
      makeMapVector<int32_t, float>({{{1, 0.5f}}, {{2, 1.5f}, {3, 2.5f}}}));
  auto schema = expectSchema(
      JaggedFeature()
          .combinedOutput()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().weighted().skipNulls()))
          .build(),
      makeRowVector({"7"}, {events}));
  EXPECT_EQ(
      schema->toString(),
      "JAGGED(KEYED_JAGGED(DENSE_WEIGHTED(Long[?], weights=Float, batchDim=0), "
      "keys={7}, index=Long), OFFSETS Long)");
}

TEST_F(ResolveTensorSchemaTest, groupedBitmaskIsAKeyPerGroup) {
  auto group = [&](std::vector<std::vector<int64_t>> values) {
    return makeRowVector(
        {"x", "y"},
        {makeArrayVector<int64_t>(values), makeArrayVector<int64_t>(values)});
  };
  auto row =
      makeRowVector({"g1", "g2"}, {group({{1}, {0, 2}}), group({{}, {3}})});
  auto schema = expectSchema(
      JaggedFeature()
          .combinedOutput()
          .lengths()
          .valueEncoding(BitmaskFeature())
          .build(),
      row);
  EXPECT_EQ(
      schema->toString(),
      "KEYED_JAGGED(DENSE(Int[?], batchDim=0), keys={g1, g2}, index=Long)");
}

TEST_F(ResolveTensorSchemaTest, eventArrayIsEachRowsEventsOfItems) {
  // Both levels take the column's repr.
  auto events =
      makeNestedArrayVectorFromJson<int32_t>({"[[1, 2], [3]]", "[[4]]", "[]"});
  auto schema = expectSchema(
      JaggedFeature()
          .lengths()
          .valueEncoding(JaggedFeature().valueEncoding(DenseFeature()))
          .build(),
      events);
  EXPECT_EQ(
      schema->toString(),
      "JAGGED(JAGGED(DENSE_MASKED(Int[?], batchDim=0), LENGTHS Long), "
      "LENGTHS Long)");
}

TEST_F(ResolveTensorSchemaTest, eventArrayOfEmbeddingsIsEachEventsRow) {
  // EMBEDDING items absorb the events' level: each event is one [D] row.
  auto events =
      makeNestedArrayVectorFromJson<float>({"[[1, 2, 3], [4]]", "[[5, 6]]"});
  auto schema = expectSchema(
      JaggedFeature()
          .lengths()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding()))
          .build(),
      events);
  EXPECT_EQ(
      schema->toString(),
      "JAGGED(DENSE(Float[?, ?], batchDim=0), LENGTHS Long)");
}

TEST_F(ResolveTensorSchemaTest, featureGroupEventOfEmbeddingsIsEachEventsRow) {
  // Feature 99 is missing: it takes the first requested child's item type, as
  // any missing EVENT element does.
  auto row = makeRowVector(
      {"10"},
      {makeNestedArrayVectorFromJson<double>(
          {"[[1, 2], [3]]", "[[4, 5, 6]]"})});
  auto group = FeatureGroup();
  for (auto id : {10, 99}) {
    group.addFeature(
        id,
        JaggedFeature()
            .valueEncoding(
                JaggedFeature().valueEncoding(
                    DenseFeature().addMask().embedding()))
            .build());
  }
  auto schema = expectSchema(group.build(), row);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({10: JAGGED(DENSE_MASKED(Double[?, ?], batchDim=0), OFFSETS "
      "Long), 99: JAGGED(DENSE_MASKED(Double[?, ?], batchDim=0), OFFSETS "
      "Long)})");
}

TEST_F(ResolveTensorSchemaTest, jaggedGroupMissingEventTakesItsSiblingsType) {
  // Row 1's candidates skip candidate 2, so the group encodes the candidates as
  // two ranges, without its binding. Feature 99 is missing: it still takes the
  // first requested child's item type, as the binding gives it.
  auto candidates = makeRowVector(
      {"10"},
      {makeNestedArrayVectorFromJson<int64_t>(
          {"[[1, 2]]", "[[3]]", "[[4]]", "[[5, 6]]"})});
  auto offsets = velox::allocateOffsets(2, pool());
  auto sizes = velox::allocateSizes(2, pool());
  offsets->asMutable<velox::vector_size_t>()[0] = 0;
  sizes->asMutable<velox::vector_size_t>()[0] = 2;
  offsets->asMutable<velox::vector_size_t>()[1] = 3;
  sizes->asMutable<velox::vector_size_t>()[1] = 1;
  auto column = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(candidates->type()),
      nullptr,
      2,
      offsets,
      sizes,
      candidates);
  auto group = FeatureGroup();
  for (auto id : {10, 99}) {
    group.addFeature(
        id,
        JaggedFeature()
            .valueEncoding(
                JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
            .build());
  }
  auto schema = expectSchema(
      JaggedFeature().valueEncoding(std::move(group)).build(), column);
  EXPECT_EQ(
      schema->toString(),
      "JAGGED(DICT<INT64>({10: JAGGED(JAGGED(DENSE(Long[?], batchDim=0), "
      "OFFSETS Long), OFFSETS Long), 99: JAGGED(JAGGED(DENSE(Long[?], "
      "batchDim=0), OFFSETS Long), OFFSETS Long)}), OFFSETS Long)");
}

TEST_F(ResolveTensorSchemaTest, featureGroupMissingEventWithoutEventsIsFloat) {
  // Feature 99 is missing, and no child of the ROW is an ARRAY<ARRAY<T>> to
  // take its item type from: its values are float.
  auto row = makeRowVector({"1"}, {makeFlatVector<int32_t>({1, 2})});
  auto group = FeatureGroup();
  group.addFeature(1, DenseFeature().build())
      .addFeature(
          99,
          JaggedFeature()
              .valueEncoding(
                  JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
              .build());
  auto schema = expectSchema(group.build(), row);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({1: DENSE_MASKED(Int[?], batchDim=0), 99: "
      "JAGGED(JAGGED(DENSE(Float[?], batchDim=0), OFFSETS Long), OFFSETS "
      "Long)})");
}

TEST_F(ResolveTensorSchemaTest, eventRowDictIsEachFeaturesEventsAsEmbeddings) {
  auto row = makeRowVector(
      {"10", "20"},
      {makeNestedArrayVectorFromJson<float>({"[[1, 2], [3]]", "[[4]]"}),
       makeNestedArrayVectorFromJson<int64_t>({"[[5]]", "[[6, 7, 8]]"})});
  auto schema = expectSchema(
      JaggedFeature()
          .dictOutput()
          .featureIds({20, 10})
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding()))
          .build(),
      row);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({20: JAGGED(DENSE(Long[?, ?], batchDim=0), OFFSETS Long), "
      "10: JAGGED(DENSE(Float[?, ?], batchDim=0), OFFSETS Long)})");
}

TEST_F(ResolveTensorSchemaTest, embeddingValueTypeResolvesToDeclaredType) {
  // Nested EVENT EMBEDDING (LIST).
  auto eventRow = makeRowVector(
      {"10"},
      {makeNestedArrayVectorFromJson<float>({"[[1, 2], [3]]", "[[4]]"})});
  const auto eventCol =
      JaggedFeature()
          .listOutput()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding(TensorDtype::FLOAT64)))
          .build();
  auto eventSchema = expectSchema(eventCol, eventRow);
  ASSERT_NE(eventSchema, nullptr);
  EXPECT_EQ(
      eventSchema->toString(),
      "LIST({JAGGED(DENSE(Double[?, ?], batchDim=0), OFFSETS Long)})");

  // Top-level dense EMBEDDING (LIST).
  auto denseRow = makeRowVector(
      {"10"}, {makeArrayVectorFromJson<float>({"[1, 2]", "[3, 4]"})});
  const auto denseCol = DenseFeature()
                            .noMask()
                            .embedding(TensorDtype::FLOAT64)
                            .listOutput()
                            .build();
  auto denseSchema = expectSchema(denseCol, denseRow);
  ASSERT_NE(denseSchema, nullptr);
  EXPECT_EQ(denseSchema->toString(), "LIST({DENSE(Double[?, ?], batchDim=0)})");

  // Flat jagged EMBEDDING (SINGLE).
  auto flatArray =
      makeNestedArrayVectorFromJson<float>({"[[1, 2], [3]]", "[[4]]"});
  const auto flatCol =
      JaggedFeature()
          .singleOutput()
          .valueEncoding(
              DenseFeature().noMask().embedding(TensorDtype::FLOAT64))
          .build();
  auto flatSchema = expectSchema(flatCol, flatArray);
  ASSERT_NE(flatSchema, nullptr);
  EXPECT_EQ(
      flatSchema->toString(),
      "JAGGED(DENSE(Double[?, ?], batchDim=0), OFFSETS Long)");

  // Disallowed conversions have no schema and throw.
  const auto bigintEventRow =
      velox::ROW({"10"}, {velox::ARRAY(velox::ARRAY(velox::BIGINT()))});
  EXPECT_EQ(detail::tryResolveTensorSchema(eventCol, bigintEventRow), nullptr);
  EXPECT_THROW(detail::resolveTensorSchema(eventCol, bigintEventRow), Error);

  const auto bigintDenseRow =
      velox::ROW({"10"}, {velox::ARRAY(velox::BIGINT())});
  EXPECT_EQ(detail::tryResolveTensorSchema(denseCol, bigintDenseRow), nullptr);
  EXPECT_THROW(detail::resolveTensorSchema(denseCol, bigintDenseRow), Error);
}

TEST_F(
    ResolveTensorSchemaTest,
    featureGroupRowMissingFeatureTakesItsSiblingsType) {
  // Feature 99 is missing: it takes the first requested child's item type.
  auto row = makeRowVector(
      {"10"}, {makeNestedArrayVectorFromJson<int64_t>({"[[1]]", "[[2, 3]]"})});
  auto group = FeatureGroup();
  for (auto id : {10, 99}) {
    group.addFeature(
        id,
        JaggedFeature()
            .valueEncoding(
                JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
            .build());
  }
  auto schema = expectSchema(group.build(), row);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({10: JAGGED(JAGGED(DENSE(Long[?], batchDim=0), OFFSETS "
      "Long), OFFSETS Long), 99: JAGGED(JAGGED(DENSE(Long[?], batchDim=0), "
      "OFFSETS Long), OFFSETS Long)})");
}

TEST_F(
    ResolveTensorSchemaTest,
    featureGroupRowMissingEmbeddingTakesItsDeclaredValueType) {
  // Feature 99 is missing and the first requested child holds feature 10's
  // ids: it takes its declared valueType, as feature 20 does over REAL items.
  auto row = makeRowVector(
      {"10", "20"},
      {makeNestedArrayVectorFromJson<int64_t>({"[[1]]", "[[2, 3]]"}),
       makeNestedArrayVectorFromJson<float>({"[[1, 2]]", "[[3, 4]]"})});
  auto group = FeatureGroup();
  group.addFeature(
      10,
      JaggedFeature()
          .valueEncoding(
              JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
          .build());
  for (auto id : {20, 99}) {
    group.addFeature(
        id,
        JaggedFeature()
            .valueEncoding(
                JaggedFeature().valueEncoding(
                    DenseFeature().noMask().embedding(TensorDtype::FLOAT64)))
            .build());
  }
  auto schema = expectSchema(group.build(), row);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({10: JAGGED(JAGGED(DENSE(Long[?], batchDim=0), OFFSETS "
      "Long), OFFSETS Long), 20: JAGGED(DENSE(Double[?, ?], batchDim=0), "
      "OFFSETS Long), 99: JAGGED(DENSE(Double[?, ?], batchDim=0), OFFSETS "
      "Long)})");
}

TEST_F(
    ResolveTensorSchemaTest,
    featureGroupEmbeddingElementsTakeTheirDeclaredValueType) {
  // A MAP's EVENT EMBEDDING element.
  auto map = makeMapVector(
      {0, 1},
      makeFlatVector<int64_t>({7, 8}),
      makeNestedArrayVectorFromJson<float>({"[[1, 2]]", "[[3], [4, 5]]"}));
  auto mapGroup = FeatureGroup();
  mapGroup.addFeature(
      8,
      JaggedFeature()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding(TensorDtype::FLOAT64)))
          .build());
  const auto mapColumn = mapGroup.build();
  EXPECT_EQ(
      expectSchema(mapColumn, map)->toString(),
      "DICT<INT64>({8: JAGGED(DENSE(Double[?, ?], batchDim=0), OFFSETS "
      "Long)})");

  // A ROW's dense EMBEDDING element.
  auto row = makeRowVector({"10"}, {makeArrayVector<float>({{1, 2}, {3}})});
  auto rowGroup = FeatureGroup();
  rowGroup.addFeature(
      10, DenseFeature().noMask().embedding(TensorDtype::FLOAT64).build());
  EXPECT_EQ(
      expectSchema(rowGroup.build(), row)->toString(),
      "DICT<INT64>({10: DENSE(Double[?, ?], batchDim=0)})");

  // Items the declared valueType cannot be converted from have no schema.
  const auto bigintMap =
      velox::MAP(velox::BIGINT(), velox::ARRAY(velox::ARRAY(velox::BIGINT())));
  EXPECT_EQ(detail::tryResolveTensorSchema(mapColumn, bigintMap), nullptr);
  EXPECT_THROW(detail::resolveTensorSchema(mapColumn, bigintMap), Error);
}

TEST_F(
    ResolveTensorSchemaTest,
    bareArrayEmbeddingValueTypeResolvesToDeclaredType) {
  // A dense EMBEDDING column of an ARRAY<T> (SINGLE).
  auto arrays = makeArrayVectorFromJson<float>({"[1, 2]", "[3]"});
  const auto denseCol =
      DenseFeature().noMask().embedding(TensorDtype::FLOAT64).build();
  EXPECT_EQ(
      expectSchema(denseCol, arrays)->toString(),
      "DENSE(Double[?, ?], batchDim=0)");

  // An EVENT EMBEDDING column of an ARRAY<ARRAY<T>> (SINGLE).
  auto events =
      makeNestedArrayVectorFromJson<float>({"[[1, 2], [3]]", "[[4]]"});
  const auto eventCol =
      JaggedFeature()
          .singleOutput()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding(TensorDtype::FLOAT64)))
          .build();
  EXPECT_EQ(
      expectSchema(eventCol, events)->toString(),
      "JAGGED(DENSE(Double[?, ?], batchDim=0), OFFSETS Long)");

  // A flat jagged EMBEDDING column over items the declared valueType cannot
  // be converted from has no schema.
  const auto flatCol =
      JaggedFeature()
          .singleOutput()
          .valueEncoding(
              DenseFeature().noMask().embedding(TensorDtype::FLOAT64))
          .build();
  const auto bigintArrays = velox::ARRAY(velox::ARRAY(velox::BIGINT()));
  EXPECT_EQ(detail::tryResolveTensorSchema(flatCol, bigintArrays), nullptr);
  EXPECT_THROW(detail::resolveTensorSchema(flatCol, bigintArrays), Error);
}

TEST_F(ResolveTensorSchemaTest, featureGroupMapIsEachKeysEvents) {
  auto map = makeMapVector(
      {0, 1},
      makeFlatVector<int64_t>({7, 8}),
      makeNestedArrayVectorFromJson<double>({"[[1.5]]", "[[2.5], [3.5]]"}));
  auto group = FeatureGroup();
  group.addFeature(
      8,
      JaggedFeature()
          .valueEncoding(JaggedFeature().valueEncoding(DenseFeature()))
          .build());
  auto schema = expectSchema(group.build(), map);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({8: JAGGED(JAGGED(DENSE_MASKED(Double[?], batchDim=0), "
      "OFFSETS Long), OFFSETS Long)})");
}

TEST_F(
    ResolveTensorSchemaTest,
    featureGroupRowOfOtherElementsIsEachPerItsEncoding) {
  // Feature 99, a flat jagged element, is missing: its rules make it float.
  auto events = makeArrayVector(
      {0, 1},
      makeMapVector<int32_t, double>({{{10, 1.0}}, {{20, 2.0}}, {{10, 3.0}}}));
  auto row =
      makeRowVector({"1", "2"}, {makeFlatVector<int32_t>({1, 2}), events});
  auto group = FeatureGroup();
  group.addFeature(1, DenseFeature().build())
      .addFeature(
          2,
          JaggedFeature()
              .featureIds({10, 20})
              .combinedOutput()
              .valueEncoding(DenseFeature().columnMajor())
              .build())
      .addFeature(
          99, JaggedFeature().valueEncoding(DenseFeature().noMask()).build());
  auto schema = expectSchema(group.build(), row);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({1: DENSE_MASKED(Int[?], batchDim=0), "
      "2: JAGGED(DENSE_MASKED(Double[2, ?], batchDim=1), OFFSETS Long), "
      "99: JAGGED(DENSE(Float[?], batchDim=0), OFFSETS Long)})");
}

TEST_F(ResolveTensorSchemaTest, jaggedGroupIsEachRowsCandidates) {
  auto candidates = makeRowVector(
      {"10", "20", "30"},
      {makeFlatVector<float>({1, 2, 3}),
       makeArrayVector<float>({{1, 2}, {3, 4}, {5, 6}}),
       makeArrayVector<int64_t>({{1}, {2, 3}, {}})});
  auto schema = expectSchema(
      JaggedFeature()
          .valueEncoding(
              FeatureGroup()
                  .addFeature(10, DenseFeature().build())
                  .addFeature(20, DenseFeature().embedding().noMask().build())
                  .addFeature(
                      30,
                      JaggedFeature()
                          .valueEncoding(DenseFeature().noMask())
                          .build()))
          .build(),
      makeArrayVector({0, 2}, candidates));
  EXPECT_EQ(
      schema->toString(),
      "JAGGED(DICT<INT64>({10: DENSE_MASKED(Float[?], batchDim=0), "
      "20: DENSE(Float[?, ?], batchDim=0), "
      "30: JAGGED(DENSE(Long[?], batchDim=0), OFFSETS Long)}), OFFSETS Long)");
}

TEST_F(ResolveTensorSchemaTest, genericRowDictIsEachIdsStrings) {
  // Feature 99 is missing: it reads as no strings.
  auto row = makeRowVector(
      {"10", "20"},
      {makeFlatVector<std::string>({"a", "b"}),
       makeFlatVector<int64_t>({1, 2})});
  auto schema = expectSchema(
      GenericFeature().dictOutput().featureIds({10, 99}).build(), row);
  EXPECT_EQ(
      schema->toString(),
      "DICT<INT64>({10: GENERIC_NON_TENSOR, 99: GENERIC_NON_TENSOR})");
}

TEST_F(ResolveTensorSchemaTest, genericMapOfStringListsListIsEachIdsValues) {
  // Multi-valued text: each feature's row value is a list of strings.
  auto map = makeMapVector(
      {0, 1},
      makeFlatVector<int64_t>({10, 20}),
      makeArrayVector<std::string>({{"a", "b"}, {}}));
  auto schema = expectSchema(
      GenericFeature().listOutput().featureIds({20, 10}).build(), map);
  EXPECT_EQ(
      schema->toString(), "LIST({GENERIC_NON_TENSOR, GENERIC_NON_TENSOR})");
}

TEST_F(ResolveTensorSchemaTest, genericSingleWithOneIdIsThatFeaturesValues) {
  auto map = makeMapVector<int32_t, std::string>({{{10, "a"}, {20, "b"}}, {}});
  auto schema = expectSchema(
      GenericFeature().singleOutput().featureIds({20}).build(), map);
  EXPECT_EQ(schema->toString(), "GENERIC_NON_TENSOR");

  // Two ids: SINGLE has no container to hold them, so encode() rejects it.
  const auto twoIds =
      GenericFeature().singleOutput().featureIds({10, 20}).build();
  EXPECT_THROW(encode(map, &twoIds), Error);
  EXPECT_EQ(detail::tryResolveTensorSchema(twoIds, map->type()), nullptr);
}

TEST_F(ResolveTensorSchemaTest, genericRejectsNonStringArrays) {
  auto map = makeMapVector(
      {0}, makeFlatVector<int32_t>({10}), makeArrayVector<int64_t>({{1, 2}}));
  const auto column = GenericFeature().dictOutput().featureIds({10}).build();
  EXPECT_THROW(encode(map, &column), Error);
  EXPECT_EQ(detail::tryResolveTensorSchema(column, map->type()), nullptr);
}

TEST_F(ResolveTensorSchemaTest, jaggedWeightedStringMapAndRow) {
  auto inner = makeMapVector(
      {0}, makeFlatVector<std::string>({"a"}), makeFlatVector<float>({1.0f}));
  auto outer = makeMapVector({0}, makeFlatVector<int32_t>({10}), inner);

  auto dictSchema = expectSchema(
      JaggedFeature()
          .dictOutput()
          .featureIds({10, 20})
          .valueEncoding(WeightedStringFeature())
          .build(),
      outer);
  EXPECT_EQ(
      dictSchema->toString(),
      "DICT<INT64>({10: JAGGED(LIST({GENERIC_NON_TENSOR, "
      "DENSE(Float[?], batchDim=0)}), OFFSETS Long), "
      "20: JAGGED(LIST({GENERIC_NON_TENSOR, "
      "DENSE(Float[?], batchDim=0)}), OFFSETS Long)})");

  auto lengthsSchema = expectSchema(
      JaggedFeature()
          .listOutput()
          .lengths()
          .featureIds({10})
          .valueEncoding(WeightedStringFeature())
          .build(),
      outer);
  EXPECT_EQ(
      lengthsSchema->toString(),
      "LIST({JAGGED(LIST({GENERIC_NON_TENSOR, DENSE(Float[?], batchDim=0)}), "
      "LENGTHS Long)})");

  auto emptySchema = expectSchema(
      JaggedFeature()
          .dictOutput()
          .featureIds({})
          .valueEncoding(WeightedStringFeature())
          .build(),
      outer);
  EXPECT_EQ(emptySchema->toString(), "DICT<INT64>({})");

  auto bareSchema = expectSchema(
      JaggedFeature()
          .singleOutput()
          .valueEncoding(WeightedStringFeature())
          .build(),
      inner);
  EXPECT_EQ(
      bareSchema->toString(),
      "JAGGED(LIST({GENERIC_NON_TENSOR, DENSE(Float[?], batchDim=0)}), "
      "OFFSETS Long)");

  // Missing feature 99 takes the weight dtype of the ROW's first weighted map
  // child ("5", DOUBLE), even when only "10" (REAL) is selected alongside it.
  auto doubleInner = makeMapVector(
      {0}, makeFlatVector<std::string>({"b"}), makeFlatVector<double>({2.0}));
  auto row = makeRowVector({"5", "10"}, {doubleInner, inner});
  auto rowSchema = expectSchema(
      JaggedFeature()
          .dictOutput()
          .featureIds({10, 99})
          .valueEncoding(WeightedStringFeature())
          .build(),
      row);
  EXPECT_EQ(
      rowSchema->toString(),
      "DICT<INT64>({10: JAGGED(LIST({GENERIC_NON_TENSOR, "
      "DENSE(Float[?], batchDim=0)}), OFFSETS Long), "
      "99: JAGGED(LIST({GENERIC_NON_TENSOR, "
      "DENSE(Double[?], batchDim=0)}), OFFSETS Long)})");

  // A missing feature takes that dtype in a LIST too, with LENGTHS.
  auto rowListSchema = expectSchema(
      JaggedFeature()
          .listOutput()
          .lengths()
          .featureIds({99, 5})
          .valueEncoding(WeightedStringFeature())
          .build(),
      row);
  EXPECT_EQ(
      rowListSchema->toString(),
      "LIST({JAGGED(LIST({GENERIC_NON_TENSOR, DENSE(Double[?], batchDim=0)}), "
      "LENGTHS Long), JAGGED(LIST({GENERIC_NON_TENSOR, "
      "DENSE(Double[?], batchDim=0)}), LENGTHS Long)})");

  // SINGLE: one requested id of a MAP, or a ROW's one child.
  const auto floatFeature =
      "JAGGED(LIST({GENERIC_NON_TENSOR, DENSE(Float[?], batchDim=0)}), "
      "OFFSETS Long)";
  EXPECT_EQ(
      expectSchema(
          JaggedFeature()
              .singleOutput()
              .featureIds({10})
              .valueEncoding(WeightedStringFeature())
              .build(),
          outer)
          ->toString(),
      floatFeature);
  EXPECT_EQ(
      expectSchema(
          JaggedFeature()
              .singleOutput()
              .valueEncoding(WeightedStringFeature())
              .build(),
          makeRowVector({"10"}, {inner}))
          ->toString(),
      floatFeature);
}

TEST_F(ResolveTensorSchemaTest, jaggedWeightedStringRejectsUnsupportedShapes) {
  auto inner = makeMapVector(
      {0}, makeFlatVector<std::string>({"a"}), makeFlatVector<float>({1.0f}));
  auto outer = makeMapVector({0}, makeFlatVector<int32_t>({10}), inner);
  auto intInner = makeMapVector(
      {0}, makeFlatVector<int32_t>({1}), makeFlatVector<float>({1.0f}));
  auto intOuter = makeMapVector({0}, makeFlatVector<int32_t>({10}), intInner);
  auto textMap = makeMapVector(
      {0}, makeFlatVector<int32_t>({10}), makeFlatVector<std::string>({"a"}));
  auto textKeyedOuter =
      makeMapVector({0}, makeFlatVector<std::string>({"10"}), inner);
  auto rowWithoutMaps =
      makeRowVector({"5"}, {makeFlatVector<std::string>({"a"})});
  auto rowWithTextFeature =
      makeRowVector({"10"}, {makeFlatVector<std::string>({"a"})});
  auto row = makeRowVector({"10"}, {inner});
  auto arrays = makeArrayVector<float>({{1.0f}});

  const auto dictMeta = JaggedFeature()
                            .dictOutput()
                            .featureIds({10})
                            .valueEncoding(WeightedStringFeature())
                            .build();
  const auto dictWithoutIdsMeta = JaggedFeature()
                                      .dictOutput()
                                      .valueEncoding(WeightedStringFeature())
                                      .build();
  const auto combinedMeta = JaggedFeature()
                                .combinedOutput()
                                .lengths()
                                .featureIds({10})
                                .valueEncoding(WeightedStringFeature())
                                .build();
  const auto dedupMeta = JaggedFeature()
                             .dictOutput()
                             .featureIds({10})
                             .deduplicateFeatureIds({10})
                             .valueEncoding(WeightedStringFeature())
                             .build();
  const auto singleMeta = JaggedFeature()
                              .singleOutput()
                              .valueEncoding(WeightedStringFeature())
                              .build();
  const auto singleWithIdsMeta = JaggedFeature()
                                     .singleOutput()
                                     .featureIds({10})
                                     .valueEncoding(WeightedStringFeature())
                                     .build();
  const auto singleWithTwoIdsMeta = JaggedFeature()
                                        .singleOutput()
                                        .featureIds({10, 20})
                                        .valueEncoding(WeightedStringFeature())
                                        .build();
  const auto singleWithoutFeaturesMeta =
      JaggedFeature()
          .singleOutput()
          .featureIds({})
          .valueEncoding(WeightedStringFeature())
          .build();
  const auto topLevelMeta = WeightedStringFeature().build();

  const std::vector<std::pair<ColumnMetadata, velox::VectorPtr>> rejected{
      {combinedMeta, outer},
      {dedupMeta, outer},
      {dictMeta, intOuter},
      {dictMeta, textMap},
      {dictMeta, textKeyedOuter},
      {dictWithoutIdsMeta, outer},
      {singleMeta, outer},
      {singleWithIdsMeta, inner},
      {singleWithTwoIdsMeta, outer},
      {singleWithoutFeaturesMeta, row},
      {dictMeta, rowWithoutMaps},
      {dictMeta, rowWithTextFeature},
      {singleMeta, arrays},
      {topLevelMeta, inner},
  };
  for (size_t i = 0; i < rejected.size(); ++i) {
    const auto& [column, vector] = rejected[i];
    SCOPED_TRACE(
        "rejected[" + std::to_string(i) + "]: " + vector->type()->toString());
    EXPECT_THROW(encode(vector, &column), Error);
    EXPECT_EQ(detail::tryResolveTensorSchema(column, vector->type()), nullptr);
  }
}

TEST_F(ResolveTensorSchemaTest, passthroughIsEachRowWhole) {
  auto map = makeMapVector<int64_t, double>({{{1, 0.5}}, {}});
  auto schema = expectSchema(PassthroughFeature().build(), map);
  EXPECT_EQ(schema->toString(), "GENERIC_NON_TENSOR");

  // A type it cannot carry: encode() rejects it, so it has no schema.
  auto row = makeRowVector({"x"}, {makeFlatVector<int64_t>({1, 2})});
  const auto column = PassthroughFeature().build();
  EXPECT_THROW(encode(row, &column), Error);
  EXPECT_EQ(detail::tryResolveTensorSchema(column, row->type()), nullptr);
  EXPECT_THROW(detail::resolveTensorSchema(column, row->type()), Error);
}

} // namespace
} // namespace facebook::a11::encoder
