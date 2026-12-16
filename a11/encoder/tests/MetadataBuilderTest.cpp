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

#include <map>
#include <string>
#include <vector>

#include <folly/container/F14Map.h>
#include <gtest/gtest.h>

#include "a11/Exceptions.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/ValueTypePolicy.h"
#include "velox/type/TypeKind.h"

using namespace facebook::a11::encoder;

class MetadataBuilderTest : public ::testing::Test {};

// --- DenseFeature ---

TEST_F(MetadataBuilderTest, denseDefaults) {
  auto col = DenseFeature().combinedOutput().build();
  const auto& dense = *col.encoding()->dense();
  EXPECT_FALSE(*dense.isColumnMajor());
  EXPECT_EQ(*dense.nullHandling(), NullHandling::ADD_MASK);
  EXPECT_FALSE(col.featureIds().has_value());
}

TEST_F(MetadataBuilderTest, denseWithAllFields) {
  auto col = DenseFeature()
                 .combinedOutput()
                 .featureIds({10, 20, 30})
                 .columnMajor()
                 .noMask()
                 .build();

  const auto& dense = *col.encoding()->dense();
  EXPECT_TRUE(*dense.isColumnMajor());
  EXPECT_EQ(*dense.nullHandling(), NullHandling::NO_MASK);
  EXPECT_EQ(*col.featureIds(), (std::vector<int64_t>{10, 20, 30}));
}

TEST_F(MetadataBuilderTest, denseBuildOnce) {
  auto builder = DenseFeature().combinedOutput().featureIds({1});
  builder.build();
  EXPECT_THROW(builder.build(), facebook::a11::Error);
}

// --- JaggedFeature ---

TEST_F(MetadataBuilderTest, jaggedFlat) {
  auto col = JaggedFeature()
                 .valueEncoding(DenseFeature().addMask())
                 .dictOutput()
                 .featureIds({100, 200})
                 .build();

  const auto& jagged = *col.encoding()->jagged();
  ASSERT_TRUE(jagged.valueEncoding().has_value());
  EXPECT_TRUE(jagged.valueEncoding()->dense().has_value());
  EXPECT_EQ(*col.outputFormat(), FeatureOutputFormat::DICT);
  EXPECT_EQ(
      *jagged.valueEncoding()->dense()->nullHandling(), NullHandling::ADD_MASK);
  EXPECT_EQ(*col.featureIds(), (std::vector<int64_t>{100, 200}));
}

TEST_F(MetadataBuilderTest, jaggedWeightedSingleSkipNulls) {
  auto col = JaggedFeature()
                 .valueEncoding(DenseFeature().weighted().skipNulls())
                 .build();

  const auto& jagged = *col.encoding()->jagged();
  ASSERT_TRUE(jagged.valueEncoding().has_value());
  ASSERT_TRUE(jagged.valueEncoding()->dense().has_value());
  EXPECT_EQ(
      *jagged.valueEncoding()->dense()->featureType(),
      DenseFeatureType::WEIGHTED);
  EXPECT_EQ(*col.outputFormat(), FeatureOutputFormat::SINGLE);
  EXPECT_EQ(
      *jagged.valueEncoding()->dense()->nullHandling(), NullHandling::SKIP);
}

TEST_F(MetadataBuilderTest, jaggedDeduplicateFeatureIds) {
  auto col = JaggedFeature()
                 .dictOutput()
                 .featureIds({100, 200})
                 .deduplicateFeatureIds({200})
                 .valueEncoding(DenseFeature().skipNulls())
                 .build();

  const auto& jagged = *col.encoding()->jagged();
  ASSERT_TRUE(jagged.deduplicateFeatureIds().has_value());
  EXPECT_EQ(*jagged.deduplicateFeatureIds(), (std::vector<int64_t>{200}));
}

TEST_F(MetadataBuilderTest, jaggedEventCombinedNoMask) {
  auto col =
      JaggedFeature()
          .combinedOutput()
          .featureIds({42})
          .valueEncoding(JaggedFeature().valueEncoding(DenseFeature().noMask()))
          .build();

  const auto& jagged = *col.encoding()->jagged();
  EXPECT_EQ(*col.outputFormat(), FeatureOutputFormat::COMBINED);
  // nullHandling is now on the innermost DenseFeatureMetadata
  ASSERT_TRUE(jagged.valueEncoding().has_value());
  ASSERT_TRUE(jagged.valueEncoding()->jagged().has_value());
  ASSERT_TRUE(jagged.valueEncoding()->jagged()->valueEncoding().has_value());
  EXPECT_EQ(
      *jagged.valueEncoding()
           ->jagged()
           ->valueEncoding()
           ->dense()
           ->nullHandling(),
      NullHandling::NO_MASK);
  EXPECT_EQ(*col.featureIds(), (std::vector<int64_t>{42}));
  ASSERT_TRUE(jagged.valueEncoding().has_value());
  EXPECT_TRUE(jagged.valueEncoding()->jagged().has_value());
}

TEST_F(MetadataBuilderTest, jaggedBuildOnce) {
  auto builder = JaggedFeature().valueEncoding(DenseFeature()).dictOutput();
  builder.build();
  EXPECT_THROW(builder.build(), facebook::a11::Error);
}

TEST_F(MetadataBuilderTest, jaggedWithValueEncoding) {
  auto innerBuilder = DenseFeature().noMask();
  auto col = JaggedFeature().dictOutput().valueEncoding(innerBuilder).build();

  const auto& jagged = *col.encoding()->jagged();
  ASSERT_TRUE(jagged.valueEncoding().has_value());
  EXPECT_TRUE(jagged.valueEncoding()->dense().has_value());
}

TEST_F(MetadataBuilderTest, jaggedValueEncodingRejectsOutputFormat) {
  auto innerBuilder = DenseFeature().combinedOutput();
  EXPECT_THROW(
      JaggedFeature().valueEncoding(innerBuilder), facebook::a11::Error);
}

TEST_F(MetadataBuilderTest, jaggedValueEncodingRejectsFeatureIds) {
  auto innerBuilder = DenseFeature().featureIds({1, 2});
  EXPECT_THROW(
      JaggedFeature().valueEncoding(innerBuilder), facebook::a11::Error);
}

// --- setColumnKjtIndexType ---

TEST_F(MetadataBuilderTest, kjtIndexTypeDefaultsToInt64) {
  auto col = JaggedFeature()
                 .combinedOutput()
                 .valueEncoding(DenseFeature().skipNulls())
                 .build();
  EXPECT_EQ(*col.encoding()->jagged()->indexType(), KjtIndexType::INT64);
}

TEST_F(MetadataBuilderTest, kjtIndexTypeSchemaOnFlatKjtColumns) {
  for (auto weighted : {false, true}) {
    auto dense = DenseFeature().skipNulls();
    if (weighted) {
      dense.weighted();
    }
    auto col = JaggedFeature()
                   .combinedOutput()
                   .valueEncoding(std::move(dense))
                   .build();
    setColumnKjtIndexType(col, KjtIndexType::SCHEMA);
    EXPECT_EQ(*col.encoding()->jagged()->indexType(), KjtIndexType::SCHEMA)
        << "weighted=" << weighted;
  }
}

// Every shape below ignores indexType, so asking for SCHEMA there is a bug.
TEST_F(MetadataBuilderTest, kjtIndexTypeSchemaRejectsOtherShapes) {
  std::vector<ColumnMetadata> others;
  others.push_back(
      JaggedFeature()
          .dictOutput()
          .valueEncoding(DenseFeature().skipNulls())
          .build());
  others.push_back(
      JaggedFeature()
          .combinedOutput()
          .valueEncoding(DenseFeature().noMask())
          .build());
  others.push_back(
      JaggedFeature()
          .combinedOutput()
          .valueEncoding(DenseFeature().embedding().skipNulls())
          .build());
  others.push_back(
      JaggedFeature().combinedOutput().valueEncoding(BitmaskFeature()).build());
  others.push_back(
      JaggedFeature()
          .combinedOutput()
          .valueEncoding(
              JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
          .build());
  others.push_back(DenseFeature().combinedOutput().build());
  for (size_t i = 0; i < others.size(); ++i) {
    EXPECT_THROW(
        setColumnKjtIndexType(others[i], KjtIndexType::SCHEMA),
        facebook::a11::Error)
        << "shape " << i;
    // INT64 is what every shape already means, so it is always accepted.
    EXPECT_NO_THROW(setColumnKjtIndexType(others[i], KjtIndexType::INT64))
        << "shape " << i;
  }
}

// --- valueType (DenseFeature::valueType / embedding(TensorDtype),
// ValueTypePolicy.h) ---

TEST_F(MetadataBuilderTest, valueTypeUnsetByDefault) {
  const auto dense = DenseFeature().noMask().embedding().build();
  EXPECT_FALSE(dense.encoding()->dense()->valueType().has_value());

  const auto nested = JaggedFeature()
                          .listOutput()
                          .valueEncoding(
                              JaggedFeature().valueEncoding(
                                  DenseFeature().noMask().embedding()))
                          .build();
  EXPECT_FALSE(nested.encoding()
                   ->jagged()
                   ->valueEncoding()
                   ->jagged()
                   ->valueEncoding()
                   ->dense()
                   ->valueType()
                   .has_value());
}

TEST_F(MetadataBuilderTest, denseFeatureEmbeddingAndValueType) {
  const auto dense =
      DenseFeature().noMask().embedding(TensorDtype::FLOAT64).build();
  EXPECT_EQ(
      *dense.encoding()->dense()->featureType(), DenseFeatureType::EMBEDDING);
  ASSERT_TRUE(dense.encoding()->dense()->valueType().has_value());
  EXPECT_EQ(*dense.encoding()->dense()->valueType(), TensorDtype::FLOAT64);

  const auto nested =
      JaggedFeature()
          .listOutput()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding(TensorDtype::FLOAT64)))
          .build();
  const auto& leaf = *nested.encoding()
                          ->jagged()
                          ->valueEncoding()
                          ->jagged()
                          ->valueEncoding()
                          ->dense();
  EXPECT_EQ(*leaf.featureType(), DenseFeatureType::EMBEDDING);
  ASSERT_TRUE(leaf.valueType().has_value());
  EXPECT_EQ(*leaf.valueType(), TensorDtype::FLOAT64);

  const auto explicitValueType =
      DenseFeature().noMask().valueType(TensorDtype::FLOAT32).build();
  ASSERT_TRUE(explicitValueType.encoding()->dense()->valueType().has_value());
  EXPECT_EQ(
      *explicitValueType.encoding()->dense()->valueType(),
      TensorDtype::FLOAT32);
}

TEST_F(MetadataBuilderTest, valueTypeAllowedConversions) {
  using facebook::velox::TypeKind;
  EXPECT_EQ(toVeloxTypeKind(TensorDtype::FLOAT32), TypeKind::REAL);
  EXPECT_EQ(toVeloxTypeKind(TensorDtype::FLOAT64), TypeKind::DOUBLE);

  EXPECT_TRUE(
      isAllowedValueTypeConversion(TypeKind::REAL, TensorDtype::FLOAT32));
  EXPECT_TRUE(
      isAllowedValueTypeConversion(TypeKind::REAL, TensorDtype::FLOAT64));
  EXPECT_TRUE(
      isAllowedValueTypeConversion(TypeKind::DOUBLE, TensorDtype::FLOAT64));
  EXPECT_FALSE(
      isAllowedValueTypeConversion(TypeKind::DOUBLE, TensorDtype::FLOAT32));
  for (auto kind :
       {TypeKind::BOOLEAN,
        TypeKind::TINYINT,
        TypeKind::SMALLINT,
        TypeKind::INTEGER,
        TypeKind::BIGINT,
        TypeKind::VARCHAR}) {
    EXPECT_FALSE(isAllowedValueTypeConversion(kind, TensorDtype::FLOAT32));
    EXPECT_FALSE(isAllowedValueTypeConversion(kind, TensorDtype::FLOAT64));
  }
}

// --- featureNameToId ---

TEST_F(MetadataBuilderTest, featureNameToIdSet) {
  auto col = JaggedFeature()
                 .combinedOutput()
                 .featureNameToId({{"DESC_A", 100}, {"DESC_B", 200}})
                 .valueEncoding(DenseFeature().skipNulls())
                 .build();

  ASSERT_TRUE(col.featureNameToId().has_value());
  EXPECT_EQ(
      *col.featureNameToId(),
      (folly::F14FastMap<std::string, int64_t>{
          {"DESC_A", 100}, {"DESC_B", 200}}));
}

TEST_F(MetadataBuilderTest, featureNameToIdUnsetByDefault) {
  auto col = DenseFeature().combinedOutput().build();
  EXPECT_FALSE(col.featureNameToId().has_value());
}

TEST_F(MetadataBuilderTest, jaggedValueEncodingRejectsFeatureNameToId) {
  auto innerBuilder = DenseFeature().featureNameToId({{"DESC_A", 1}});
  EXPECT_THROW(
      JaggedFeature().valueEncoding(innerBuilder), facebook::a11::Error);
}

// --- FeatureGroup ---

TEST_F(MetadataBuilderTest, featureGroupWithInnerJagged) {
  auto col = FeatureGroup()
                 .addFeature(
                     42,
                     JaggedFeature()
                         .dictOutput()
                         .featureIds({42})
                         .valueEncoding(DenseFeature())
                         .build())
                 .build();

  const auto& group = *col.encoding()->group();
  ASSERT_EQ(group.features()->size(), 1);
  EXPECT_EQ(*group.features()->at(0).featureId(), 42);
  EXPECT_TRUE(
      group.features()->at(0).metadata()->encoding()->jagged().has_value());
}

TEST_F(MetadataBuilderTest, featureGroupMultipleElements) {
  auto col = FeatureGroup()
                 .addFeature(
                     1,
                     JaggedFeature()
                         .combinedOutput()
                         .featureIds({1})
                         .valueEncoding(DenseFeature())
                         .build())
                 .addFeature(
                     2,
                     JaggedFeature()
                         .valueEncoding(DenseFeature())
                         .dictOutput()
                         .featureIds({2})
                         .build())
                 .build();

  const auto& group = *col.encoding()->group();
  ASSERT_EQ(group.features()->size(), 2);
  EXPECT_EQ(*group.features()->at(0).featureId(), 1);
  EXPECT_EQ(*group.features()->at(1).featureId(), 2);
}

TEST_F(MetadataBuilderTest, featureGroupBuildOnce) {
  auto builder = FeatureGroup().addFeature(
      1, JaggedFeature().valueEncoding(DenseFeature()).build());
  builder.build();
  EXPECT_THROW(builder.build(), facebook::a11::Error);
}

// --- EncodingMetadata ---

TEST_F(MetadataBuilderTest, encodingMetadataMultipleColumns) {
  auto meta = EncodingMetadata()
                  .addColumn(
                      "dense",
                      DenseFeature()
                          .combinedOutput()
                          .featureIds({1, 2, 3})
                          .columnMajor()
                          .build())
                  .addColumn(
                      "jagged",
                      JaggedFeature()
                          .valueEncoding(DenseFeature())
                          .dictOutput()
                          .featureIds({10, 20})
                          .build())
                  .build();

  ASSERT_EQ(meta.columns()->size(), 2);
  EXPECT_TRUE(meta.columns()->at("dense").encoding()->dense().has_value());
  EXPECT_TRUE(meta.columns()->at("jagged").encoding()->jagged().has_value());
}

// --- GenericFeature ---

TEST_F(MetadataBuilderTest, genericDefaults) {
  auto col = GenericFeature().build();
  EXPECT_TRUE(col.encoding()->generic_non_tensor_ref().has_value());
  EXPECT_EQ(*col.outputFormat(), FeatureOutputFormat::SINGLE);
  EXPECT_FALSE(col.featureIds().has_value());
}

TEST_F(MetadataBuilderTest, genericSingleWithFeatureIds) {
  auto col =
      GenericFeature().singleOutput().featureIds({100, 200, 300}).build();

  EXPECT_TRUE(col.encoding()->generic_non_tensor_ref().has_value());
  EXPECT_EQ(*col.outputFormat(), FeatureOutputFormat::SINGLE);
  EXPECT_EQ(*col.featureIds(), (std::vector<int64_t>{100, 200, 300}));
}

TEST_F(MetadataBuilderTest, genericBuildOnce) {
  auto builder = GenericFeature();
  builder.build();
  EXPECT_THROW(builder.build(), facebook::a11::Error);
}

// --- PassthroughFeature ---

TEST_F(MetadataBuilderTest, passthroughDefaults) {
  auto col = PassthroughFeature().build();
  EXPECT_TRUE(col.encoding()->passthrough_ref().has_value());
  EXPECT_EQ(*col.outputFormat(), FeatureOutputFormat::SINGLE);
  EXPECT_FALSE(col.featureIds().has_value());
}

TEST_F(MetadataBuilderTest, passthroughBuildOnce) {
  auto builder = PassthroughFeature();
  builder.build();
  EXPECT_THROW(builder.build(), facebook::a11::Error);
}

// --- WeightedStringFeature ---

TEST_F(MetadataBuilderTest, jaggedWeightedString) {
  auto col = JaggedFeature()
                 .dictOutput()
                 .featureIds({1, 2})
                 .valueEncoding(WeightedStringFeature())
                 .build();

  ASSERT_TRUE(col.encoding()->jagged_ref().has_value());
  ASSERT_TRUE(col.encoding()->jagged()->valueEncoding().has_value());
  EXPECT_TRUE(col.encoding()
                  ->jagged()
                  ->valueEncoding()
                  ->weighted_string_ref()
                  .has_value());
  EXPECT_EQ(*col.outputFormat(), FeatureOutputFormat::DICT);
  EXPECT_EQ(*col.featureIds(), (std::vector<int64_t>{1, 2}));
}

// --- EncodingMetadata ---

TEST_F(MetadataBuilderTest, encodingMetadataBuildOnce) {
  auto builder = EncodingMetadata().addColumn(
      "a", DenseFeature().combinedOutput().build());
  builder.build();
  EXPECT_THROW(builder.build(), facebook::a11::Error);
}
