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

#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/MetadataToString.h"

namespace facebook::a11::encoder {

TEST(MetadataToStringTest, null) {
  EXPECT_EQ(a11::toString(nullptr), "null");
}

TEST(MetadataToStringTest, empty) {
  ColumnMetadata col;
  EXPECT_EQ(a11::toString(col), "ColumnMetadata{encoding=<empty>}");
}

TEST(MetadataToStringTest, denseDefaults) {
  auto col = DenseFeature().combinedOutput().build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=COMBINED, "
      "encoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=ADD_MASK}}");
}

TEST(MetadataToStringTest, denseSingleFormat) {
  auto col = DenseFeature().build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{"
      "encoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=ADD_MASK}}");
}

TEST(MetadataToStringTest, denseColumnMajorNoMask) {
  auto col = DenseFeature().combinedOutput().columnMajor().noMask().build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=COMBINED, "
      "encoding=DenseFeatureMetadata{isColumnMajor=true, nullHandling=NO_MASK}}");
}

TEST(MetadataToStringTest, denseWithFeatureIds) {
  auto col = DenseFeature().combinedOutput().featureIds({10, 20, 30}).build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=COMBINED, featureIds=[10, 20, 30], "
      "encoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=ADD_MASK}}");
}

TEST(MetadataToStringTest, jaggedFlat) {
  auto col = JaggedFeature()
                 .valueEncoding(DenseFeature().addMask())
                 .dictOutput()
                 .build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=DICT, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=ADD_MASK}}}");
}

TEST(MetadataToStringTest, jaggedWeightedSkip) {
  auto col = JaggedFeature()
                 .valueEncoding(DenseFeature().weighted().skipNulls())
                 .dictOutput()
                 .build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=DICT, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{featureType=WEIGHTED, "
      "isColumnMajor=false, nullHandling=SKIP}}}");
}

TEST(MetadataToStringTest, jaggedSchemaIndexType) {
  auto col = JaggedFeature()
                 .valueEncoding(DenseFeature().skipNulls())
                 .combinedOutput()
                 .build();
  setColumnKjtIndexType(col, KjtIndexType::SCHEMA);
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=COMBINED, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=SKIP}, "
      "indexType=SCHEMA}}");
}

TEST(MetadataToStringTest, jaggedNestedEmbeddingValueType) {
  auto col =
      JaggedFeature()
          .listOutput()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding(TensorDtype::FLOAT64)))
          .build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=LIST, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{featureType=EMBEDDING, "
      "isColumnMajor=false, nullHandling=NO_MASK, valueType=FLOAT64}}}}");
}

TEST(MetadataToStringTest, jaggedNestedNoMask) {
  auto col =
      JaggedFeature()
          .dictOutput()
          .valueEncoding(JaggedFeature().valueEncoding(DenseFeature().noMask()))
          .build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=DICT, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=NO_MASK}}}}");
}

TEST(MetadataToStringTest, jaggedWithFeatureFormatCombined) {
  auto col =
      JaggedFeature().valueEncoding(DenseFeature()).combinedOutput().build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=COMBINED, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=ADD_MASK}}}");
}

TEST(MetadataToStringTest, jaggedWithFeatureIds) {
  auto col = JaggedFeature()
                 .valueEncoding(DenseFeature().addMask())
                 .dictOutput()
                 .featureIds({100, 200, 300})
                 .build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=DICT, featureIds=[100, 200, 300], "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=ADD_MASK}}}");
}

TEST(MetadataToStringTest, featureGroup) {
  auto col = FeatureGroup()
                 .addFeature(
                     42,
                     JaggedFeature()
                         .combinedOutput()
                         .valueEncoding(DenseFeature().columnMajor())
                         .build())
                 .build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{encoding=FeatureGroupMetadata{features=["
      "{featureId=42, metadata=ColumnMetadata{outputFormat=COMBINED, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{isColumnMajor=true, nullHandling=ADD_MASK}}}}"
      "]}}");
}

TEST(MetadataToStringTest, featureGroupMultipleElements) {
  auto col = FeatureGroup()
                 .addFeature(
                     10,
                     JaggedFeature()
                         .combinedOutput()
                         .valueEncoding(DenseFeature())
                         .build())
                 .addFeature(
                     20,
                     JaggedFeature()
                         .valueEncoding(DenseFeature().skipNulls())
                         .dictOutput()
                         .build())
                 .build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{encoding=FeatureGroupMetadata{features=["
      "{featureId=10, metadata=ColumnMetadata{outputFormat=COMBINED, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=ADD_MASK}}}}, "
      "{featureId=20, metadata=ColumnMetadata{outputFormat=DICT, "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=DenseFeatureMetadata{isColumnMajor=false, nullHandling=SKIP}}}}"
      "]}}");
}

TEST(MetadataToStringTest, genericSingle) {
  auto col = GenericFeature().build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{encoding=GenericNonTensorMetadata{}}");
}

TEST(MetadataToStringTest, genericSingleWithFeatureIds) {
  auto col = GenericFeature().singleOutput().featureIds({10, 20}).build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{featureIds=[10, 20], "
      "encoding=GenericNonTensorMetadata{}}");
}

TEST(MetadataToStringTest, passthrough) {
  EXPECT_EQ(
      a11::toString(PassthroughFeature().build()),
      "ColumnMetadata{encoding=PassthroughMetadata{}}");
}

TEST(MetadataToStringTest, bitmask) {
  EXPECT_EQ(
      a11::toString(
          JaggedFeature()
              .combinedOutput()
              .valueEncoding(BitmaskFeature())
              .build()),
      "ColumnMetadata{outputFormat=COMBINED, encoding=JaggedFeatureMetadata{"
      "valueEncoding=BitmaskFeatureMetadata{}}}");
}

TEST(MetadataToStringTest, topLevelWeightedString) {
  EXPECT_EQ(
      a11::toString(WeightedStringFeature().build()),
      "ColumnMetadata{encoding=WeightedStringFeatureMetadata{}}");
}

TEST(MetadataToStringTest, jaggedWeightedString) {
  auto col = JaggedFeature()
                 .dictOutput()
                 .featureIds({10})
                 .valueEncoding(WeightedStringFeature())
                 .build();
  EXPECT_EQ(
      a11::toString(col),
      "ColumnMetadata{outputFormat=DICT, featureIds=[10], "
      "encoding=JaggedFeatureMetadata{"
      "valueEncoding=WeightedStringFeatureMetadata{}}}");
}

} // namespace facebook::a11::encoder
