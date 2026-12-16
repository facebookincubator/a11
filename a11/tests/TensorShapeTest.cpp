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

#include <memory>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/Exceptions.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

TEST(DenseMaskedShapeTest, denseShapeProperties) {
  auto dense = std::make_shared<DenseMaskedShape>(3, 1);
  EXPECT_EQ(dense->numDimensions(), 3);
  EXPECT_EQ(dense->batchDimension(), 1);
}

TEST(DenseMaskedShapeTest, denseShapeChildAtThrows) {
  auto dense = DENSE_MASKED(2, 0);
  EXPECT_THROW(dense->childAt(0), a11::Error);
}

TEST(DenseMaskedShapeTest, numDimensionsZeroThrows) {
  EXPECT_THROW(DENSE_MASKED(0, 0), a11::Error);
}

TEST(DenseMaskedShapeTest, batchDimensionEqualToNumDimensionsThrows) {
  EXPECT_THROW(DENSE_MASKED(2, 2), a11::Error);
}

TEST(DenseMaskedShapeTest, batchDimensionGreaterThanNumDimensionsThrows) {
  EXPECT_THROW(DENSE_MASKED(2, 5), a11::Error);
}

// DenseShape tests.

TEST(DenseShapeTest, properties) {
  auto shape = std::make_shared<DenseShape>(3, 1);
  EXPECT_EQ(shape->numDimensions(), 3);
  EXPECT_EQ(shape->batchDimension(), 1);
}

TEST(DenseShapeTest, childAtThrows) {
  auto shape = DENSE(2, 0);
  EXPECT_THROW(shape->childAt(0), a11::Error);
}

TEST(DenseShapeTest, numDimensionsZeroThrows) {
  EXPECT_THROW(DENSE(0, 0), a11::Error);
}

TEST(DenseShapeTest, batchDimensionEqualToNumDimensionsThrows) {
  EXPECT_THROW(DENSE(2, 2), a11::Error);
}

TEST(DenseShapeTest, batchDimensionGreaterThanNumDimensionsThrows) {
  EXPECT_THROW(DENSE(2, 5), a11::Error);
}

TEST(JaggedShapeTest, jaggedShapeChildReturnsValuesType) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto jagged = std::make_shared<JaggedShape>(valuesShape);
  EXPECT_EQ(jagged->childAt(0), valuesShape);
}

TEST(JaggedShapeTest, jaggedShapeChildAtOutOfRangeThrows) {
  auto jagged = std::make_shared<JaggedShape>(DENSE_MASKED(1, 0));
  EXPECT_THROW(jagged->childAt(1), a11::Error);
}

TEST(JaggedShapeTest, jaggedHelperCreatesValidShape) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto jagged = JAGGED(valuesShape);
  EXPECT_EQ(jagged->childAt(0), valuesShape);
}

TEST(JaggedShapeTest, hierarchicalJaggedShape) {
  // A jagged-of-jagged shape: the outer jagged holds an inner jagged whose
  // child is a dense leaf.
  auto leaf = DENSE_MASKED(1, 0);
  auto inner = JAGGED(leaf);
  auto outer = JAGGED(inner);

  // outer->childAt(0) is the inner JaggedShape.
  const auto* innerShape = as<const JaggedShape>(outer->childAt(0).get());

  // inner->childAt(0) is the dense leaf.
  const auto* leafShape =
      as<const DenseMaskedShape>(innerShape->childAt(0).get());
  EXPECT_EQ(leafShape->numDimensions(), 1);
  EXPECT_EQ(leafShape->batchDimension(), 0);
}

// DictShape tests.

TEST(DictShapeTest, construction) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto dict = DICT<int64_t>({{42, valuesShape}, {99, valuesShape}});
  EXPECT_EQ(dict->size(), 2);
  EXPECT_EQ(dict->keyAt(0), 42);
  EXPECT_EQ(dict->keyAt(1), 99);
}

TEST(DictShapeTest, childAtReturnsCorrectShape) {
  auto denseShape = DENSE_MASKED(2, 0);
  auto jaggedShape = JAGGED(DENSE_MASKED(1, 0));
  auto dict = DICT<int64_t>({{1, denseShape}, {2, jaggedShape}});

  EXPECT_EQ(dict->childAt(0), denseShape);
  EXPECT_EQ(dict->childAt(1), jaggedShape);
}

TEST(DictShapeTest, childAtOutOfRangeThrows) {
  auto dict = DICT<int64_t>({{1, DENSE_MASKED(1, 0)}});
  EXPECT_THROW(dict->childAt(1), a11::Error);
  EXPECT_THROW(dict->keyAt(1), a11::Error);
}

TEST(DictShapeTest, emptyDict) {
  auto dict = DICT<int64_t>({});
  EXPECT_EQ(dict->size(), 0);
  EXPECT_THROW(dict->childAt(0), a11::Error);
}

TEST(DictShapeTest, heterogeneousValueShapes) {
  auto dense = DENSE_MASKED(2, 1);
  auto jagged = JAGGED(DENSE_MASKED(1, 0));
  auto noMask = DENSE(1, 0);
  auto dict = DICT<int64_t>({{10, dense}, {20, jagged}, {30, noMask}});

  EXPECT_EQ(dict->size(), 3);

  const auto* child0 = as<const DenseMaskedShape>(dict->childAt(0).get());
  EXPECT_EQ(child0->numDimensions(), 2);

  as<const JaggedShape>(dict->childAt(1).get());

  as<const DenseShape>(dict->childAt(2).get());
}

TEST(StringDictShapeTest, construction) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto dict = DICT<std::string>({{"foo", valuesShape}, {"bar", valuesShape}});
  EXPECT_EQ(dict->size(), 2);
  EXPECT_EQ(dict->keyAt(0), "foo");
  EXPECT_EQ(dict->keyAt(1), "bar");
}

TEST(StringDictShapeTest, childAtReturnsCorrectShape) {
  auto denseShape = DENSE_MASKED(2, 0);
  auto jaggedShape = JAGGED(DENSE_MASKED(1, 0));
  auto dict =
      DICT<std::string>({{"dense", denseShape}, {"jagged", jaggedShape}});

  EXPECT_EQ(dict->childAt(0), denseShape);
  EXPECT_EQ(dict->childAt(1), jaggedShape);
}

// DenseWeightedShape tests.

TEST(DenseWeightedShapeTest, properties) {
  auto shape = DENSE_WEIGHTED(2, 0);
  EXPECT_EQ(shape->numDimensions(), 2);
  EXPECT_EQ(shape->batchDimension(), 0);
}

TEST(DenseWeightedShapeTest, childAtThrows) {
  auto shape = DENSE_WEIGHTED(2, 0);
  EXPECT_THROW(shape->childAt(0), a11::Error);
}

TEST(DenseWeightedShapeTest, numDimensionsZeroThrows) {
  EXPECT_THROW(DENSE_WEIGHTED(0, 0), a11::Error);
}

TEST(DenseWeightedShapeTest, batchDimensionOutOfRangeThrows) {
  EXPECT_THROW(DENSE_WEIGHTED(2, 2), a11::Error);
}

// Shape equality tests — each dense shape subtype is distinct even with the
// same dimensions and batch dimension.

TEST(ShapeEqualityTest, sameTypeEquals) {
  EXPECT_TRUE(DENSE_MASKED(2, 0)->equals(*DENSE_MASKED(2, 0)));
  EXPECT_TRUE(DENSE(2, 0)->equals(*DENSE(2, 0)));
  EXPECT_TRUE(DENSE_WEIGHTED(2, 0)->equals(*DENSE_WEIGHTED(2, 0)));
}

TEST(ShapeEqualityTest, differentDimensionsNotEqual) {
  EXPECT_FALSE(DENSE_MASKED(2, 0)->equals(*DENSE_MASKED(3, 0)));
  EXPECT_FALSE(DENSE(1, 0)->equals(*DENSE(2, 0)));
  EXPECT_FALSE(DENSE_WEIGHTED(2, 0)->equals(*DENSE_WEIGHTED(2, 1)));
}

TEST(ShapeEqualityTest, denseTypesAreDistinct) {
  // DenseMaskedShape, DenseShape, and DenseWeightedShape with identical
  // dimensions must not compare equal — they represent structurally different
  // tensor types (with mask, without mask, with weights).
  EXPECT_FALSE(DENSE_MASKED(2, 0)->equals(*DENSE(2, 0)));
  EXPECT_FALSE(DENSE_MASKED(2, 0)->equals(*DENSE_WEIGHTED(2, 0)));
  EXPECT_FALSE(DENSE(2, 0)->equals(*DENSE_WEIGHTED(2, 0)));
}

TEST(ShapeEqualityTest, jaggedEquality) {
  EXPECT_TRUE(JAGGED(DENSE_MASKED(1, 0))->equals(*JAGGED(DENSE_MASKED(1, 0))));
  EXPECT_FALSE(JAGGED(DENSE_MASKED(1, 0))->equals(*JAGGED(DENSE(1, 0))));
}

TEST(ShapeEqualityTest, crossFamilyNotEqual) {
  EXPECT_FALSE(DENSE_MASKED(1, 0)->equals(*JAGGED(DENSE_MASKED(1, 0))));
  EXPECT_FALSE(DENSE(1, 0)->equals(*JAGGED(DENSE(1, 0))));
}

} // namespace
} // namespace facebook::a11
