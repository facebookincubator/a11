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
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

TensorPtr makeDenseValues(at::Tensor tensor) {
  auto mask = at::ones_like(tensor, at::kBool);
  return std::make_shared<DenseMaskedTensor>(
      std::move(tensor), std::move(mask), 0);
}

TEST(DictTensorTest, construction) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shape = DICT<int64_t>({{1, valuesShape}, {2, valuesShape}});

  auto v1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({40, 50, 60}, at::kLong));
  DictIntTensor dict(shape, {{1, v1}, {2, v2}});

  EXPECT_EQ(dict.size(), 2);
  EXPECT_EQ(dict.valueAt(0), v1);
  EXPECT_EQ(dict.valueAt(1), v2);
}

TEST(DictTensorTest, sizeAndKeyAccess) {
  auto shape = DICT<int64_t>(
      {{42, DENSE_MASKED(1, 0)},
       {99, DENSE_MASKED(1, 0)},
       {7, DENSE_MASKED(1, 0)}});

  auto v1 = makeDenseValues(at::tensor({1.0f}));
  auto v2 = makeDenseValues(at::tensor({2.0f}));
  auto v3 = makeDenseValues(at::tensor({3.0f}));
  DictIntTensor dict(shape, {{42, v1}, {99, v2}, {7, v3}});

  EXPECT_EQ(dict.size(), 3);
  EXPECT_EQ(dict.keyAt(0), 42);
  EXPECT_EQ(dict.keyAt(1), 99);
  EXPECT_EQ(dict.keyAt(2), 7);
}

TEST(DictTensorTest, cat) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shape = DICT<int64_t>({{1, valuesShape}, {2, valuesShape}});

  auto v1a = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto v2a = makeDenseValues(at::tensor({30, 35}, at::kLong));
  auto dictA = std::make_shared<DictIntTensor>(
      shape, std::vector<DictIntTensor::TEntry>{{1, v1a}, {2, v2a}});

  auto v1b = makeDenseValues(at::tensor({40, 50, 60}, at::kLong));
  auto v2b = makeDenseValues(at::tensor({70, 80, 90}, at::kLong));
  auto dictB = std::make_shared<DictIntTensor>(
      shape, std::vector<DictIntTensor::TEntry>{{1, v1b}, {2, v2b}});

  auto result = dictA->cat(dictB);
  const auto* resultDict = as<const DictIntTensor>(result.get());
  EXPECT_EQ(resultDict->size(), 2);
  EXPECT_EQ(resultDict->keyAt(0), 1);
  EXPECT_EQ(resultDict->keyAt(1), 2);

  const auto* resultV1 =
      as<const DenseMaskedTensor>(resultDict->valueAt(0).get());
  auto expectedV1 = at::tensor({10, 20, 40, 50, 60}, at::kLong);
  EXPECT_TRUE(resultV1->tensor().equal(expectedV1));

  const auto* resultV2 =
      as<const DenseMaskedTensor>(resultDict->valueAt(1).get());
  auto expectedV2 = at::tensor({30, 35, 70, 80, 90}, at::kLong);
  EXPECT_TRUE(resultV2->tensor().equal(expectedV2));
}

TEST(DictTensorTest, catKeyMismatchThrows) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shapeA = DICT<int64_t>({{1, valuesShape}});
  auto shapeB = DICT<int64_t>({{2, valuesShape}});

  auto v = makeDenseValues(at::tensor({1.0f}));
  auto dictA = std::make_shared<DictIntTensor>(
      shapeA, std::vector<DictIntTensor::TEntry>{{1, v}});
  auto dictB = std::make_shared<DictIntTensor>(
      shapeB, std::vector<DictIntTensor::TEntry>{{2, v}});

  EXPECT_THROW(dictA->cat(dictB), a11::Error);
}

TEST(DictTensorTest, catDifferentSizeThrows) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shapeA = DICT<int64_t>({{1, valuesShape}, {2, valuesShape}});
  auto shapeB = DICT<int64_t>({{1, valuesShape}});

  auto v = makeDenseValues(at::tensor({1.0f}));
  auto dictA = std::make_shared<DictIntTensor>(
      shapeA, std::vector<DictIntTensor::TEntry>{{1, v}, {2, v}});
  auto dictB = std::make_shared<DictIntTensor>(
      shapeB, std::vector<DictIntTensor::TEntry>{{1, v}});

  EXPECT_THROW(dictA->cat(dictB), a11::Error);
}

TEST(DictTensorTest, catKeyOrderMismatchThrows) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto first = std::make_shared<DictIntTensor>(
      DICT<int64_t>({{1, valuesShape}, {2, valuesShape}}),
      std::vector<DictIntTensor::TEntry>{
          {1, makeDenseValues(at::tensor({1}))},
          {2, makeDenseValues(at::tensor({2}))}});
  auto second = std::make_shared<DictIntTensor>(
      DICT<int64_t>({{2, valuesShape}, {1, valuesShape}}),
      std::vector<DictIntTensor::TEntry>{
          {2, makeDenseValues(at::tensor({3}))},
          {1, makeDenseValues(at::tensor({4}))}});

  EXPECT_THROW(first->cat(second), a11::Error);
}

TEST(DictTensorTest, emptyDict) {
  auto shape = DICT<int64_t>({});
  DictIntTensor dict(shape, {});

  EXPECT_EQ(dict.size(), 0);
  EXPECT_THROW(dict.keyAt(0), a11::Error);
  EXPECT_THROW(dict.valueAt(0), a11::Error);
}

TEST(DictTensorTest, explicitBatchRejectsUnequalChildBatchSizes) {
  auto values = makeDenseValues(at::tensor({10, 20}, at::kLong));

  EXPECT_THROW(DictIntTensor({{1, values}}, 3), a11::Error);
}

TEST(DictTensorTest, inferredConstructorRejectsUnequalChildBatchSizes) {
  auto twoRows = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto oneRow = makeDenseValues(at::tensor({30}, at::kLong));

  EXPECT_THROW(DictIntTensor({{1, twoRows}, {2, oneRow}}), a11::Error);
}

TEST(DictTensorTest, emptyDictPreservesExplicitBatchThroughSlice) {
  DictIntTensor dict(std::vector<DictIntTensor::TEntry>{}, 3);

  EXPECT_EQ(dict.batchSize(), 3);
  auto sliced = dict.slice(1, 2);
  EXPECT_EQ(as<const DictIntTensor>(sliced.get())->batchSize(), 2);
}

TEST(DictTensorTest, rejectsNegativeExplicitBatchSize) {
  EXPECT_THROW(
      DictIntTensor(std::vector<DictIntTensor::TEntry>{}, -1), a11::Error);
}

TEST(DictTensorTest, catUsesExplicitOuterBatch) {
  auto first = std::make_shared<DictIntTensor>(
      std::vector<DictIntTensor::TEntry>{
          {1, makeDenseValues(at::tensor({10, 20}, at::kLong))}},
      2);
  auto second = std::make_shared<DictIntTensor>(
      std::vector<DictIntTensor::TEntry>{
          {1, makeDenseValues(at::tensor({30, 40, 50}, at::kLong))}},
      3);

  auto result = first->cat(second);
  const auto* dict = as<const DictIntTensor>(result.get());
  EXPECT_EQ(dict->batchSize(), 5);
  EXPECT_EQ(dict->valueAt(0)->batchSize(), 5);
}

TEST(DictTensorTest, catEmptyDictsSumsExplicitOuterBatches) {
  auto first =
      std::make_shared<DictIntTensor>(std::vector<DictIntTensor::TEntry>{}, 2);
  auto second =
      std::make_shared<DictIntTensor>(std::vector<DictIntTensor::TEntry>{}, 3);

  auto result = first->cat(second);
  const auto* dict = as<const DictIntTensor>(result.get());
  EXPECT_EQ(dict->batchSize(), 5);
  EXPECT_EQ(dict->size(), 0);
}

TEST(DictTensorTest, entryCountMismatchThrows) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shape = DICT<int64_t>({{1, valuesShape}, {2, valuesShape}});

  auto v = makeDenseValues(at::tensor({1.0f}));

  EXPECT_THROW(DictIntTensor(shape, {{1, v}}), a11::Error);
}

TEST(DictTensorTest, keyOrderMismatchThrows) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shape = DICT<int64_t>({{1, valuesShape}, {2, valuesShape}});

  auto v = makeDenseValues(at::tensor({1.0f}));

  // Keys in reverse order compared to shape.
  EXPECT_THROW(DictIntTensor(shape, {{2, v}, {1, v}}), a11::Error);
}

TEST(DictTensorTest, collateThrows) {
  auto shape = DICT<int64_t>({{1, DENSE_MASKED(1, 0)}});
  auto v = makeDenseValues(at::tensor({1.0f}));
  DictIntTensor dict(shape, {{1, v}});

  EXPECT_THROW(dict.collate(), a11::Error);
}

TEST(DictTensorTest, catWithJaggedValues) {
  // DictTensor entries can hold JaggedTensors (the sequence feature use case).
  auto innerShape = JAGGED(DENSE_MASKED(1, 0));
  auto shape = DICT<int64_t>({{100, innerShape}});

  auto values1 = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  auto offsets1 = at::tensor({0, 1}, at::kInt);
  auto jagged1 = std::make_shared<JaggedTensor>(values1, offsets1);
  auto dictA = std::make_shared<DictIntTensor>(
      shape, std::vector<DictIntTensor::TEntry>{{100, jagged1}});

  auto values2 = makeDenseValues(at::tensor({4, 5}, at::kLong));
  auto offsets2 = at::tensor({0, 0}, at::kInt);
  auto jagged2 = std::make_shared<JaggedTensor>(values2, offsets2);
  auto dictB = std::make_shared<DictIntTensor>(
      shape, std::vector<DictIntTensor::TEntry>{{100, jagged2}});

  auto result = dictA->cat(dictB);
  const auto* resultDict = as<const DictIntTensor>(result.get());
  EXPECT_EQ(resultDict->size(), 1);
  EXPECT_EQ(resultDict->keyAt(0), 100);

  const auto* resultJagged =
      as<const JaggedTensor>(resultDict->valueAt(0).get());

  const auto* resultValues =
      as<const DenseMaskedTensor>(resultJagged->values().get());
  auto expectedValues = at::tensor({1, 2, 3, 4, 5}, at::kLong);
  EXPECT_TRUE(resultValues->tensor().equal(expectedValues));

  auto expectedOffsets = at::tensor({0, 1, 3, 3}, at::kInt);
  EXPECT_TRUE(resultJagged->offsets().equal(expectedOffsets));
}

TEST(DictTensorTest, shapeIsDictShape) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shape = DICT<int64_t>({{5, valuesShape}});
  auto v = makeDenseValues(at::tensor({1.0f}));
  DictIntTensor dict(shape, {{5, v}});

  const auto* dictShape = as<const DictShape<int64_t>>(dict.shape().get());
  EXPECT_EQ(dictShape->size(), 1);
  EXPECT_EQ(dictShape->keyAt(0), 5);
  EXPECT_EQ(dictShape->childAt(0), valuesShape);
}

TEST(DictTensorTest, constructionInferShape) {
  auto v1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({40, 50, 60}, at::kLong));
  DictIntTensor dict({{1, v1}, {2, v2}});

  EXPECT_EQ(dict.size(), 2);
  EXPECT_EQ(dict.keyAt(0), 1);
  EXPECT_EQ(dict.keyAt(1), 2);
  EXPECT_EQ(dict.valueAt(0), v1);
  EXPECT_EQ(dict.valueAt(1), v2);

  // Verify the inferred shape matches the entries.
  const auto* dictShape = as<const DictShape<int64_t>>(dict.shape().get());
  EXPECT_EQ(dictShape->size(), 2);
  EXPECT_EQ(dictShape->keyAt(0), 1);
  EXPECT_EQ(dictShape->keyAt(1), 2);
  EXPECT_EQ(dictShape->childAt(0), v1->shape());
  EXPECT_EQ(dictShape->childAt(1), v2->shape());
}

TEST(DictTensorTest, getByKey) {
  auto v1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({30, 40, 50}, at::kLong));
  auto v3 = makeDenseValues(at::tensor({60, 70, 80}, at::kLong));
  DictIntTensor dict({{100, v1}, {200, v2}, {300, v3}});

  EXPECT_EQ(dict.get(100), v1);
  EXPECT_EQ(dict.get(200), v2);
  EXPECT_EQ(dict.get(300), v3);
}

TEST(DictTensorTest, getByKeyNotFound) {
  auto v = makeDenseValues(at::tensor({1.0f}));
  DictIntTensor dict({{42, v}});

  EXPECT_EQ(dict.get(99), nullptr);
  EXPECT_EQ(dict.get(0), nullptr);
}

TEST(DictTensorTest, getByKeyEmpty) {
  DictIntTensor dict({});

  EXPECT_EQ(dict.get(1), nullptr);
}

TEST(DictTensorTest, duplicateKeysThrows) {
  auto v = makeDenseValues(at::tensor({1.0f}));
  EXPECT_THROW(DictIntTensor({{1, v}, {2, v}, {1, v}}), a11::Error);
}

TEST(DictTensorTest, entryShapeMismatchThrows) {
  // DictShape expects a 2D tensor, but the entry has a 1D tensor.
  auto shape = DICT<int64_t>({{1, DENSE_MASKED(2, 0)}});
  auto v = makeDenseValues(at::tensor({1.0f}));
  EXPECT_THROW(DictIntTensor(shape, {{1, v}}), a11::Error);
}

TEST(DictTensorTest, entryShapeTypeMismatchThrows) {
  // DictShape expects DenseShape, but the entry has DenseMaskedShape
  // (with mask).
  auto shape = DICT<int64_t>({{1, DENSE(1, 0)}});
  auto v = makeDenseValues(at::tensor({1.0f}));
  EXPECT_THROW(DictIntTensor(shape, {{1, v}}), a11::Error);
}

TEST(DictTensorTest, dictTensorBaseTypeCheck) {
  auto intDict =
      std::make_shared<DictIntTensor>(std::vector<DictIntTensor::TEntry>{
          {1, makeDenseValues(at::tensor({1.0f}))}});
  auto strDict =
      std::make_shared<DictStringTensor>(std::vector<DictStringTensor::TEntry>{
          {"x", makeDenseValues(at::tensor({2.0f}))}});

  // Both implement IndexedTensorBase (key-type-agnostic access).
  TensorPtr intPtr = intDict;
  TensorPtr strPtr = strDict;

  EXPECT_TRUE(is<IndexedTensorBase>(intPtr));
  EXPECT_TRUE(is<IndexedTensorBase>(strPtr));
  EXPECT_EQ(as<const IndexedTensorBase>(intPtr)->numKeys(), 1);
  EXPECT_EQ(as<const IndexedTensorBase>(strPtr)->numKeys(), 1);

  // A non-dict tensor should not be IndexedTensorBase.
  TensorPtr dense = makeDenseValues(at::tensor({1.0f, 2.0f}));
  EXPECT_FALSE(is<IndexedTensorBase>(dense));
}

} // namespace
} // namespace facebook::a11
