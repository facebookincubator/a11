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
#include <span>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

const auto kShape = DEDUP(DENSE_MASKED(1, 0));

TensorPtr makeDenseValues(at::Tensor tensor) {
  auto mask = at::ones_like(tensor, at::kBool);
  return std::make_shared<DenseMaskedTensor>(
      std::move(tensor), std::move(mask), 0);
}

TEST(DedupTensorTest, construction) {
  auto rawValues = at::tensor({10, 20, 30}, at::kLong);
  auto values = makeDenseValues(rawValues);
  auto indices = at::tensor({0, 1, 2, 0, 1}, at::kLong);
  DedupTensor dedup(kShape, values, indices);

  EXPECT_EQ(dedup.values(), values);
  EXPECT_TRUE(dedup.indices().equal(indices));
  EXPECT_EQ(dedup.batchSize(), 5);
}

TEST(DedupTensorTest, shapeIsDedupShape) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shape = DEDUP(valuesShape);
  auto values = makeDenseValues(at::tensor({1.0f, 2.0f, 3.0f}));
  auto indices = at::tensor({0, 1, 2}, at::kLong);
  DedupTensor dedup(shape, values, indices);

  const auto* dedupShape = as<const DedupShape>(dedup.shape().get());
  EXPECT_EQ(dedupShape->childAt(0), valuesShape);
}

TEST(DedupTensorTest, constructionInferredShape) {
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto indices = at::tensor({0, 2, 1}, at::kLong);
  DedupTensor dedup(values, indices);

  EXPECT_EQ(dedup.values(), values);
  EXPECT_TRUE(dedup.indices().equal(indices));

  const auto* dedupShape = as<const DedupShape>(dedup.shape().get());
  const auto* denseChild =
      as<const DenseMaskedShape>(dedupShape->childAt(0).get());
  EXPECT_EQ(denseChild->numDimensions(), 1);
  EXPECT_EQ(denseChild->batchDimension(), 0);
}

TEST(DedupTensorTest, cat) {
  auto values1 = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto indices1 = at::tensor({0, 1, 0}, at::kLong);
  auto dedup1 = std::make_shared<DedupTensor>(kShape, values1, indices1);

  auto values2 = makeDenseValues(at::tensor({30, 40}, at::kLong));
  auto indices2 = at::tensor({1, 0}, at::kLong);
  auto dedup2 = std::make_shared<DedupTensor>(kShape, values2, indices2);

  auto result = dedup1->cat(dedup2);
  const auto* resultDedup = as<const DedupTensor>(result.get());

  const auto* resultValues =
      as<const DenseMaskedTensor>(resultDedup->values().get());

  auto expectedValues = at::tensor({10, 20, 30, 40}, at::kLong);
  auto expectedIndices = at::tensor({0, 1, 0, 3, 2}, at::kLong);
  EXPECT_TRUE(resultValues->tensor().equal(expectedValues));
  EXPECT_TRUE(resultDedup->indices().equal(expectedIndices));
}

TEST(DedupTensorTest, catSharedValues) {
  // When inputs share the same values_ TensorPtr (e.g. from per-row slices
  // of a single source DedupTensor), cat must NOT duplicate the values
  // tensor — it should reuse the single shared values and just concatenate
  // the indices.  This avoids O(N^2) blow-up when reconstructing a
  // DedupTensor from N single-row slices.
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto src = std::make_shared<DedupTensor>(
      kShape, values, at::tensor({0, 1, 2, 1, 0}, at::kLong));

  // Slice the source into 5 single-row pieces (each shares values_).
  std::vector<TensorPtr> slices;
  slices.reserve(5);
  for (int64_t i = 0; i < 5; ++i) {
    slices.push_back(src->slice(i, 1));
  }

  // Cat them back together via the loop pattern used by verifySliceBoundary.
  TensorPtr reconstructed = slices[0];
  for (size_t i = 1; i < slices.size(); ++i) {
    reconstructed = reconstructed->cat(slices[i]);
  }

  const auto* result = as<const DedupTensor>(reconstructed.get());
  const auto* resultValues =
      as<const DenseMaskedTensor>(result->values().get());

  // Values are NOT duplicated — output has the same 3 unique values as input.
  EXPECT_EQ(resultValues->tensor().size(0), 3);
  EXPECT_TRUE(
      resultValues->tensor().equal(at::tensor({10, 20, 30}, at::kLong)));
  // Indices preserve the original mapping; no shifting needed.
  EXPECT_TRUE(result->indices().equal(at::tensor({0, 1, 2, 1, 0}, at::kLong)));
}

TEST(DedupTensorTest, indicesNonInt64Throws) {
  auto values = makeDenseValues(at::tensor({1.0f, 2.0f, 3.0f}));
  auto indices = at::tensor({0}, at::kInt);

  EXPECT_THROW(DedupTensor(kShape, values, indices), a11::Error);
}

TEST(DedupTensorTest, nullValuesThrows) {
  auto indices = at::tensor({0}, at::kLong);

  EXPECT_THROW(DedupTensor(kShape, nullptr, indices), a11::Error);
}

TEST(DedupTensorTest, indicesNon1DThrows) {
  auto values = makeDenseValues(at::tensor({1.0f, 2.0f}));
  auto indices = at::tensor({0, 1, 0, 1}, at::kLong).reshape({2, 2});

  EXPECT_THROW(DedupTensor(kShape, values, indices), a11::Error);
}

TEST(DedupTensorTest, emptyBatch) {
  auto values = makeDenseValues(at::zeros({0}, at::kLong));
  auto indices = at::zeros({0}, at::kLong);
  DedupTensor dedup(kShape, values, indices);

  EXPECT_EQ(dedup.batchSize(), 0);
  EXPECT_EQ(dedup.indices().size(0), 0);
}

TEST(DedupTensorTest, toIValueReturnsTuple) {
  auto rawValues = at::tensor({10, 20}, at::kLong);
  auto values = makeDenseValues(rawValues);
  auto indices = at::tensor({0, 1, 0}, at::kLong);
  DedupTensor dedup(values, indices);

  auto result = dedup.toIValue();

  ASSERT_TRUE(result.isTuple());
  auto tuple = result.toTuple();
  ASSERT_EQ(tuple->elements().size(), 3);

  // First element is the tag.
  EXPECT_EQ(tuple->elements()[0].toStringRef(), "DEDUP");

  // Third element is the indices tensor.
  EXPECT_TRUE(tuple->elements()[2].toTensor().equal(indices));
}

// Nested dedup tensor tests.

TEST(DedupTensorTest, nestedJaggedValues) {
  // Dedup tensor whose values are JaggedTensors.
  // 2 unique jagged rows, 4 batch rows referencing them.
  auto jaggedValues =
      makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto jaggedOffsets = at::tensor({0, 3}, at::kInt);
  auto jagged = std::make_shared<JaggedTensor>(jaggedValues, jaggedOffsets);

  auto indices = at::tensor({0, 1, 0, 1}, at::kLong);
  DedupTensor dedup(jagged, indices);

  EXPECT_EQ(dedup.batchSize(), 4);

  const auto* dedupShape = as<const DedupShape>(dedup.shape().get());
  const auto* childJagged = as<const JaggedShape>(dedupShape->childAt(0).get());
  EXPECT_TRUE(childJagged != nullptr);

  const auto* innerJagged = as<const JaggedTensor>(dedup.values().get());
  EXPECT_EQ(innerJagged->batchSize(), 2);
  EXPECT_TRUE(innerJagged->offsets().equal(jaggedOffsets));
}

TEST(DedupTensorTest, nestedJaggedCat) {
  // Cat two dedup tensors with jagged values.
  auto jaggedValues1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto jagged1 = std::make_shared<JaggedTensor>(
      jaggedValues1, at::tensor({0, 1}, at::kInt));

  auto jaggedValues2 = makeDenseValues(at::tensor({40, 50}, at::kLong));
  auto jagged2 =
      std::make_shared<JaggedTensor>(jaggedValues2, at::tensor({0}, at::kInt));

  auto shape = DEDUP(JAGGED(DENSE_MASKED(1, 0)));
  auto dedup1 = std::make_shared<DedupTensor>(
      shape, jagged1, at::tensor({0, 1}, at::kLong));
  auto dedup2 = std::make_shared<DedupTensor>(
      shape, jagged2, at::tensor({0, 0}, at::kLong));

  auto result = dedup1->cat(dedup2);
  const auto* resultDedup = as<const DedupTensor>(result.get());

  // Indices: dedup1 had 2 unique values, so dedup2 indices [0,0] become [2,2].
  auto expectedIndices = at::tensor({0, 1, 2, 2}, at::kLong);
  EXPECT_TRUE(resultDedup->indices().equal(expectedIndices));
  EXPECT_EQ(resultDedup->batchSize(), 4);

  const auto* resultJagged =
      as<const JaggedTensor>(resultDedup->values().get());
  EXPECT_EQ(resultJagged->batchSize(), 3);
}

TEST(DedupTensorTest, nestedDedupValues) {
  // Dedup tensor whose values are themselves DedupTensors (dedup of dedup).
  auto innerDenseValues = makeDenseValues(at::tensor({100, 200}, at::kLong));
  auto innerIndices = at::tensor({0, 1, 0}, at::kLong);
  auto innerDedup =
      std::make_shared<DedupTensor>(innerDenseValues, innerIndices);

  // Outer dedup: 2 unique inner-dedup rows, 4 batch rows.
  auto outerIndices = at::tensor({0, 0, 0, 0}, at::kLong);

  // Only 1 unique value (the innerDedup), all 4 rows point to it.
  auto singleInnerValues = makeDenseValues(at::tensor({100, 200}, at::kLong));
  auto singleInnerDedup = std::make_shared<DedupTensor>(
      singleInnerValues, at::tensor({0, 1, 0}, at::kLong));

  auto outerShape = DEDUP(DEDUP(DENSE_MASKED(1, 0)));
  // 1 unique value, 4 rows pointing to index 0.
  DedupTensor outer(
      outerShape, singleInnerDedup, at::tensor({0, 0, 0, 0}, at::kLong));

  EXPECT_EQ(outer.batchSize(), 4);

  const auto* outerDedupShape = as<const DedupShape>(outer.shape().get());
  const auto* innerDedupShape =
      as<const DedupShape>(outerDedupShape->childAt(0).get());
  const auto* leafDenseMaskedShape =
      as<const DenseMaskedShape>(innerDedupShape->childAt(0).get());
  EXPECT_EQ(leafDenseMaskedShape->numDimensions(), 1);
}

TEST(DedupTensorTest, nestedDedupCat) {
  // Cat two dedup-of-dedup tensors.
  auto innerValues1 = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto inner1 = std::make_shared<DedupTensor>(
      innerValues1, at::tensor({0, 1}, at::kLong));

  auto innerValues2 = makeDenseValues(at::tensor({30}, at::kLong));
  auto inner2 = std::make_shared<DedupTensor>(
      innerValues2, at::tensor({0, 0}, at::kLong));

  auto shape = DEDUP(DEDUP(DENSE_MASKED(1, 0)));
  auto outer1 =
      std::make_shared<DedupTensor>(shape, inner1, at::tensor({0}, at::kLong));
  auto outer2 =
      std::make_shared<DedupTensor>(shape, inner2, at::tensor({0}, at::kLong));

  auto result = outer1->cat(outer2);
  const auto* resultDedup = as<const DedupTensor>(result.get());

  // outer1 had 1 unique value (batchSize of inner1 is 2, via indices size).
  // Wait — batchSize of inner1 is indices_.size(0) = 2. So shift = 2.
  // But that's the inner dedup's batchSize, not the number of unique values
  // in the outer. The outer dedup's values_ is inner1 whose batchSize()=2.
  // So outer2 indices [0] become [0 + 2] = [2].
  // But inner2 batchSize is also 2 (indices size). After cat, inner cat
  // produces batchSize 4.
  auto expectedIndices = at::tensor({0, 2}, at::kLong);
  EXPECT_TRUE(resultDedup->indices().equal(expectedIndices));
  EXPECT_EQ(resultDedup->batchSize(), 2);

  const auto* innerResult = as<const DedupTensor>(resultDedup->values().get());
  EXPECT_EQ(innerResult->batchSize(), 4);
}

TEST(DedupTensorTest, nestedDenseNoMaskValues) {
  // Dedup tensor with DenseTensor values.
  auto rawValues = at::tensor({1.0f, 2.0f, 3.0f});
  auto values = std::make_shared<DenseTensor>(rawValues, 0);
  auto indices = at::tensor({0, 2, 1, 0}, at::kLong);
  DedupTensor dedup(values, indices);

  EXPECT_EQ(dedup.batchSize(), 4);

  const auto* dedupShape = as<const DedupShape>(dedup.shape().get());
  const auto* childShape = as<const DenseShape>(dedupShape->childAt(0).get());
  EXPECT_EQ(childShape->numDimensions(), 1);
}

TEST(DedupTensorTest, nestedJaggedToIValue) {
  // Verify toIValue serialization with nested jagged values.
  auto jaggedValues = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  auto jagged = std::make_shared<JaggedTensor>(
      jaggedValues, at::tensor({0, 2}, at::kInt));

  auto indices = at::tensor({0, 1, 0}, at::kLong);
  DedupTensor dedup(jagged, indices);

  auto result = dedup.toIValue();
  auto tuple = result.toTuple();
  ASSERT_EQ(tuple->elements().size(), 3);

  // Tag is DEDUP.
  EXPECT_EQ(tuple->elements()[0].toStringRef(), "DEDUP");

  // Second element is the jagged values' toIValue (tagged tuple).
  auto jaggedIValue = tuple->elements()[1].toTuple();
  EXPECT_EQ(jaggedIValue->elements()[0].toStringRef(), "JAGGED");

  // Third element is the indices tensor.
  EXPECT_TRUE(tuple->elements()[2].toTensor().equal(indices));
}

TEST(DedupTensorTest, catSpan) {
  auto v1 = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto d1 =
      std::make_shared<DedupTensor>(kShape, v1, at::tensor({0, 1}, at::kLong));

  auto v2 = makeDenseValues(at::tensor({30}, at::kLong));
  auto d2 =
      std::make_shared<DedupTensor>(kShape, v2, at::tensor({0, 0}, at::kLong));

  auto v3 = makeDenseValues(at::tensor({40, 50}, at::kLong));
  auto d3 =
      std::make_shared<DedupTensor>(kShape, v3, at::tensor({1, 0}, at::kLong));

  std::vector<TensorPtr> others = {d2, d3};
  auto result = d1->cat(std::span<const TensorPtr>(others));
  const auto* rd = as<const DedupTensor>(result.get());
  EXPECT_EQ(rd->batchSize(), 6);
}

} // namespace
} // namespace facebook::a11
