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

#include <limits>
#include <memory>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/ListTensor.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

TensorPtr makeDenseValues(at::Tensor tensor) {
  auto mask = at::ones_like(tensor, at::kBool);
  return std::make_shared<DenseMaskedTensor>(
      std::move(tensor), std::move(mask), 0);
}

TensorPtr makeDenseNoMask(at::Tensor tensor) {
  return std::make_shared<DenseTensor>(std::move(tensor), 0);
}

TEST(ListTensorTest, constructionExplicitShape) {
  auto shape = LIST({DENSE_MASKED(1, 0), DENSE_MASKED(2, 0)});
  auto v1 = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  auto v2 = makeDenseValues(
      at::tensor({1, 2, 3, 4, 5, 6}, at::kLong).reshape({3, 2}));
  ListTensor list(shape, {v1, v2});

  EXPECT_EQ(list.size(), 2);
  EXPECT_EQ(list.at(0), v1);
  EXPECT_EQ(list.at(1), v2);
  EXPECT_EQ(list.batchSize(), 3);
}

TEST(ListTensorTest, constructionInferShape) {
  auto v1 = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto v2 = makeDenseNoMask(at::tensor({30, 40}, at::kLong));
  ListTensor list({v1, v2});

  EXPECT_EQ(list.size(), 2);
  EXPECT_EQ(list.at(0), v1);
  EXPECT_EQ(list.at(1), v2);

  const auto* listShape = as<const ListShape>(list.shape().get());
  EXPECT_EQ(listShape->size(), 2);
  EXPECT_EQ(listShape->childAt(0), v1->shape());
  EXPECT_EQ(listShape->childAt(1), v2->shape());
}

TEST(ListTensorTest, catHomogeneous) {
  auto v1a = makeDenseValues(at::tensor({1, 2}, at::kLong));
  auto v2a = makeDenseValues(at::tensor({3, 4}, at::kLong));
  auto listA = std::make_shared<ListTensor>(std::vector<TensorPtr>{v1a, v2a});

  auto v1b = makeDenseValues(at::tensor({5, 6, 7}, at::kLong));
  auto v2b = makeDenseValues(at::tensor({8, 9, 10}, at::kLong));
  auto listB = std::make_shared<ListTensor>(std::vector<TensorPtr>{v1b, v2b});

  auto result = listA->cat(listB);
  const auto* resultList = as<const ListTensor>(result.get());
  EXPECT_EQ(resultList->size(), 2);

  const auto* r0 = as<const DenseMaskedTensor>(resultList->at(0).get());
  EXPECT_TRUE(r0->tensor().equal(at::tensor({1, 2, 5, 6, 7}, at::kLong)));

  const auto* r1 = as<const DenseMaskedTensor>(resultList->at(1).get());
  EXPECT_TRUE(r1->tensor().equal(at::tensor({3, 4, 8, 9, 10}, at::kLong)));
}

TEST(ListTensorTest, catHeterogeneous) {
  // List with a 1D and a 2D tensor — different shapes per position
  auto v1a = makeDenseNoMask(at::tensor({1, 2}, at::kLong));
  auto v2a =
      makeDenseNoMask(at::tensor({10, 20, 30, 40}, at::kLong).reshape({2, 2}));
  auto listA = std::make_shared<ListTensor>(std::vector<TensorPtr>{v1a, v2a});

  auto v1b = makeDenseNoMask(at::tensor({3}, at::kLong));
  auto v2b = makeDenseNoMask(at::tensor({50, 60}, at::kLong).reshape({1, 2}));
  auto listB = std::make_shared<ListTensor>(std::vector<TensorPtr>{v1b, v2b});

  auto result = listA->cat(listB);
  const auto* resultList = as<const ListTensor>(result.get());
  EXPECT_EQ(resultList->size(), 2);

  const auto* r0 = as<const DenseTensor>(resultList->at(0).get());
  EXPECT_TRUE(r0->tensor().equal(at::tensor({1, 2, 3}, at::kLong)));

  const auto* r1 = as<const DenseTensor>(resultList->at(1).get());
  auto expected2d =
      at::tensor({10, 20, 30, 40, 50, 60}, at::kLong).reshape({3, 2});
  EXPECT_TRUE(r1->tensor().equal(expected2d));
}

TEST(ListTensorTest, catNWay) {
  auto listA = std::make_shared<ListTensor>(
      std::vector<TensorPtr>{makeDenseValues(at::tensor({1, 2}, at::kLong))});
  auto listB = std::make_shared<ListTensor>(
      std::vector<TensorPtr>{makeDenseValues(at::tensor({3}, at::kLong))});
  auto listC = std::make_shared<ListTensor>(std::vector<TensorPtr>{
      makeDenseValues(at::tensor({4, 5, 6}, at::kLong))});

  // N-way cat via span
  std::vector<TensorPtr> others = {listB, listC};
  auto result = listA->cat(std::span<const TensorPtr>(others));
  const auto* resultList = as<const ListTensor>(result.get());
  EXPECT_EQ(resultList->size(), 1);

  const auto* r0 = as<const DenseMaskedTensor>(resultList->at(0).get());
  EXPECT_TRUE(r0->tensor().equal(at::tensor({1, 2, 3, 4, 5, 6}, at::kLong)));
}

TEST(ListTensorTest, catDifferentSizeThrows) {
  auto v = makeDenseValues(at::tensor({1.0f}));
  auto listA = std::make_shared<ListTensor>(std::vector<TensorPtr>{v, v});
  auto listB = std::make_shared<ListTensor>(std::vector<TensorPtr>{v});

  EXPECT_THROW(listA->cat(listB), a11::Error);
}

TEST(ListTensorTest, slice) {
  auto v1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({40, 50, 60}, at::kLong));
  ListTensor list({v1, v2});

  auto result = list.slice(1, 2);
  const auto* resultList = as<const ListTensor>(result.get());
  EXPECT_EQ(resultList->size(), 2);
  EXPECT_EQ(resultList->batchSize(), 2);

  const auto* r0 = as<const DenseMaskedTensor>(resultList->at(0).get());
  EXPECT_TRUE(r0->tensor().equal(at::tensor({20, 30}, at::kLong)));

  const auto* r1 = as<const DenseMaskedTensor>(resultList->at(1).get());
  EXPECT_TRUE(r1->tensor().equal(at::tensor({50, 60}, at::kLong)));
}

TEST(ListTensorTest, sliceNegativeStart) {
  auto v1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({40, 50, 60}, at::kLong));
  ListTensor list({v1, v2});

  // Negative start: -2 means start from index 1
  auto result = list.slice(-2, 2);
  const auto* resultList = as<const ListTensor>(result.get());
  EXPECT_EQ(resultList->batchSize(), 2);

  const auto* r0 = as<const DenseMaskedTensor>(resultList->at(0).get());
  EXPECT_TRUE(r0->tensor().equal(at::tensor({20, 30}, at::kLong)));

  const auto* r1 = as<const DenseMaskedTensor>(resultList->at(1).get());
  EXPECT_TRUE(r1->tensor().equal(at::tensor({50, 60}, at::kLong)));
}

TEST(ListTensorTest, sliceStartBeyondBatchThrows) {
  auto v = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  ListTensor list({v});
  EXPECT_THROW(list.slice(4, 1), a11::Error);
}

TEST(ListTensorTest, sliceLengthBeyondBatchThrows) {
  auto v = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  ListTensor list({v});
  EXPECT_THROW(list.slice(1, 3), a11::Error);
}

TEST(ListTensorTest, sliceRejectsNegativeLength) {
  ListTensor list(std::vector<TensorPtr>{}, 3);
  EXPECT_THROW(list.slice(0, -1), a11::Error);
}

TEST(ListTensorTest, sliceRejectsTooNegativeStart) {
  ListTensor list(std::vector<TensorPtr>{}, 3);
  EXPECT_THROW(list.slice(-4, 0), a11::Error);
}

TEST(ListTensorTest, sliceRejectsStartPastEnd) {
  ListTensor list(std::vector<TensorPtr>{}, 3);
  EXPECT_THROW(list.slice(4, 0), a11::Error);
}

TEST(ListTensorTest, sliceRejectsOverflowingLength) {
  ListTensor list(std::vector<TensorPtr>{}, 3);
  EXPECT_THROW(list.slice(1, std::numeric_limits<int64_t>::max()), a11::Error);
}

TEST(ListTensorTest, sliceAllowsZeroLengthAtEnd) {
  ListTensor list(std::vector<TensorPtr>{}, 3);
  auto sliced = list.slice(3, 0);
  EXPECT_EQ(as<const ListTensor>(sliced.get())->batchSize(), 0);
}

TEST(ListTensorTest, collateThrows) {
  auto v = makeDenseValues(at::tensor({1.0f}));
  ListTensor list({v});
  EXPECT_THROW(list.collate(), a11::Error);
}

TEST(ListTensorTest, emptyList) {
  auto shape = LIST({});
  ListTensor list(shape, {});

  EXPECT_EQ(list.size(), 0);
  EXPECT_EQ(list.batchSize(), 0);
  EXPECT_THROW(list.at(0), a11::Error);
}

TEST(ListTensorTest, emptyListPreservesExplicitBatchSize) {
  auto shape = LIST({});
  ListTensor list(shape, {}, 3);

  EXPECT_EQ(list.size(), 0);
  EXPECT_EQ(list.batchSize(), 3);
  EXPECT_EQ(as<const ListTensor>(list.slice(1, 2).get())->batchSize(), 2);
}

TEST(ListTensorTest, catEmptyListsSumsBatchSizes) {
  auto first = std::make_shared<ListTensor>(std::vector<TensorPtr>{}, 2);
  auto second = std::make_shared<ListTensor>(std::vector<TensorPtr>{}, 3);

  auto result = first->cat(second);
  const auto* list = as<const ListTensor>(result.get());
  EXPECT_EQ(list->size(), 0);
  EXPECT_EQ(list->batchSize(), 5);
}

TEST(ListTensorTest, rejectsNegativeBatchSize) {
  EXPECT_THROW(ListTensor(std::vector<TensorPtr>{}, -1), a11::Error);
}

TEST(ListTensorTest, atOutOfRangeThrows) {
  auto v = makeDenseValues(at::tensor({1.0f}));
  ListTensor list({v});
  EXPECT_THROW(list.at(1), a11::Error);
}

TEST(ListTensorTest, elementCountMismatchThrows) {
  auto shape = LIST({DENSE_MASKED(1, 0), DENSE_MASKED(1, 0)});
  auto v = makeDenseValues(at::tensor({1.0f}));
  EXPECT_THROW(ListTensor(shape, {v}), a11::Error);
}

TEST(ListTensorTest, elementShapeMismatchThrows) {
  auto shape = LIST({DENSE_MASKED(2, 0)});
  auto v = makeDenseValues(at::tensor({1.0f})); // 1D, not 2D
  EXPECT_THROW(ListTensor(shape, {v}), a11::Error);
}

TEST(ListTensorTest, batchSizeFromFirstElement) {
  auto v1 = makeDenseValues(at::tensor({1, 2, 3, 4, 5}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  ListTensor list({v1, v2});
  EXPECT_EQ(list.batchSize(), 5);
}

TEST(ListTensorTest, toStringBasic) {
  auto v = makeDenseValues(at::tensor({1, 2}, at::kLong));
  ListTensor list({v});
  auto str = list.toString();
  EXPECT_NE(str.find("ListTensor"), std::string::npos);
  EXPECT_NE(str.find("batchSize=2"), std::string::npos);
}

} // namespace
} // namespace facebook::a11
