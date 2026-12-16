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
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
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

// --- DenseMaskedTensor slice tests ---

TEST(DenseMaskedTensorSliceTest, basic) {
  auto tensor = at::tensor({1, 2, 3, 4, 5}, at::kLong);
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  auto result = dense.slice(1, 3);
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(at::tensor({2, 3, 4}, at::kLong)));
  EXPECT_EQ(d->batchSize(), 3);
}

TEST(DenseMaskedTensorSliceTest, fullSlice) {
  auto tensor = at::tensor({1, 2, 3}, at::kLong);
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  auto result = dense.slice(0, 3);
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(tensor));
  EXPECT_TRUE(d->mask().equal(mask));
}

TEST(DenseMaskedTensorSliceTest, singleElement) {
  auto tensor = at::tensor({10, 20, 30}, at::kLong);
  auto mask = at::tensor({1, 0, 1}).to(at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  auto result = dense.slice(1, 1);
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(at::tensor({20}, at::kLong)));
  EXPECT_TRUE(d->mask().equal(at::tensor({0}).to(at::kBool)));
}

TEST(DenseMaskedTensorSliceTest, preservesMask) {
  auto tensor = at::tensor({1, 2, 3, 4}, at::kLong);
  auto mask = at::tensor({1, 0, 1, 0}).to(at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  auto result = dense.slice(0, 2);
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_TRUE(d->mask().equal(at::tensor({1, 0}).to(at::kBool)));

  auto result2 = dense.slice(2, 2);
  const auto* d2 = as<const DenseMaskedTensor>(result2.get());
  EXPECT_TRUE(d2->mask().equal(at::tensor({1, 0}).to(at::kBool)));
}

TEST(DenseMaskedTensorSliceTest, customBatchDimension) {
  // Shape [2, 6], batchDim=1 → slice along dim 1.
  auto tensor = at::arange(12, at::kLong).reshape({2, 6});
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 1);

  auto result = dense.slice(2, 3);
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(d->tensor().size(0), 2);
  EXPECT_EQ(d->tensor().size(1), 3);

  auto expected = at::tensor({2, 3, 4, 8, 9, 10}, at::kLong).reshape({2, 3});
  EXPECT_TRUE(d->tensor().equal(expected));
}

TEST(DenseMaskedTensorSliceTest, sliceThenCatRoundTrip) {
  auto tensor = at::tensor({1, 2, 3, 4, 5}, at::kLong);
  auto mask = at::tensor({1, 0, 1, 1, 0}).to(at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  auto left = dense.slice(0, 2);
  auto right = dense.slice(2, 3);
  auto result = left->cat(right);

  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(tensor));
  EXPECT_TRUE(d->mask().equal(mask));
}

TEST(DenseMaskedTensorSliceTest, negativeStart) {
  auto tensor = at::tensor({1, 2, 3, 4, 5}, at::kLong);
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  // -2 means start at index 3 (5 - 2).
  auto result = dense.slice(-2, 2);
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(at::tensor({4, 5}, at::kLong)));
  EXPECT_EQ(d->batchSize(), 2);
}

TEST(DenseMaskedTensorSliceTest, multidimensional) {
  auto tensor = at::arange(24, at::kLong).reshape({4, 2, 3});
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  auto result = dense.slice(1, 2);
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(d->tensor().size(0), 2);
  EXPECT_EQ(d->tensor().size(1), 2);
  EXPECT_EQ(d->tensor().size(2), 3);

  // Should be rows 1 and 2 of the original.
  auto expected = at::arange(6, 18, at::kLong).reshape({2, 2, 3});
  EXPECT_TRUE(d->tensor().equal(expected));
}

TEST(DenseMaskedTensorSliceTest, negativeStartEntireTensor) {
  auto tensor = at::tensor({1, 2, 3}, at::kLong);
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  auto result = dense.slice(-3, 3);
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(tensor));
}

// --- DenseTensor slice tests ---

TEST(DenseTensorSliceTest, basic) {
  auto tensor = at::tensor({10, 20, 30, 40}, at::kLong);
  DenseTensor noMask(tensor, 0);

  auto result = noMask.slice(1, 2);
  const auto* d = as<const DenseTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(at::tensor({20, 30}, at::kLong)));
}

TEST(DenseTensorSliceTest, sliceThenCatRoundTrip) {
  auto tensor = at::tensor({1, 2, 3, 4, 5, 6, 7}, at::kLong);
  DenseTensor noMask(tensor, 0);

  auto a = noMask.slice(0, 3);
  auto b = noMask.slice(3, 4);
  auto result = a->cat(b);

  const auto* d = as<const DenseTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(tensor));
}

TEST(DenseTensorSliceTest, customBatchDimension) {
  auto tensor = at::arange(12, at::kLong).reshape({3, 4});
  DenseTensor noMask(tensor, 1);

  auto result = noMask.slice(1, 2);
  const auto* d = as<const DenseTensor>(result.get());
  EXPECT_EQ(d->tensor().size(0), 3);
  EXPECT_EQ(d->tensor().size(1), 2);
}

TEST(DenseTensorSliceTest, negativeStart) {
  auto tensor = at::tensor({10, 20, 30, 40}, at::kLong);
  DenseTensor noMask(tensor, 0);

  auto result = noMask.slice(-3, 2);
  const auto* d = as<const DenseTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(at::tensor({20, 30}, at::kLong)));
}

// --- DenseWeightedTensor slice tests ---

TEST(DenseWeightedTensorSliceTest, basic) {
  auto tensor = at::tensor({1.0, 2.0, 3.0, 4.0});
  auto weights = at::tensor({0.1, 0.2, 0.3, 0.4});
  DenseWeightedTensor weighted(tensor, weights, 0);

  auto result = weighted.slice(1, 2);
  const auto* w = dynamic_cast<const DenseWeightedTensor*>(result.get());
  ASSERT_NE(w, nullptr);
  EXPECT_TRUE(w->tensor().equal(at::tensor({2.0, 3.0})));
  EXPECT_TRUE(w->weights().equal(at::tensor({0.2, 0.3})));
}

TEST(DenseWeightedTensorSliceTest, sliceThenCatRoundTrip) {
  auto tensor = at::tensor({1.0, 2.0, 3.0, 4.0, 5.0});
  auto weights = at::tensor({0.5, 0.4, 0.3, 0.2, 0.1});
  DenseWeightedTensor weighted(tensor, weights, 0);

  auto left = weighted.slice(0, 2);
  auto right = weighted.slice(2, 3);
  auto result = left->cat(right);

  const auto* w = dynamic_cast<const DenseWeightedTensor*>(result.get());
  ASSERT_NE(w, nullptr);
  EXPECT_TRUE(w->tensor().equal(tensor));
  EXPECT_TRUE(w->weights().equal(weights));
}

TEST(DenseWeightedTensorSliceTest, negativeStart) {
  auto tensor = at::tensor({1.0, 2.0, 3.0, 4.0});
  auto weights = at::tensor({0.1, 0.2, 0.3, 0.4});
  DenseWeightedTensor weighted(tensor, weights, 0);

  auto result = weighted.slice(-2, 2);
  const auto* w = dynamic_cast<const DenseWeightedTensor*>(result.get());
  ASSERT_NE(w, nullptr);
  EXPECT_TRUE(w->tensor().equal(at::tensor({3.0, 4.0})));
  EXPECT_TRUE(w->weights().equal(at::tensor({0.3, 0.4})));
}

// --- JaggedTensor slice tests ---

TEST(JaggedTensorSliceTest, basic) {
  // 4 rows: row 0 has 2 values, row 1 has 1, row 2 has 0, row 3 has 2.
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 2, 3, 3}, at::kInt);
  JaggedTensor jagged(values, offsets);

  // Slice rows [0, 2) → values [10, 20, 30], offsets [0, 2].
  auto result = jagged.slice(0, 2);
  const auto* s = as<const JaggedTensor>(result.get());
  const auto* sv = as<const DenseMaskedTensor>(s->values().get());
  EXPECT_TRUE(sv->tensor().equal(at::tensor({10, 20, 30}, at::kLong)));
  EXPECT_TRUE(s->offsets().equal(at::tensor({0, 2}, at::kInt)));
}

TEST(JaggedTensorSliceTest, middleSlice) {
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 2, 3, 3}, at::kInt);
  JaggedTensor jagged(values, offsets);

  // Slice rows [2, 4) → values [40, 50], offsets [0, 0].
  auto result = jagged.slice(2, 2);
  const auto* s = as<const JaggedTensor>(result.get());
  const auto* sv = as<const DenseMaskedTensor>(s->values().get());
  EXPECT_TRUE(sv->tensor().equal(at::tensor({40, 50}, at::kLong)));
  EXPECT_TRUE(s->offsets().equal(at::tensor({0, 0}, at::kInt)));
}

TEST(JaggedTensorSliceTest, singleRow) {
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto offsets = at::tensor({0, 2}, at::kInt);
  JaggedTensor jagged(values, offsets);

  // Slice the first row.
  auto result = jagged.slice(0, 1);
  const auto* s = as<const JaggedTensor>(result.get());
  const auto* sv = as<const DenseMaskedTensor>(s->values().get());
  EXPECT_TRUE(sv->tensor().equal(at::tensor({10, 20}, at::kLong)));
  EXPECT_TRUE(s->offsets().equal(at::tensor({0}, at::kInt)));

  // Slice the second row.
  auto result2 = jagged.slice(1, 1);
  const auto* s2 = as<const JaggedTensor>(result2.get());
  const auto* sv2 = as<const DenseMaskedTensor>(s2->values().get());
  EXPECT_TRUE(sv2->tensor().equal(at::tensor({30}, at::kLong)));
  EXPECT_TRUE(s2->offsets().equal(at::tensor({0}, at::kInt)));
}

TEST(JaggedTensorSliceTest, sliceThenCatRoundTrip) {
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 2, 3, 3}, at::kInt);
  JaggedTensor jagged(values, offsets);

  auto left = jagged.slice(0, 2);
  auto right = jagged.slice(2, 2);
  auto result = left->cat(right);

  const auto* s = as<const JaggedTensor>(result.get());
  const auto* sv = as<const DenseMaskedTensor>(s->values().get());
  EXPECT_TRUE(sv->tensor().equal(at::tensor({10, 20, 30, 40, 50}, at::kLong)));
  EXPECT_TRUE(s->offsets().equal(at::tensor({0, 2, 3, 3}, at::kInt)));
}

TEST(JaggedTensorSliceTest, allEmptyRows) {
  auto values = makeDenseValues(at::zeros({0}, at::kLong));
  auto offsets = at::tensor({0, 0, 0}, at::kInt);
  JaggedTensor jagged(values, offsets);

  auto result = jagged.slice(1, 2);
  const auto* s = as<const JaggedTensor>(result.get());
  EXPECT_EQ(s->batchSize(), 2);
  EXPECT_EQ(s->values()->batchSize(), 0);
  EXPECT_TRUE(s->offsets().equal(at::tensor({0, 0}, at::kInt)));
}

TEST(JaggedTensorSliceTest, noMaskValues) {
  auto values =
      std::make_shared<DenseTensor>(at::tensor({10, 20, 30}, at::kLong), 0);
  auto offsets = at::tensor({0, 1}, at::kInt);
  JaggedTensor jagged(values, offsets);

  auto result = jagged.slice(0, 1);
  const auto* s = as<const JaggedTensor>(result.get());
  const auto* sv = as<const DenseTensor>(s->values().get());
  EXPECT_TRUE(sv->tensor().equal(at::tensor({10}, at::kLong)));

  auto result2 = jagged.slice(1, 1);
  const auto* s2 = as<const JaggedTensor>(result2.get());
  const auto* sv2 = as<const DenseTensor>(s2->values().get());
  EXPECT_TRUE(sv2->tensor().equal(at::tensor({20, 30}, at::kLong)));
}

TEST(JaggedTensorSliceTest, negativeStart) {
  // 4 rows: row 0 has 2 values, row 1 has 1, row 2 has 0, row 3 has 2.
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 2, 3, 3}, at::kInt);
  JaggedTensor jagged(values, offsets);

  // -2 means start at row 2 (4 - 2). Rows 2 and 3: row 2 has 0 values, row 3
  // has 2.
  auto result = jagged.slice(-2, 2);
  const auto* s = as<const JaggedTensor>(result.get());
  const auto* sv = as<const DenseMaskedTensor>(s->values().get());
  EXPECT_TRUE(sv->tensor().equal(at::tensor({40, 50}, at::kLong)));
  EXPECT_TRUE(s->offsets().equal(at::tensor({0, 0}, at::kInt)));
}

// --- DedupTensor slice tests ---

TEST(DedupTensorSliceTest, basic) {
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto indices = at::tensor({0, 1, 2, 0}, at::kLong);
  DedupTensor dedup(values, indices);

  auto result = dedup.slice(1, 2);
  const auto* d = as<const DedupTensor>(result.get());
  EXPECT_TRUE(d->indices().equal(at::tensor({1, 2}, at::kLong)));
  EXPECT_EQ(d->values(), values); // Shared values pointer.
}

TEST(DedupTensorSliceTest, fullSlice) {
  auto values = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto indices = at::tensor({0, 1, 0, 1, 0}, at::kLong);
  DedupTensor dedup(values, indices);

  auto result = dedup.slice(0, 5);
  const auto* d = as<const DedupTensor>(result.get());
  EXPECT_TRUE(d->indices().equal(indices));
  EXPECT_EQ(d->values(), values);
}

TEST(DedupTensorSliceTest, singleElement) {
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto indices = at::tensor({2, 0, 1}, at::kLong);
  DedupTensor dedup(values, indices);

  auto result = dedup.slice(2, 1);
  const auto* d = as<const DedupTensor>(result.get());
  EXPECT_TRUE(d->indices().equal(at::tensor({1}, at::kLong)));
  EXPECT_EQ(d->values(), values);
}

TEST(DedupTensorSliceTest, valuesShared) {
  // Verify that all slices share the same values pointer.
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto indices = at::tensor({0, 1, 2, 0, 1, 2}, at::kLong);
  DedupTensor dedup(values, indices);

  auto s1 = dedup.slice(0, 2);
  auto s2 = dedup.slice(2, 2);
  auto s3 = dedup.slice(4, 2);

  EXPECT_EQ(as<const DedupTensor>(s1.get())->values(), values);
  EXPECT_EQ(as<const DedupTensor>(s2.get())->values(), values);
  EXPECT_EQ(as<const DedupTensor>(s3.get())->values(), values);
}

TEST(DedupTensorSliceTest, negativeStart) {
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto indices = at::tensor({0, 1, 2, 0}, at::kLong);
  DedupTensor dedup(values, indices);

  // -3 means start at index 1 (4 - 3).
  auto result = dedup.slice(-3, 2);
  const auto* d = as<const DedupTensor>(result.get());
  EXPECT_TRUE(d->indices().equal(at::tensor({1, 2}, at::kLong)));
  EXPECT_EQ(d->values(), values);
}

// --- DictTensor slice tests ---

TEST(DictTensorSliceTest, singleEntry) {
  auto v = makeDenseValues(at::tensor({10, 20, 30, 40}, at::kLong));
  DictIntTensor dict({{1, v}});

  auto result = dict.slice(1, 2);
  const auto* d = as<const DictIntTensor>(result.get());
  EXPECT_EQ(d->size(), 1);
  EXPECT_EQ(d->keyAt(0), 1);
  const auto* dv = as<const DenseMaskedTensor>(d->valueAt(0).get());
  EXPECT_TRUE(dv->tensor().equal(at::tensor({20, 30}, at::kLong)));
}

TEST(DictTensorSliceTest, multipleEntries) {
  auto v1 = makeDenseValues(at::tensor({1, 2, 3, 4}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({10, 20, 30, 40}, at::kLong));
  DictIntTensor dict({{100, v1}, {200, v2}});

  auto result = dict.slice(0, 2);
  const auto* d = as<const DictIntTensor>(result.get());
  EXPECT_EQ(d->size(), 2);
  EXPECT_EQ(d->keyAt(0), 100);
  EXPECT_EQ(d->keyAt(1), 200);

  const auto* dv1 = as<const DenseMaskedTensor>(d->valueAt(0).get());
  EXPECT_TRUE(dv1->tensor().equal(at::tensor({1, 2}, at::kLong)));
  const auto* dv2 = as<const DenseMaskedTensor>(d->valueAt(1).get());
  EXPECT_TRUE(dv2->tensor().equal(at::tensor({10, 20}, at::kLong)));
}

TEST(DictTensorSliceTest, sliceThenCatRoundTrip) {
  auto v1 = makeDenseValues(at::tensor({1, 2, 3, 4, 5}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  DictIntTensor dict({{1, v1}, {2, v2}});

  auto left = dict.slice(0, 2);
  auto mid = dict.slice(2, 2);
  auto right = dict.slice(4, 1);
  auto result = left->cat(mid)->cat(right);

  const auto* d = as<const DictIntTensor>(result.get());
  EXPECT_EQ(d->size(), 2);
  const auto* rv1 = as<const DenseMaskedTensor>(d->valueAt(0).get());
  EXPECT_TRUE(rv1->tensor().equal(at::tensor({1, 2, 3, 4, 5}, at::kLong)));
  const auto* rv2 = as<const DenseMaskedTensor>(d->valueAt(1).get());
  EXPECT_TRUE(rv2->tensor().equal(at::tensor({10, 20, 30, 40, 50}, at::kLong)));
}

TEST(DictTensorSliceTest, withJaggedEntries) {
  auto jaggedValues = makeDenseValues(at::tensor({1, 2, 3, 4, 5}, at::kLong));
  auto jagged = std::make_shared<JaggedTensor>(
      jaggedValues, at::tensor({0, 2, 3, 3}, at::kInt));

  DictIntTensor dict({{42, jagged}});

  auto result = dict.slice(1, 2);
  const auto* d = as<const DictIntTensor>(result.get());
  EXPECT_EQ(d->batchSize(), 2);

  const auto* sv = as<const JaggedTensor>(d->valueAt(0).get());
  EXPECT_EQ(sv->batchSize(), 2);
  // Rows 1 and 2 from the original: row 1 has 1 value [3], row 2 has 0.
  const auto* svValues = as<const DenseMaskedTensor>(sv->values().get());
  EXPECT_TRUE(svValues->tensor().equal(at::tensor({3}, at::kLong)));
  EXPECT_TRUE(sv->offsets().equal(at::tensor({0, 1}, at::kInt)));
}

TEST(DictTensorSliceTest, stringKeys) {
  auto v1 = makeDenseValues(at::tensor({1, 2, 3, 4}, at::kLong));
  auto v2 = makeDenseValues(at::tensor({10, 20, 30, 40}, at::kLong));
  DictStringTensor dict({{"alpha", v1}, {"beta", v2}});

  auto result = dict.slice(2, 2);
  const auto* d = as<const DictStringTensor>(result.get());
  EXPECT_EQ(d->size(), 2);
  EXPECT_EQ(d->keyAt(0), "alpha");
  EXPECT_EQ(d->keyAt(1), "beta");
  EXPECT_EQ(d->batchSize(), 2);
}

TEST(DictTensorSliceTest, negativeStart) {
  auto v = makeDenseValues(at::tensor({10, 20, 30, 40}, at::kLong));
  DictIntTensor dict({{1, v}});

  // -2 means start at index 2 (4 - 2).
  auto result = dict.slice(-2, 2);
  const auto* d = as<const DictIntTensor>(result.get());
  const auto* dv = as<const DenseMaskedTensor>(d->valueAt(0).get());
  EXPECT_TRUE(dv->tensor().equal(at::tensor({30, 40}, at::kLong)));
}

// --- Out-of-bounds slice tests ---

TEST(DenseMaskedTensorSliceTest, startBeyondBatchThrows) {
  auto tensor = at::tensor({1, 2, 3}, at::kLong);
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  EXPECT_THROW(dense.slice(3, 1), a11::Error);
  EXPECT_THROW(dense.slice(4, 1), a11::Error);
}

TEST(DenseMaskedTensorSliceTest, lengthBeyondBatchThrows) {
  auto tensor = at::tensor({1, 2, 3}, at::kLong);
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  EXPECT_THROW(dense.slice(0, 4), a11::Error);
  EXPECT_THROW(dense.slice(1, 3), a11::Error);
}

TEST(DenseMaskedTensorSliceTest, negativeStartBeyondBatchThrows) {
  auto tensor = at::tensor({1, 2, 3}, at::kLong);
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  EXPECT_THROW(dense.slice(-4, 1), a11::Error);
}

TEST(DenseTensorSliceTest, startBeyondBatchThrows) {
  auto tensor = at::tensor({1, 2, 3}, at::kLong);
  DenseTensor noMask(tensor, 0);

  EXPECT_THROW(noMask.slice(3, 1), a11::Error);
}

TEST(DenseTensorSliceTest, lengthBeyondBatchThrows) {
  auto tensor = at::tensor({1, 2, 3}, at::kLong);
  DenseTensor noMask(tensor, 0);

  EXPECT_THROW(noMask.slice(1, 3), a11::Error);
}

TEST(DenseWeightedTensorSliceTest, startBeyondBatchThrows) {
  auto tensor = at::tensor({1.0, 2.0, 3.0});
  auto weights = at::tensor({0.1, 0.2, 0.3});
  DenseWeightedTensor weighted(tensor, weights, 0);

  EXPECT_THROW(weighted.slice(3, 1), a11::Error);
}

TEST(DenseWeightedTensorSliceTest, lengthBeyondBatchThrows) {
  auto tensor = at::tensor({1.0, 2.0, 3.0});
  auto weights = at::tensor({0.1, 0.2, 0.3});
  DenseWeightedTensor weighted(tensor, weights, 0);

  EXPECT_THROW(weighted.slice(1, 3), a11::Error);
}

TEST(JaggedTensorSliceTest, startBeyondBatchThrows) {
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto offsets = at::tensor({0, 2}, at::kInt);
  JaggedTensor jagged(values, offsets);

  EXPECT_THROW(jagged.slice(2, 1), a11::Error);
}

TEST(JaggedTensorSliceTest, lengthBeyondBatchThrows) {
  auto values = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto offsets = at::tensor({0, 2}, at::kInt);
  JaggedTensor jagged(values, offsets);

  EXPECT_THROW(jagged.slice(0, 3), a11::Error);
}

TEST(DedupTensorSliceTest, startBeyondBatchThrows) {
  auto values = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto indices = at::tensor({0, 1, 0}, at::kLong);
  DedupTensor dedup(values, indices);

  EXPECT_THROW(dedup.slice(3, 1), a11::Error);
}

TEST(DedupTensorSliceTest, lengthBeyondBatchThrows) {
  auto values = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto indices = at::tensor({0, 1, 0}, at::kLong);
  DedupTensor dedup(values, indices);

  EXPECT_THROW(dedup.slice(1, 3), a11::Error);
}

TEST(DictTensorSliceTest, startBeyondBatchThrows) {
  auto v = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  DictIntTensor dict({{1, v}});

  EXPECT_THROW(dict.slice(3, 1), a11::Error);
}

TEST(DictTensorSliceTest, lengthBeyondBatchThrows) {
  auto v = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  DictIntTensor dict({{1, v}});

  EXPECT_THROW(dict.slice(1, 3), a11::Error);
}

// --- Polymorphic slice via TensorBase pointer ---

TEST(SliceTest, polymorphicAccess) {
  auto tensor = at::tensor({1, 2, 3, 4}, at::kLong);
  TensorPtr ptr = std::make_shared<DenseTensor>(tensor, 0);

  auto result = ptr->slice(1, 2);
  const auto* d = as<const DenseTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(at::tensor({2, 3}, at::kLong)));
}

TEST(SliceTest, listTensorSliceThenCatRoundTrip) {
  auto v1 = makeDenseNoMask(at::tensor({1, 2, 3, 4, 5}, at::kLong));
  auto v2 = makeDenseNoMask(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto list = std::make_shared<ListTensor>(std::vector<TensorPtr>{v1, v2});

  auto left = list->slice(0, 3);
  auto right = list->slice(3, 2);
  auto reconstructed = left->cat(right);
  const auto* result = as<const ListTensor>(reconstructed.get());

  const auto* r0 = as<const DenseTensor>(result->at(0).get());
  EXPECT_TRUE(r0->tensor().equal(at::tensor({1, 2, 3, 4, 5}, at::kLong)));

  const auto* r1 = as<const DenseTensor>(result->at(1).get());
  EXPECT_TRUE(r1->tensor().equal(at::tensor({10, 20, 30, 40, 50}, at::kLong)));
}

} // namespace
} // namespace facebook::a11
