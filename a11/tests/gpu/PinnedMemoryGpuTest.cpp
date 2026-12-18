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
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/StartEndOffsetTensor.h"
#include "a11/TensorAllocation.h"
#include "a11/TensorIValue.h"
#include "a11/TensorShape.h"
#include "a11/tests/utils/PinnedMemoryTestUtils.h"

namespace facebook::a11 {
namespace {

at::TensorOptions pinnedOptions() {
  return at::TensorOptions().pinned_memory(true);
}

at::Tensor pinnedCopy(const at::Tensor& tensor) {
  return materializeTensorWithOptions(tensor, pinnedOptions());
}

TensorPtr makeDenseValues(at::Tensor tensor) {
  auto mask = at::ones_like(tensor, at::kBool);
  return std::make_shared<DenseMaskedTensor>(
      std::move(tensor), std::move(mask), 0);
}

TensorPtr makeDenseNoMaskValues(at::Tensor tensor) {
  return std::make_shared<DenseTensor>(std::move(tensor), 0);
}

at::Tensor makeOffsets(std::vector<std::pair<int64_t, int64_t>> pairs) {
  auto n = static_cast<int64_t>(pairs.size());
  auto tensor = at::empty({n, 2}, at::kLong);
  auto acc = tensor.accessor<int64_t, 2>();
  for (int64_t i = 0; i < n; ++i) {
    acc[i][0] = pairs[i].first;
    acc[i][1] = pairs[i].second;
  }
  return tensor;
}

class PinnedMemoryGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(test::pinnedMemoryAvailable())
        << "Requires a working CUDA pinned-memory allocator";
  }
};

TEST_F(PinnedMemoryGpuTest, denseCatWithTensorOptionsProducesPinnedOutput) {
  auto tensor1 = at::ones({2, 3});
  auto tensor2 = at::zeros({4, 5});
  auto dense1 = std::make_shared<DenseMaskedTensor>(
      tensor1, at::ones_like(tensor1, at::kBool), 0);
  auto dense2 = std::make_shared<DenseMaskedTensor>(
      tensor2, at::ones_like(tensor2, at::kBool), 0);

  auto result = dense1->cat(
      dense2, {.padNonBatchDims = true, .tensorOptions = pinnedOptions()});
  const auto* catDense = as<const DenseMaskedTensor>(result.get());

  EXPECT_TRUE(catDense->tensor().is_pinned());
  EXPECT_TRUE(catDense->mask().is_pinned());
  auto expected = at::zeros({6, 5});
  expected.slice(0, 0, 2).slice(1, 0, 3).fill_(1);
  EXPECT_TRUE(catDense->tensor().equal(expected));
}

TEST_F(PinnedMemoryGpuTest, denseWeightedCatWithTensorOptionsPinsOutput) {
  auto t1 = std::make_shared<DenseWeightedTensor>(
      at::tensor({1.0, 2.0}), at::tensor({0.1, 0.2}), 0);
  auto t2 = std::make_shared<DenseWeightedTensor>(
      at::tensor({3.0, 4.0, 5.0}), at::tensor({0.3, 0.4, 0.5}), 0);

  auto result = t1->cat(t2, {.tensorOptions = pinnedOptions()});
  const auto* w = as<const DenseWeightedTensor>(result.get());

  EXPECT_TRUE(w->tensor().is_pinned());
  EXPECT_TRUE(w->weights().is_pinned());
  EXPECT_TRUE(w->tensor().equal(at::tensor({1.0, 2.0, 3.0, 4.0, 5.0})));
  EXPECT_TRUE(w->weights().equal(at::tensor({0.1, 0.2, 0.3, 0.4, 0.5})));
}

TEST_F(PinnedMemoryGpuTest, dedupCatWithTensorOptionsPinsOutput) {
  const auto shape = DEDUP(DENSE_MASKED(1, 0));
  auto values1 = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto dedup1 = std::make_shared<DedupTensor>(
      shape, values1, at::tensor({0, 1, 0}, at::kLong));

  auto values2 = makeDenseValues(at::tensor({30, 40}, at::kLong));
  auto dedup2 = std::make_shared<DedupTensor>(
      shape, values2, at::tensor({1, 0}, at::kLong));

  auto result = dedup1->cat(dedup2, {.tensorOptions = pinnedOptions()});
  const auto* resultDedup = as<const DedupTensor>(result.get());
  const auto* resultValues =
      as<const DenseMaskedTensor>(resultDedup->values().get());

  EXPECT_TRUE(resultValues->tensor().is_pinned());
  EXPECT_TRUE(resultValues->mask().is_pinned());
  EXPECT_TRUE(resultDedup->indices().is_pinned());
  EXPECT_TRUE(
      resultValues->tensor().equal(at::tensor({10, 20, 30, 40}, at::kLong)));
  EXPECT_TRUE(
      resultDedup->indices().equal(at::tensor({0, 1, 0, 3, 2}, at::kLong)));
}

TEST_F(PinnedMemoryGpuTest, jaggedCatWithTensorOptionsPinsValuesAndOffsets) {
  const auto shape = JAGGED(DENSE_MASKED(1, 0));
  auto values1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto jagged1 = std::make_shared<JaggedTensor>(
      shape, values1, at::tensor({0, 1}, at::kInt));

  auto values2 = makeDenseValues(at::tensor({40, 50}, at::kLong));
  auto jagged2 = std::make_shared<JaggedTensor>(
      shape, values2, at::tensor({0, 0}, at::kInt));

  auto result = jagged1->cat(jagged2, {.tensorOptions = pinnedOptions()});
  const auto* resultJagged = as<const JaggedTensor>(result.get());
  const auto* resultValues =
      as<const DenseMaskedTensor>(resultJagged->values().get());

  EXPECT_TRUE(resultValues->tensor().is_pinned());
  EXPECT_TRUE(resultValues->mask().is_pinned());
  EXPECT_TRUE(resultJagged->offsets().is_pinned());
  EXPECT_TRUE(resultValues->tensor().equal(
      at::tensor({10, 20, 30, 40, 50}, at::kLong)));
  EXPECT_TRUE(
      resultJagged->offsets().equal(at::tensor({0, 1, 3, 3}, at::kInt)));
}

TEST_F(
    PinnedMemoryGpuTest,
    jagged2DCatWithTensorOptionsPinsValuesAndBoundaries) {
  // jagged1: f0 rows [10] [20, 30], f1 rows [] [40].
  // jagged2: f0 row [50], f1 row [60, 70].
  const auto lengths1 = at::tensor({1, 2, 0, 1}, at::kInt).reshape({2, 2});
  const auto offsets1 = at::tensor({0, 1, 3, 3}, at::kInt).reshape({2, 2});
  const auto lengths2 = at::tensor({1, 2}, at::kInt).reshape({2, 1});
  const auto offsets2 = at::tensor({0, 1}, at::kInt).reshape({2, 1});
  for (auto repr : {JaggedRepr::Offsets, JaggedRepr::Lengths}) {
    const bool isOffsets = repr == JaggedRepr::Offsets;
    auto jagged1 = std::make_shared<JaggedTensor>(
        makeDenseNoMaskValues(at::tensor({10, 20, 30, 40}, at::kLong)),
        isOffsets ? offsets1 : lengths1,
        repr);
    auto jagged2 = std::make_shared<JaggedTensor>(
        makeDenseNoMaskValues(at::tensor({50, 60, 70}, at::kLong)),
        isOffsets ? offsets2 : lengths2,
        repr);

    auto result = jagged1->cat(jagged2, {.tensorOptions = pinnedOptions()});
    const auto* resultJagged = as<const JaggedTensor>(result.get());
    const auto& resultValues =
        as<const DenseTensor>(resultJagged->values().get())->tensor();
    EXPECT_TRUE(resultJagged->boundaries().is_pinned());
    EXPECT_TRUE(resultValues.is_pinned());
    EXPECT_TRUE(resultJagged->offsets_to_lengths().equal(
        at::tensor({1, 2, 1, 0, 1, 2}, at::kInt).reshape({2, 3})));
    EXPECT_TRUE(resultValues.equal(
        at::tensor({10, 20, 30, 50, 40, 60, 70}, at::kLong)));

    // An empty first input leaves jagged2's boundaries as the only part.
    auto fromEmpty =
        jagged1->slice(0, 0)->cat(jagged2, {.tensorOptions = pinnedOptions()});
    EXPECT_TRUE(
        as<const JaggedTensor>(fromEmpty.get())->boundaries().is_pinned());
  }
}

TEST_F(PinnedMemoryGpuTest, keyedJaggedCatWithTensorOptionsPinsOutput) {
  auto values1 =
      makeDenseNoMaskValues(at::tensor({10, 20, 30, 40, 50, 60}, at::kLong));
  auto lengths1 = at::tensor({2, 1, 1, 2}, at::kInt).reshape({2, 2});
  auto jst1 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0", "f1"}, lengths1, values1);

  auto values2 = makeDenseNoMaskValues(at::tensor({70}, at::kLong));
  auto lengths2 = at::tensor({1, 0}, at::kInt).reshape({2, 1});
  auto jst2 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0", "f1"}, lengths2, values2);

  auto result = jst1->cat(jst2, {.tensorOptions = pinnedOptions()});
  const auto* rs = as<const KeyedJaggedTensor>(result.get());
  const auto* rv = as<const DenseTensor>(rs->values().get());

  EXPECT_TRUE(rs->lengths().is_pinned());
  EXPECT_TRUE(rv->tensor().is_pinned());
  EXPECT_TRUE(rs->lengths().equal(
      at::tensor({2, 1, 1, 1, 2, 0}, at::kInt).reshape({2, 3})));
  EXPECT_TRUE(
      rv->tensor().equal(at::tensor({10, 20, 30, 70, 40, 50, 60}, at::kLong)));
}

TEST_F(PinnedMemoryGpuTest, startEndOffsetCatWithTensorOptionsPinsOutput) {
  auto t1 =
      std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 10}, {5, 20}}));
  auto t2 =
      std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 8}, {3, 15}}));

  auto result = t1->cat(t2, {.tensorOptions = pinnedOptions()});
  const auto* catTensor = as<const StartEndOffsetTensor>(result.get());

  EXPECT_TRUE(catTensor->tensor().is_pinned());
  EXPECT_TRUE(catTensor->tensor().equal(
      makeOffsets({{0, 10}, {5, 20}, {20, 28}, {23, 35}})));
}

} // namespace
} // namespace facebook::a11
