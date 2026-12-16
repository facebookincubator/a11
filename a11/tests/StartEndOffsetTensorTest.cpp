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

#include "a11/Exceptions.h"
#include "a11/StartEndOffsetTensor.h"

namespace facebook::a11 {
namespace {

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

TEST(StartEndOffsetTensorTest, constructorValid) {
  auto tensor = makeOffsets({{0, 10}, {5, 20}});
  StartEndOffsetTensor seo(tensor);
  EXPECT_EQ(seo.batchSize(), 2);
  EXPECT_TRUE(seo.tensor().equal(tensor));
}

TEST(StartEndOffsetTensorTest, constructorRejectsNon2D) {
  EXPECT_THROW(StartEndOffsetTensor(at::zeros({6}, at::kLong)), Error);
}

TEST(StartEndOffsetTensorTest, constructorRejectsDim1Not2) {
  EXPECT_THROW(StartEndOffsetTensor(at::zeros({3, 3}, at::kLong)), Error);
}

TEST(StartEndOffsetTensorTest, constructorAcceptsEmpty) {
  StartEndOffsetTensor seo(at::zeros({0, 2}, at::kLong));
  EXPECT_EQ(seo.batchSize(), 0);
}

TEST(StartEndOffsetTensorTest, catShiftsOffsets) {
  auto t1 =
      std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 10}, {5, 20}}));
  auto t2 =
      std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 8}, {3, 15}}));

  auto result = t1->cat(t2);
  auto expected = makeOffsets({{0, 10}, {5, 20}, {20, 28}, {23, 35}});
  EXPECT_TRUE(
      as<const StartEndOffsetTensor>(result.get())->tensor().equal(expected));
}

TEST(StartEndOffsetTensorTest, catThreeTensors) {
  auto t1 = std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 10}}));
  auto t2 = std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 5}}));
  auto t3 = std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 3}}));

  std::vector<TensorPtr> others{t2, t3};
  auto result = t1->cat(std::span<const TensorPtr>(others));
  auto expected = makeOffsets({{0, 10}, {10, 15}, {15, 18}});
  EXPECT_TRUE(
      as<const StartEndOffsetTensor>(result.get())->tensor().equal(expected));
}

TEST(StartEndOffsetTensorTest, catWithEmptyFirst) {
  auto t1 =
      std::make_shared<StartEndOffsetTensor>(at::zeros({0, 2}, at::kLong));
  auto t2 =
      std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 8}, {3, 15}}));

  auto result = t1->cat(t2);
  auto expected = makeOffsets({{0, 8}, {3, 15}});
  EXPECT_TRUE(
      as<const StartEndOffsetTensor>(result.get())->tensor().equal(expected));
}

TEST(StartEndOffsetTensorTest, catWithEmptySecond) {
  auto t1 =
      std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 10}, {5, 20}}));
  auto t2 =
      std::make_shared<StartEndOffsetTensor>(at::zeros({0, 2}, at::kLong));

  auto result = t1->cat(t2);
  auto expected = makeOffsets({{0, 10}, {5, 20}});
  EXPECT_TRUE(
      as<const StartEndOffsetTensor>(result.get())->tensor().equal(expected));
}

TEST(StartEndOffsetTensorTest, catAllEmpty) {
  auto t1 =
      std::make_shared<StartEndOffsetTensor>(at::zeros({0, 2}, at::kLong));
  auto t2 =
      std::make_shared<StartEndOffsetTensor>(at::zeros({0, 2}, at::kLong));

  auto result = t1->cat(t2);
  EXPECT_EQ(as<const StartEndOffsetTensor>(result.get())->batchSize(), 0);
}

TEST(StartEndOffsetTensorTest, catMixedEmptyAndNonEmpty) {
  auto t1 =
      std::make_shared<StartEndOffsetTensor>(at::zeros({0, 2}, at::kLong));
  auto t2 = std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 10}}));
  auto t3 =
      std::make_shared<StartEndOffsetTensor>(at::zeros({0, 2}, at::kLong));
  auto t4 = std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 5}}));

  std::vector<TensorPtr> others{t2, t3, t4};
  auto result = t1->cat(std::span<const TensorPtr>(others));
  auto expected = makeOffsets({{0, 10}, {10, 15}});
  EXPECT_TRUE(
      as<const StartEndOffsetTensor>(result.get())->tensor().equal(expected));
}

TEST(StartEndOffsetTensorTest, slicePreservesType) {
  auto t = std::make_shared<StartEndOffsetTensor>(
      makeOffsets({{0, 10}, {5, 20}, {8, 30}}));

  auto sliced = t->slice(1, 2);
  EXPECT_NE(try_as<const StartEndOffsetTensor>(sliced.get()), nullptr);
  auto expected = makeOffsets({{5, 20}, {8, 30}});
  EXPECT_TRUE(
      as<const StartEndOffsetTensor>(sliced.get())->tensor().equal(expected));
}

TEST(StartEndOffsetTensorTest, sliceEmpty) {
  auto t =
      std::make_shared<StartEndOffsetTensor>(makeOffsets({{0, 10}, {5, 20}}));

  auto sliced = t->slice(0, 0);
  EXPECT_EQ(as<const StartEndOffsetTensor>(sliced.get())->batchSize(), 0);
}

} // namespace
} // namespace facebook::a11
