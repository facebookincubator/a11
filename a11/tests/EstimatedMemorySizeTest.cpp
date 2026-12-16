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

#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

TEST(EstimatedMemorySizeTest, denseNoMaskTensor) {
  // 3x4 float tensor = 48 bytes.
  auto tensor = at::zeros({3, 4}, at::kFloat);
  DenseTensor noMask(tensor, 0);

  EXPECT_EQ(noMask.estimatedMemorySize(), 3 * 4 * sizeof(float));
}

TEST(EstimatedMemorySizeTest, denseNoMaskTensorDifferentDtype) {
  // 2x3 int64 tensor = 48 bytes.
  auto tensor = at::zeros({2, 3}, at::kLong);
  DenseTensor noMask(tensor, 0);

  EXPECT_EQ(noMask.estimatedMemorySize(), 2 * 3 * sizeof(int64_t));
}

TEST(EstimatedMemorySizeTest, denseTensor) {
  // 3x4 float tensor + 3x4 bool mask.
  auto tensor = at::zeros({3, 4}, at::kFloat);
  auto mask = at::ones({3, 4}, at::kBool);
  DenseMaskedTensor dense(tensor, mask, 0);

  int64_t expected =
      3 * 4 * static_cast<int64_t>(sizeof(float)) + 3 * 4 * sizeof(bool);
  EXPECT_EQ(dense.estimatedMemorySize(), expected);
}

TEST(EstimatedMemorySizeTest, denseWeightedTensor) {
  // 2x3 float tensor + 2x3 float weights.
  auto tensor = at::zeros({2, 3}, at::kFloat);
  auto weights = at::ones({2, 3}, at::kFloat);
  DenseWeightedTensor weighted(tensor, weights, 0);

  int64_t expected = 2 * 2 * 3 * static_cast<int64_t>(sizeof(float));
  EXPECT_EQ(weighted.estimatedMemorySize(), expected);
}

TEST(EstimatedMemorySizeTest, jaggedTensor) {
  // Values: 5-element float DenseNoMask. Offsets: 3-element int32.
  auto values = std::make_shared<DenseTensor>(at::zeros({5}, at::kFloat), 0);
  auto offsets = at::tensor({0, 2, 3}, at::kInt);
  JaggedTensor jagged(values, offsets);

  int64_t expected = 5 * static_cast<int64_t>(sizeof(float)) +
      3 * static_cast<int64_t>(sizeof(int32_t));
  EXPECT_EQ(jagged.estimatedMemorySize(), expected);
}

TEST(EstimatedMemorySizeTest, dedupTensor) {
  // Values: 3-element float DenseNoMask. Indices: 5-element int64.
  auto values = std::make_shared<DenseTensor>(at::zeros({3}, at::kFloat), 0);
  auto indices = at::tensor({0, 1, 2, 0, 1}, at::kLong);
  DedupTensor dedup(values, indices);

  int64_t expected = 3 * static_cast<int64_t>(sizeof(float)) +
      5 * static_cast<int64_t>(sizeof(int64_t));
  EXPECT_EQ(dedup.estimatedMemorySize(), expected);
}

TEST(EstimatedMemorySizeTest, dictTensorSumsEntries) {
  auto t1 = std::make_shared<DenseTensor>(at::zeros({2, 3}, at::kFloat), 0);
  auto t2 = std::make_shared<DenseTensor>(at::zeros({2, 4}, at::kFloat), 0);

  DictIntTensor dict(
      std::vector<DictIntTensor::TEntry>{
          {1, t1},
          {2, t2},
      });

  // Memory includes child tensors, keys, and the F14 index.
  EXPECT_GE(
      dict.estimatedMemorySize(),
      t1->estimatedMemorySize() + t2->estimatedMemorySize() +
          2 * static_cast<int64_t>(sizeof(int64_t)));
}

TEST(EstimatedMemorySizeTest, dictStringTensorIncludesKeyMemory) {
  auto t1 = std::make_shared<DenseTensor>(at::zeros({2, 3}, at::kFloat), 0);
  std::string key1 = "feature_a";

  DictStringTensor dict(
      std::vector<DictStringTensor::TEntry>{
          {key1, t1},
      });

  // Memory includes child tensors, string key capacity, and the F14 index.
  EXPECT_GE(
      dict.estimatedMemorySize(),
      t1->estimatedMemorySize() + static_cast<int64_t>(key1.capacity()));
}

TEST(EstimatedMemorySizeTest, dictTensorEmpty) {
  DictIntTensor dict(std::vector<DictIntTensor::TEntry>{});

  EXPECT_EQ(dict.estimatedMemorySize(), 0);
}

TEST(EstimatedMemorySizeTest, nestedJaggedDense) {
  // JaggedTensor wrapping a DenseMaskedTensor (with mask).
  auto tensor = at::zeros({6}, at::kFloat);
  auto mask = at::ones({6}, at::kBool);
  auto values = std::make_shared<DenseMaskedTensor>(tensor, mask, 0);
  auto offsets = at::tensor({0, 2, 4}, at::kInt);
  JaggedTensor jagged(values, offsets);

  int64_t expected =
      values->estimatedMemorySize() + 3 * static_cast<int64_t>(sizeof(int32_t));
  EXPECT_EQ(jagged.estimatedMemorySize(), expected);
}

TEST(EstimatedMemorySizeTest, listTensorIncludesVectorOverhead) {
  auto t1 = std::make_shared<DenseTensor>(at::zeros({2, 3}, at::kFloat), 0);
  auto t2 = std::make_shared<DenseTensor>(at::zeros({2, 4}, at::kFloat), 0);

  ListTensor list(std::vector<TensorPtr>{t1, t2});

  // Memory includes children's sizes plus vector heap allocation overhead.
  EXPECT_GE(
      list.estimatedMemorySize(),
      t1->estimatedMemorySize() + t2->estimatedMemorySize());
}

TEST(EstimatedMemorySizeTest, polymorphicAccess) {
  auto tensor = at::zeros({4}, at::kFloat);
  TensorPtr ptr = std::make_shared<DenseTensor>(tensor, 0);

  EXPECT_EQ(
      ptr->estimatedMemorySize(), 4 * static_cast<int64_t>(sizeof(float)));
}

} // namespace
} // namespace facebook::a11
