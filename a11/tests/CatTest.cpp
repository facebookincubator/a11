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

#include <vector>

#include <ATen/ATen.h>
#include <gtest/gtest.h>

#include "a11/Cat.h"

namespace facebook::a11 {
namespace {

// Concatenates with fastCatWithOptions and checks the result against at::cat.
void expectMatchesAtCat(const std::vector<at::Tensor>& tensors, int64_t dim) {
  const auto expected = at::cat(tensors, dim);
  const auto actual = fastCatWithOptions(tensors, dim);
  EXPECT_EQ(actual.scalar_type(), expected.scalar_type());
  EXPECT_TRUE(at::equal(actual, expected)) << "actual:\n"
                                           << actual << "\nexpected:\n"
                                           << expected;
}

TEST(CatTest, dim0CopiesInputsInOrder) {
  expectMatchesAtCat(
      {at::arange(6, at::kLong).reshape({2, 3}),
       at::arange(6, 9, at::kLong).reshape({1, 3}),
       at::arange(9, 15, at::kLong).reshape({2, 3})},
      0);
}

TEST(CatTest, dim0Of1dTensors) {
  expectMatchesAtCat(
      {at::arange(3, at::kFloat), at::arange(3, 7, at::kFloat)}, 0);
}

TEST(CatTest, dim1PlacesInputsSideBySide) {
  expectMatchesAtCat(
      {at::arange(6, at::kInt).reshape({3, 2}),
       at::arange(6, 9, at::kInt).reshape({3, 1}),
       at::arange(9, 18, at::kInt).reshape({3, 3})},
      1);
}

TEST(CatTest, dim1OfBools) {
  const auto values = at::arange(8, at::kLong).reshape({2, 4});
  expectMatchesAtCat({values.remainder(2) == 0, values.remainder(3) == 0}, 1);
}

TEST(CatTest, skipsEmptyInputs) {
  expectMatchesAtCat(
      {at::empty({0, 2}, at::kLong),
       at::arange(4, at::kLong).reshape({2, 2}),
       at::empty({0, 2}, at::kLong)},
      0);
  expectMatchesAtCat(
      {at::empty({2, 0}, at::kLong),
       at::arange(4, at::kLong).reshape({2, 2}),
       at::empty({2, 0}, at::kLong)},
      1);
}

TEST(CatTest, allEmptyInputs) {
  expectMatchesAtCat(
      {at::empty({0, 3}, at::kFloat), at::empty({0, 3}, at::kFloat)}, 0);
}

TEST(CatTest, higherDimFallsBackToAtCat) {
  expectMatchesAtCat(
      {at::arange(8, at::kFloat).reshape({2, 2, 2}),
       at::arange(8, 12, at::kFloat).reshape({2, 2, 1})},
      2);
}

TEST(CatTest, nonContiguousFallsBackToAtCat) {
  const auto transposed = at::arange(6, at::kLong).reshape({3, 2}).t();
  ASSERT_FALSE(transposed.is_contiguous());
  expectMatchesAtCat(
      {transposed, at::arange(6, 9, at::kLong).reshape({1, 3})}, 0);
  expectMatchesAtCat(
      {transposed, at::arange(6, 8, at::kLong).reshape({2, 1})}, 1);
}

TEST(CatTest, optionsKeepTheInputDtype) {
  const std::vector<at::Tensor> tensors = {
      at::arange(4, at::kLong).reshape({2, 2}),
      at::arange(4, 8, at::kLong).reshape({2, 2})};
  const auto actual =
      fastCatWithOptions(tensors, 1, at::TensorOptions().dtype(at::kFloat));
  EXPECT_EQ(actual.scalar_type(), at::kLong);
  EXPECT_TRUE(at::equal(actual, at::cat(tensors, 1)));
}

} // namespace
} // namespace facebook::a11
