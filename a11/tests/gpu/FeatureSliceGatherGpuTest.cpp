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

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <ATen/ATen.h>
#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/FeatureSliceGather.h"

namespace facebook::a11 {
namespace {

struct WindowCase {
  int64_t start;
  int64_t length;
  std::vector<int64_t> expectedStarts;
  std::vector<int64_t> expectedLens;
};

TEST(FeatureSliceGatherGpuTest, computeFeatureSliceRangesOnCudaLengths) {
  if (!at::hasCUDA()) {
    GTEST_SKIP() << "CUDA not available";
  }
  // F=3, B=4; feature totals: f0=5, f1=0, f2=4.
  const auto cpuLengths =
      at::tensor({2, 1, 0, 2, 0, 0, 0, 0, 1, 2, 1, 0}, at::kInt)
          .reshape({3, 4});
  const std::vector<WindowCase> cases = {
      {0, 4, {0, 5, 5}, {5, 0, 4}}, // Full batch.
      {0, 2, {0, 5, 5}, {3, 0, 3}}, // Prefix.
      {1, 2, {2, 5, 6}, {1, 0, 3}}, // Middle.
      {3, 1, {3, 5, 9}, {2, 0, 0}}, // Suffix.
      {2, 0, {3, 5, 8}, {0, 0, 0}}, // Empty window.
  };
  for (auto dtype : {at::kInt, at::kLong}) {
    const auto lengths = cpuLengths.to(at::kCUDA, dtype);
    for (const auto& windowCase : cases) {
      std::vector<int64_t> starts;
      std::vector<int64_t> lens;
      computeFeatureSliceRanges(
          lengths, windowCase.start, windowCase.length, starts, lens);
      EXPECT_EQ(starts, windowCase.expectedStarts)
          << "start=" << windowCase.start << ", length=" << windowCase.length;
      EXPECT_EQ(lens, windowCase.expectedLens)
          << "start=" << windowCase.start << ", length=" << windowCase.length;
    }
  }
}

TEST(FeatureSliceGatherGpuTest, computeFeatureSliceRangesRejectsInvalidCuda) {
  if (!at::hasCUDA()) {
    GTEST_SKIP() << "CUDA not available";
  }
  std::vector<int64_t> starts;
  std::vector<int64_t> lens;
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::ones({2, 2}, at::kFloat).to(at::kCUDA), 0, 1, starts, lens),
      a11::Error);
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::tensor({2, -1, 1, 1}, at::kInt).reshape({2, 2}).to(at::kCUDA),
          0,
          1,
          starts,
          lens),
      a11::Error);
}

TEST(FeatureSliceGatherGpuTest, computeFeatureSliceRangesCudaSumsMustFitInt64) {
  if (!at::hasCUDA()) {
    GTEST_SKIP() << "CUDA not available";
  }
  constexpr auto kMax = std::numeric_limits<int64_t>::max();
  std::vector<int64_t> starts;
  std::vector<int64_t> lens;

  // One feature: the lengths before the window overflow.
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::tensor({kMax, kMax, int64_t{2}, int64_t{1}}, at::kLong)
              .reshape({1, 4})
              .to(at::kCUDA),
          3,
          1,
          starts,
          lens),
      a11::Error);
  // Across features: each feature's total fits, their running offset does not.
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::full({2, 1}, kMax, at::kLong).to(at::kCUDA), 0, 1, starts, lens),
      a11::Error);

  // A total of exactly INT64_MAX fits.
  computeFeatureSliceRanges(
      at::full({1, 1}, kMax, at::kLong).to(at::kCUDA), 0, 1, starts, lens);
  EXPECT_EQ(starts, (std::vector<int64_t>{0}));
  EXPECT_EQ(lens, (std::vector<int64_t>{kMax}));
}

TEST(FeatureSliceGatherGpuTest, gatherCudaDenseValuesStaysOnDevice) {
  if (!at::hasCUDA()) {
    GTEST_SKIP() << "CUDA not available";
  }
  auto values = std::make_shared<DenseTensor>(
      at::arange(0, 15, at::kFloat).reshape({5, 3}).to(at::kCUDA), 0);
  auto gathered = gatherFeatureSlices(
      values, std::vector<int64_t>{1, 3, 4}, std::vector<int64_t>{1, 0, 1});
  const auto& out = as<const DenseTensor>(gathered.get())->tensor();
  EXPECT_TRUE(out.is_cuda());
  EXPECT_TRUE(out.cpu().equal(
      at::tensor({3.f, 4.f, 5.f, 12.f, 13.f, 14.f}).reshape({2, 3})));
}

} // namespace
} // namespace facebook::a11
