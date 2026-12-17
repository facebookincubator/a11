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
#include <memory>
#include <vector>

#include <ATen/ATen.h>
#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"

namespace facebook::a11 {
namespace {

struct WindowCase {
  int64_t start;
  int64_t length;
  std::vector<int64_t> expectedValues;
};

TEST(JaggedTensorGpuTest, slice2DWithCudaBoundaries) {
  if (!at::hasCUDA()) {
    GTEST_SKIP() << "CUDA not available";
  }
  // f0: [10, 20] [30] [40] []; f1: [50] [] [60, 70] [80]
  const auto cpuLengths =
      at::tensor({2, 1, 1, 0, 1, 0, 2, 1}, at::kInt).reshape({2, 4});
  const auto cpuOffsets =
      at::tensor({0, 2, 3, 4, 4, 5, 5, 7}, at::kInt).reshape({2, 4});
  const auto cpuValues =
      at::tensor({10, 20, 30, 40, 50, 60, 70, 80}, at::kLong);
  // Both windows leave two non-empty features: memcpy for CPU values, cat for
  // CUDA values. The second one ends at the last row.
  const std::vector<WindowCase> cases = {
      {1, 2, {30, 40, 60, 70}},
      {2, 2, {40, 60, 70, 80}},
  };
  for (auto repr : {JaggedRepr::Offsets, JaggedRepr::Lengths}) {
    const auto& cpuBoundaries =
        repr == JaggedRepr::Offsets ? cpuOffsets : cpuLengths;
    for (auto dtype : {at::kInt, at::kLong}) {
      for (bool cudaValues : {false, true}) {
        JaggedTensor jagged(
            std::make_shared<DenseTensor>(
                cpuValues.to(cudaValues ? at::kCUDA : at::kCPU), 0),
            cpuBoundaries.to(at::kCUDA, dtype),
            repr);
        for (const auto& windowCase : cases) {
          auto sliced = jagged.slice(windowCase.start, windowCase.length);
          const auto* result = as<const JaggedTensor>(sliced.get());
          EXPECT_TRUE(result->boundaries().is_cuda());
          EXPECT_TRUE(result->offsets_to_lengths().cpu().equal(
              cpuLengths.narrow(1, windowCase.start, windowCase.length)
                  .to(dtype)));
          const auto& out =
              as<const DenseTensor>(result->values().get())->tensor();
          EXPECT_EQ(out.is_cuda(), cudaValues);
          EXPECT_TRUE(out.cpu().equal(
              at::tensor(windowCase.expectedValues, at::kLong)));
        }
      }
    }
  }
}

TEST(JaggedTensorGpuTest, cat2DWithCudaBoundaries) {
  if (!at::hasCUDA()) {
    GTEST_SKIP() << "CUDA not available";
  }
  // first: f0: [10] [20, 30]; f1: [] [40]
  // second: f0: [50]; f1: [60, 70]
  const auto firstLengths = at::tensor({1, 2, 0, 1}, at::kInt).reshape({2, 2});
  const auto firstOffsets = at::tensor({0, 1, 3, 3}, at::kInt).reshape({2, 2});
  const auto secondLengths = at::tensor({1, 2}, at::kInt).reshape({2, 1});
  const auto secondOffsets = at::tensor({0, 1}, at::kInt).reshape({2, 1});
  const auto expectedLengths =
      at::tensor({1, 2, 1, 0, 1, 2}, at::kInt).reshape({2, 3});
  const auto expectedValues =
      at::tensor({10, 20, 30, 50, 40, 60, 70}, at::kLong);
  for (auto repr : {JaggedRepr::Offsets, JaggedRepr::Lengths}) {
    const bool isOffsets = repr == JaggedRepr::Offsets;
    for (auto firstDtype : {at::kInt, at::kLong}) {
      for (auto secondDtype : {at::kInt, at::kLong}) {
        // Memcpy gather for CPU values, cat for CUDA values.
        for (bool cudaValues : {false, true}) {
          const auto valuesDevice = cudaValues ? at::kCUDA : at::kCPU;
          auto first = std::make_shared<JaggedTensor>(
              std::make_shared<DenseTensor>(
                  at::tensor({10, 20, 30, 40}, at::kLong).to(valuesDevice), 0),
              (isOffsets ? firstOffsets : firstLengths)
                  .to(at::kCUDA, firstDtype),
              repr);
          auto second = std::make_shared<JaggedTensor>(
              std::make_shared<DenseTensor>(
                  at::tensor({50, 60, 70}, at::kLong).to(valuesDevice), 0),
              (isOffsets ? secondOffsets : secondLengths)
                  .to(at::kCUDA, secondDtype),
              repr);
          auto catted = first->cat(second);
          const auto* result = as<const JaggedTensor>(catted.get());
          EXPECT_TRUE(result->boundaries().is_cuda());
          EXPECT_EQ(result->boundaries().scalar_type(), firstDtype);
          EXPECT_TRUE(result->offsets_to_lengths().cpu().equal(
              expectedLengths.to(firstDtype)));
          const auto& out =
              as<const DenseTensor>(result->values().get())->tensor();
          EXPECT_EQ(out.is_cuda(), cudaValues);
          EXPECT_TRUE(out.cpu().equal(expectedValues));
        }
      }
    }
  }
}

} // namespace
} // namespace facebook::a11
