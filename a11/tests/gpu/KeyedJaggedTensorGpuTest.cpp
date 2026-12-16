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

#include <ATen/ATen.h>
#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/KeyedJaggedTensor.h"

namespace facebook::a11 {
namespace {

TEST(KeyedJaggedTensorGpuTest, lengthPerKeyAsListAcceptsCudaLengths) {
  if (!at::hasCUDA()) {
    GTEST_SKIP() << "CUDA not available";
  }
  auto values = std::make_shared<DenseTensor>(
      at::tensor({10, 20, 30, 40, 50}, at::kLong), 0);
  auto lengths =
      at::tensor({2, 1, 1, 1}, at::kInt).reshape({2, 2}).to(at::kCUDA);
  KeyedJaggedTensor jst({"f0", "f1"}, lengths, values);

  EXPECT_EQ(lengthPerKeyAsList(jst).vec(), std::vector<int64_t>({3, 2}));
}

TEST(KeyedJaggedTensorGpuTest, sliceWithCudaLengths) {
  if (!at::hasCUDA()) {
    GTEST_SKIP() << "CUDA not available";
  }
  // f0: [10, 20] [30] [40]; f1: [50] [] [60, 70]
  const auto cpuLengths =
      at::tensor({2, 1, 1, 1, 0, 2}, at::kInt).reshape({2, 3});
  const auto cpuValues = at::tensor({10, 20, 30, 40, 50, 60, 70}, at::kLong);
  for (auto dtype : {at::kInt, at::kLong}) {
    for (bool cudaValues : {false, true}) {
      KeyedJaggedTensor kjt(
          {"f0", "f1"},
          cpuLengths.to(at::kCUDA, dtype),
          std::make_shared<DenseTensor>(
              cpuValues.to(cudaValues ? at::kCUDA : at::kCPU), 0));

      // Rows [1, 3) leave two non-empty features: memcpy for CPU values, cat
      // for CUDA values.
      auto sliced = kjt.slice(1, 2);
      const auto* result = as<const KeyedJaggedTensor>(sliced.get());
      EXPECT_TRUE(result->lengths().is_cuda());
      EXPECT_TRUE(
          result->lengths().cpu().equal(cpuLengths.narrow(1, 1, 2).to(dtype)));
      const auto& out = as<const DenseTensor>(result->values().get())->tensor();
      EXPECT_EQ(out.is_cuda(), cudaValues);
      EXPECT_TRUE(out.cpu().equal(at::tensor({30, 40, 60, 70}, at::kLong)));
    }
  }
}

} // namespace
} // namespace facebook::a11
