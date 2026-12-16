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

#include "a11/fuzzer/TensorEquals.h"

#include <memory>

#include <gtest/gtest.h>

#include "a11/DenseTensor.h"
#include "a11/StartEndOffsetTensor.h"

namespace facebook::a11 {
namespace {

// StartEndOffsetTensor derives from DenseTensor, so only the serialization tag
// tells the two apart when they hold the same data.
TEST(TensorEqualsTest, serializationTagMismatch) {
  const auto data = at::tensor({0, 2, 2, 5}, at::kLong).reshape({2, 2});
  const TensorPtr startEnd = std::make_shared<StartEndOffsetTensor>(data);
  const TensorPtr dense = std::make_shared<DenseTensor>(data, 0);

  EXPECT_EQ(
      tensorDiff(startEnd, dense),
      "type tag mismatch: START_END_OFFSET vs DENSE");
  EXPECT_EQ(
      tensorDiff(dense, startEnd),
      "type tag mismatch: DENSE vs START_END_OFFSET");
  EXPECT_TRUE(tensorEquals(
      startEnd, std::make_shared<StartEndOffsetTensor>(data.clone())));
}

} // namespace
} // namespace facebook::a11
