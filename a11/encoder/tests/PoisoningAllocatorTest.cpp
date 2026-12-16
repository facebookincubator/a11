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

// Self-tests for the poisoning allocator. Without these a green run of the
// tests that install it would be meaningless: an allocator that silently
// failed to take effect looks exactly like a codebase with no missed writes.

#include <gtest/gtest.h>

#include <ATen/ATen.h>

#include "a11/encoder/tests/PoisoningAllocator.h"

namespace facebook::a11::test {
namespace {

// Large enough that the allocation cannot be served from any small-object
// cache that might bypass the CPU allocator.
constexpr int64_t kBytes = 1 << 20;

TEST(PoisoningAllocatorTest, uninitialisedAllocationIsPoisoned) {
  installPoisoningAllocator();

  auto tensor = at::empty({kBytes}, at::kByte);
  const auto* data = tensor.data_ptr<uint8_t>();
  int64_t nonPoison = 0;
  for (int64_t i = 0; i < kBytes; ++i) {
    if (data[i] != kAllocPoisonByte) {
      ++nonPoison;
    }
  }
  EXPECT_EQ(nonPoison, 0)
      << "at::empty did not come back poisoned -- the allocator is not "
         "installed, and every test relying on it is vacuous";
}

TEST(PoisoningAllocatorTest, zeroInitialisedAllocationIsStillZero) {
  installPoisoningAllocator();

  // at::zeros must overwrite the poison, or the allocator would break every
  // path that legitimately depends on a zeroed buffer.
  auto tensor = at::zeros({kBytes}, at::kFloat);
  EXPECT_FALSE(at::any(at::ne(tensor, 0.0f)).item<bool>());
}

TEST(PoisoningAllocatorTest, poisonIsDistinguishableFromZero) {
  installPoisoningAllocator();

  // The point of the poison is that it is not a legitimate value. Guard the
  // byte choice so nobody later picks one that reads as 0.0f.
  auto tensor = at::empty({16}, at::kFloat);
  EXPECT_FALSE(at::any(at::eq(tensor, 0.0f)).item<bool>());
}

} // namespace
} // namespace facebook::a11::test
