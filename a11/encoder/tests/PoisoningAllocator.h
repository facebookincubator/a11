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

// Test-only CPU allocator that fills every fresh allocation with a poison
// byte, turning "the kernel forgot to write this position" into an observable
// wrong value instead of a silently-correct zero.
//
// Why this exists: the dense encoders differ in how much of their output they
// populate. Paths documented as writing every position may allocate with
// at::empty and skip a zero-fill; paths that skip null or missing positions
// need at::zeros. A kernel that violates its contract is invisible to normal
// assertions, because a fresh allocation is usually already zero -- so the
// unwritten position reads the very value the test expects.
//
// Installing this makes the whole test binary sensitive to that class of bug:
//   - at::empty  -> poison survives wherever a kernel failed to write
//   - at::zeros  -> memsets over the poison, so those paths are unaffected
//
// It is deliberately coarse. It proves a position was WRITTEN, not that it was
// written correctly or only once, and it says nothing about ordering. For
// missed writes -- the failure mode introduced by moving an allocation to
// at::empty -- that is the right instrument.
//
// Cost: one memset per CPU allocation. Fine for tests, never for production.

#pragma once

#include <cstring>

#include <ATen/ATen.h>
#include <c10/core/Allocator.h>

namespace facebook::a11::test {

// 0xAA is non-zero under every scalar type the encoders emit, so it is
// distinguishable from a legitimate zero: as float it is ~-3.03e-13, as bool
// it reads true, and as any integer type it is a large recognisable value.
constexpr uint8_t kAllocPoisonByte = 0xAA;

// Delegating wrapper around the CPU allocator. ATen CPU tensor storage routes
// through c10::GetAllocator(CPU), so wrapping it covers at::empty/at::zeros
// and every intermediate the encoders allocate.
class PoisoningAllocator final : public c10::Allocator {
 public:
  explicit PoisoningAllocator(c10::Allocator* base) : base_{base} {}

  c10::DataPtr allocate(size_t n) override {
    c10::DataPtr inner = base_->allocate(n);
    if (n != 0 && inner.get() != nullptr) {
      std::memset(inner.get(), kAllocPoisonByte, n);
    }
    return inner;
  }

  void copy_data(void* dest, const void* src, std::size_t count)
      const override {
    base_->copy_data(dest, src, count);
  }

 private:
  c10::Allocator* base_;
};

/// Installs the poisoning allocator process-wide. Idempotent, so tests can
/// call it from every SetUpTestSuite() without ordering concerns. Call it
/// before any tensor is allocated; allocations made earlier are unaffected.
inline void installPoisoningAllocator() {
  static PoisoningAllocator instance{c10::GetAllocator(c10::DeviceType::CPU)};
  static const bool installed = [] {
    c10::SetAllocator(c10::DeviceType::CPU, &instance, /*priority=*/100);
    return true;
  }();
  (void)installed;
}

} // namespace facebook::a11::test
