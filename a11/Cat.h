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

#pragma once

#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>

#include "a11/TensorAllocation.h"
#include "a11/TensorBase.h"

namespace facebook::a11 {

// Concatenates `tensors` along `dim` into a new tensor allocated with
// resolveAllocOptions(tensors[0], opts). When the inputs are contiguous CPU
// tensors and `dim` is 0 or 1, it copies them with memcpy, skipping the
// dispatch and per-element work of at::cat; otherwise it calls at::cat_out.
// Like at::cat's fast paths, it trusts the inputs to agree on dtype and on
// every other dimension.
at::Tensor fastCatWithOptions(
    std::span<const at::Tensor> tensors,
    int64_t dim,
    const std::optional<at::TensorOptions>& opts = std::nullopt);

// Free function: N-way cat over a span of TensorPtrs.
inline TensorPtr cat(
    std::span<const TensorPtr> tensors,
    const TensorCatOptions& options = {}) {
  A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
  if (tensors.size() == 1) {
    return materializeTensorWithOptions(tensors[0], options);
  }
  return tensors[0]->cat(tensors.subspan(1), options);
}

// Free function: N-way cat for derived tensor types.
// Handles implicit conversion from shared_ptr<Derived> to TensorPtr.
template <
    typename T,
    std::enable_if_t<std::is_base_of_v<TensorBase, T>, int> = 0>
TensorPtr cat(const std::vector<std::shared_ptr<T>>& tensors) {
  A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
  if (tensors.size() == 1) {
    return tensors[0];
  }
  std::vector<TensorPtr> ptrs(tensors.begin(), tensors.end());
  return ptrs[0]->cat(std::span<const TensorPtr>{ptrs}.subspan(1));
}

} // namespace facebook::a11
