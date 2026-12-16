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
#include <vector>

#include <ATen/ATen.h>

#include "a11/Exceptions.h"
#include "a11/TensorBase.h"

namespace facebook::a11 {

// Merge caller-provided allocation options into the source tensor options while
// preserving source dtype, device, and layout. Used when cat output should keep
// value/index properties but opt into allocator choices such as pinned memory.
inline at::TensorOptions resolveAllocOptions(
    const at::Tensor& source,
    const std::optional<at::TensorOptions>& override) {
  if (!override.has_value()) {
    return source.options();
  }
  A11_CHECK(
      !override->has_device(),
      "TensorCatOptions::tensorOptions must not override device");
  A11_CHECK(
      !override->has_layout(),
      "TensorCatOptions::tensorOptions must not override layout");
  return source.options()
      .merge_in(override.value())
      .dtype(source.scalar_type());
}

// Compute the output shape for a cat without allocating, so callers can
// allocate the output tensor with explicit options before using cat_out.
inline std::vector<int64_t> computeCatShape(
    std::span<const at::Tensor> tensors,
    int64_t dim) {
  A11_CHECK(!tensors.empty(), "computeCatShape requires at least one tensor");
  std::vector<int64_t> shape(
      tensors[0].sizes().begin(), tensors[0].sizes().end());
  int64_t totalDim = 0;
  for (const auto& tensor : tensors) {
    totalDim += tensor.size(dim);
  }
  shape[dim] = totalDim;
  return shape;
}

// Preserve the existing at::cat behavior when no allocation options are
// requested; otherwise allocate the output with resolved options and cat into
// it.
inline at::Tensor catWithOptions(
    std::span<const at::Tensor> tensors,
    int64_t dim,
    const std::optional<at::TensorOptions>& opts) {
  A11_CHECK(!tensors.empty(), "catWithOptions requires at least one tensor");
  at::TensorList tensorList(tensors.data(), tensors.size());
  if (!opts.has_value()) {
    return at::cat(tensorList, dim);
  }
  auto output = at::empty(
      computeCatShape(tensors, dim), resolveAllocOptions(tensors[0], opts));
  at::cat_out(output, tensorList, dim);
  return output;
}

// Copy an at::Tensor into newly allocated storage when allocation options are
// requested. This lets legacy conversion-created tensors opt into allocator
// choices such as pinned memory while preserving dtype and contents.
inline at::Tensor materializeTensorWithOptions(
    const at::Tensor& tensor,
    const std::optional<at::TensorOptions>& opts) {
  if (!opts.has_value()) {
    return tensor;
  }
  auto output = at::empty(tensor.sizes(), resolveAllocOptions(tensor, opts));
  output.copy_(tensor);
  return output;
}

// Force a TensorPtr-backed result to be newly allocated with cat options. This
// handles singleton/view paths that would otherwise return an existing tensor.
inline TensorPtr materializeTensorWithOptions(
    const TensorPtr& tensor,
    const TensorCatOptions& options) {
  if (!options.tensorOptions.has_value()) {
    return tensor;
  }
  auto empty = tensor->slice(0, 0);
  return empty->cat(tensor, options);
}

} // namespace facebook::a11
