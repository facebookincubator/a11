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

#include "a11/Cat.h"

#include <algorithm>
#include <cstring>

#include "a11/Exceptions.h"

namespace facebook::a11 {
namespace {

// Whether the output and every input are contiguous CPU tensors with a `dim`
// axis, the cases the memcpy paths below handle.
bool canCatWithMemcpy(
    const at::Tensor& output,
    std::span<const at::Tensor> tensors,
    int64_t dim) {
  if (dim > 1 || !output.is_contiguous() || !output.is_cpu()) {
    return false;
  }
  return std::all_of(
      tensors.begin(), tensors.end(), [dim](const at::Tensor& tensor) {
        return tensor.is_contiguous() && tensor.is_cpu() && tensor.dim() > dim;
      });
}

// Along dim 0 each input is one contiguous block of the output, in order.
void catDim0(at::Tensor& output, std::span<const at::Tensor> tensors) {
  auto* outputData = static_cast<char*>(output.data_ptr());
  const size_t outputBytes = output.nbytes();
  size_t writtenBytes = 0;
  for (const auto& tensor : tensors) {
    const size_t inputBytes = tensor.nbytes();
    if (inputBytes == 0) {
      continue;
    }
    A11_CHECK_LE(writtenBytes + inputBytes, outputBytes);
    std::memcpy(outputData + writtenBytes, tensor.data_ptr(), inputBytes);
    writtenBytes += inputBytes;
  }
  A11_CHECK_EQ(writtenBytes, outputBytes);
}

// Along dim 1 each output row is the inputs' rows side by side: input i's row r
// lands at row r of the output, after the row bytes of inputs 0..i-1.
void catDim1(at::Tensor& output, std::span<const at::Tensor> tensors) {
  // Bytes in one output row: the sum of the inputs' row bytes.
  size_t outputRowBytes = 0;
  for (const auto& tensor : tensors) {
    if (tensor.nbytes() > 0) {
      outputRowBytes += tensor.nbytes() / tensor.size(0);
    }
  }

  // Copy each input's rows into its column slice of the output.
  auto* outputData = static_cast<char*>(output.data_ptr());
  const size_t outputBytes = output.nbytes();
  size_t offsetInRow = 0;
  for (const auto& tensor : tensors) {
    const size_t inputBytes = tensor.nbytes();
    if (inputBytes == 0) {
      continue;
    }
    const auto* inputData = static_cast<const char*>(tensor.data_ptr());
    const auto numRows = static_cast<size_t>(tensor.size(0));
    const size_t inputRowBytes = inputBytes / numRows;
    A11_CHECK_LE(
        (numRows - 1) * outputRowBytes + offsetInRow + inputRowBytes,
        outputBytes);
    for (size_t row = 0; row < numRows; ++row) {
      std::memcpy(
          outputData + row * outputRowBytes + offsetInRow,
          inputData + row * inputRowBytes,
          inputRowBytes);
    }
    offsetInRow += inputRowBytes;
  }
  A11_CHECK_EQ(offsetInRow, outputRowBytes);
}

} // namespace

at::Tensor fastCatWithOptions(
    std::span<const at::Tensor> tensors,
    int64_t dim,
    const std::optional<at::TensorOptions>& opts) {
  A11_CHECK(
      !tensors.empty(), "fastCatWithOptions requires at least one tensor");
  A11_CHECK_GE(dim, 0);

  // Allocate the output, then fill it with memcpy where possible.
  auto output = at::empty(
      computeCatShape(tensors, dim), resolveAllocOptions(tensors[0], opts));
  if (!canCatWithMemcpy(output, tensors, dim)) {
    at::cat_out(output, at::TensorList(tensors.data(), tensors.size()), dim);
  } else if (dim == 0) {
    catDim0(output, tensors);
  } else {
    catDim1(output, tensors);
  }
  return output;
}

} // namespace facebook::a11
