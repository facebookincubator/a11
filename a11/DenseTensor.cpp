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

#include "a11/DenseTensor.h"

#include "a11/Cat.h"

namespace facebook::a11 {

namespace {

// Validates that all tensors in the cat input have the same number of
// dimensions and the same batch dimension as `first`.  Unless arbitrary
// padding is enabled, also validates non-batch dimensions; zero-width padding
// permits only zero-to-positive promotion.  Used by DenseMaskedTensor /
// DenseTensor / DenseWeightedTensor cat() to enforce the same invariants.
template <typename T>
void validateCatInputs(
    const T& first,
    std::span<const TensorPtr> tensors,
    uint32_t batchDim,
    bool padNonBatchDims,
    bool padZeroWidthNonBatchDims) {
  for (const auto& t : tensors) {
    const auto* d = as<const T>(t.get());
    A11_CHECK_EQ(
        first.tensor().dim(),
        d->tensor().dim(),
        "cat: all tensors must have the same number of dimensions");
    A11_CHECK_EQ(
        batchDim,
        as<const DenseBaseShape>(d->shape().get())->batchDimension(),
        "cat: all tensors must have the same batch dimension");
  }
  if (padNonBatchDims) {
    return;
  }
  for (int64_t dim = 0; dim < first.tensor().dim(); ++dim) {
    if (dim == static_cast<int64_t>(batchDim)) {
      continue;
    }
    int64_t expectedSize = first.tensor().size(dim);
    for (const auto& t : tensors) {
      const auto* d = as<const T>(t.get());
      const int64_t actualSize = d->tensor().size(dim);
      if (padZeroWidthNonBatchDims && expectedSize == 0) {
        expectedSize = actualSize;
      } else if (!padZeroWidthNonBatchDims || actualSize != 0) {
        A11_CHECK_EQ(
            expectedSize,
            actualSize,
            "cat: all tensors must have the same non-batch dimension sizes");
      }
    }
  }
}

// Computes the per-dimension max sizes across `first` and all `tensors`.
// The batch-dimension entry is unused by callers (catWithPadding overwrites
// it with the summed batch size, and needsPadding skips it), so we max
// across all dimensions unconditionally for simplicity.
std::vector<int64_t> computeMaxSizes(
    const at::Tensor& first,
    std::span<const TensorPtr> tensors) {
  std::vector<int64_t> maxSizes(first.sizes().begin(), first.sizes().end());
  for (const auto& t : tensors) {
    const auto& other = as<const DenseBaseTensor>(t.get())->tensor();
    for (int64_t dim = 0; dim < first.dim(); ++dim) {
      maxSizes[dim] = std::max(maxSizes[dim], other.size(dim));
    }
  }
  return maxSizes;
}

// Returns true if any tensor has a non-batch dimension smaller than the
// corresponding entry in `maxSizes`.  When false, the cat can short-circuit
// to plain at::cat() since no padding is required.
bool needsPadding(
    std::span<const at::Tensor> tensors,
    const std::vector<int64_t>& maxSizes,
    uint32_t batchDim) {
  for (const auto& t : tensors) {
    for (int64_t dim = 0; dim < t.dim(); ++dim) {
      if (dim != static_cast<int64_t>(batchDim) &&
          t.size(dim) < maxSizes[dim]) {
        return true;
      }
    }
  }
  return false;
}

// Concatenates tensors along batchDim, zero-padding smaller non-batch
// dimensions to match maxSizes.  Allocates a single output tensor and copies
// each source directly into it, avoiding the intermediate padded copies that
// at::constant_pad_nd() + at::cat() would incur.
at::Tensor catWithPadding(
    std::span<const at::Tensor> tensors,
    const std::vector<int64_t>& maxSizes,
    uint32_t batchDim,
    const std::optional<at::TensorOptions>& opts) {
  int64_t totalBatch = 0;
  for (const auto& t : tensors) {
    totalBatch += t.size(batchDim);
  }

  auto outputSizes = maxSizes;
  outputSizes[batchDim] = totalBatch;
  auto output = at::zeros(outputSizes, resolveAllocOptions(tensors[0], opts));

  // For each source, narrow the output to a slice that matches the source's
  // shape (smaller non-batch dims via narrow, the right batch slot via
  // offset+size on batchDim), then copy in.  Untouched output regions stay
  // zero, providing the padding.
  int64_t offset = 0;
  for (const auto& src : tensors) {
    auto dst = output.narrow(batchDim, offset, src.size(batchDim));
    for (int64_t dim = 0; dim < src.dim(); ++dim) {
      if (dim != static_cast<int64_t>(batchDim)) {
        dst = dst.narrow(dim, 0, src.size(dim));
      }
    }
    dst.copy_(src);
    offset += src.size(batchDim);
  }

  return output;
}

} // namespace

TensorPtr DenseMaskedTensor::cat(
    std::span<const TensorPtr> tensors,
    const TensorCatOptions& options) const {
  A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
  auto batchDim = as<const DenseBaseShape>(shape().get())->batchDimension();
  validateCatInputs(
      *this,
      tensors,
      batchDim,
      options.padNonBatchDims,
      options.padZeroWidthNonBatchDims);

  std::vector<at::Tensor> rawTensors;
  std::vector<at::Tensor> rawMasks;
  rawTensors.reserve(tensors.size() + 1);
  rawMasks.reserve(tensors.size() + 1);
  rawTensors.push_back(tensor());
  rawMasks.push_back(mask_);
  for (const auto& t : tensors) {
    const auto* d = as<const DenseMaskedTensor>(t.get());
    rawTensors.push_back(d->tensor());
    rawMasks.push_back(d->mask());
  }

  if (options.padNonBatchDims || options.padZeroWidthNonBatchDims) {
    auto maxSizes = computeMaxSizes(tensor(), tensors);
    if (needsPadding(rawTensors, maxSizes, batchDim)) {
      return std::make_shared<DenseMaskedTensor>(
          catWithPadding(rawTensors, maxSizes, batchDim, options.tensorOptions),
          catWithPadding(rawMasks, maxSizes, batchDim, options.tensorOptions),
          batchDim);
    }
  }
  return std::make_shared<DenseMaskedTensor>(
      fastCatWithOptions(rawTensors, batchDim, options.tensorOptions),
      fastCatWithOptions(rawMasks, batchDim, options.tensorOptions),
      batchDim);
}

TensorPtr DenseTensor::cat(
    std::span<const TensorPtr> tensors,
    const TensorCatOptions& options) const {
  A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
  auto batchDim = as<const DenseBaseShape>(shape().get())->batchDimension();
  validateCatInputs(
      *this,
      tensors,
      batchDim,
      options.padNonBatchDims,
      options.padZeroWidthNonBatchDims);

  std::vector<at::Tensor> rawTensors;
  rawTensors.reserve(tensors.size() + 1);
  rawTensors.push_back(tensor());
  for (const auto& t : tensors) {
    const auto* d = as<const DenseTensor>(t.get());
    rawTensors.push_back(d->tensor());
  }

  if (options.padNonBatchDims || options.padZeroWidthNonBatchDims) {
    auto maxSizes = computeMaxSizes(tensor(), tensors);
    if (needsPadding(rawTensors, maxSizes, batchDim)) {
      return std::make_shared<DenseTensor>(
          catWithPadding(rawTensors, maxSizes, batchDim, options.tensorOptions),
          batchDim);
    }
  }
  return std::make_shared<DenseTensor>(
      fastCatWithOptions(rawTensors, batchDim, options.tensorOptions),
      batchDim);
}

// Weighted tensors do not support either padding mode.  Validation always
// enforces exact non-batch dimension matches.
TensorPtr DenseWeightedTensor::cat(
    std::span<const TensorPtr> tensors,
    const TensorCatOptions& options) const {
  A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
  auto batchDim = as<const DenseBaseShape>(shape().get())->batchDimension();
  validateCatInputs(
      *this,
      tensors,
      batchDim,
      /*padNonBatchDims=*/false,
      /*padZeroWidthNonBatchDims=*/false);

  std::vector<at::Tensor> rawTensors;
  std::vector<at::Tensor> rawWeights;
  rawTensors.reserve(tensors.size() + 1);
  rawWeights.reserve(tensors.size() + 1);
  rawTensors.push_back(tensor());
  rawWeights.push_back(weights());
  for (const auto& t : tensors) {
    const auto* other = as<const DenseWeightedTensor>(t.get());
    rawTensors.push_back(other->tensor());
    rawWeights.push_back(other->weights());
  }
  return std::make_shared<DenseWeightedTensor>(
      catWithOptions(rawTensors, batchDim, options.tensorOptions),
      catWithOptions(rawWeights, batchDim, options.tensorOptions),
      batchDim);
}

} // namespace facebook::a11
