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

#include "a11/FeatureSliceGather.h"

#include <algorithm>
#include <limits>

#include <fmt/core.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/TensorAllocation.h"
#include "a11/TensorShape.h"
#include "secure_lib/secure_string.h"

namespace facebook::a11 {
namespace {

constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();

// Throws unless every length of a feature is in [0, INT64_MAX / batchSize],
// which keeps any sum of at most batchSize of them within int64.
void checkFeatureLengths(
    int64_t feature,
    int64_t minLength,
    int64_t maxLength,
    int64_t batchSize) {
  A11_CHECK_GE(
      minLength,
      0,
      "computeFeatureSliceRanges: feature {} has a negative length",
      feature);
  A11_CHECK_LE(
      maxLength,
      kMaxInt64 / batchSize,
      "computeFeatureSliceRanges: feature {} has a length too large to sum in "
      "int64",
      feature);
}

// Throws if a feature's values would end past INT64_MAX in the flat values.
void checkFeatureOffset(int64_t feature, int64_t featureOffset, int64_t total) {
  A11_CHECK_LE(
      featureOffset,
      kMaxInt64 - total,
      "computeFeatureSliceRanges: lengths overflow int64 at feature {}",
      feature);
}

template <typename T>
void scanCpuLengths(
    const T* data,
    int64_t numFeatures,
    int64_t batchSize,
    int64_t start,
    int64_t end,
    std::vector<int64_t>& starts,
    std::vector<int64_t>& lens) {
  A11_CHECK_EQ(starts.size(), static_cast<size_t>(numFeatures));
  A11_CHECK_EQ(lens.size(), static_cast<size_t>(numFeatures));
  int64_t featureOffset = 0;
  for (int64_t f = 0; f < numFeatures; ++f) {
    const auto* row = data + f * batchSize;
    T minLength = 0;
    T maxLength = 0;
    // Unsigned, so lengths out of range wrap the sum instead of overflowing
    // it; checkFeatureLengths() rejects them before any sum is used.
    const auto sumRange = [&](int64_t from, int64_t to) {
      uint64_t sum = 0;
      for (int64_t b = from; b < to; ++b) {
        sum += static_cast<uint64_t>(row[b]);
        minLength = std::min(minLength, row[b]);
        maxLength = std::max(maxLength, row[b]);
      }
      return sum;
    };
    const auto prefix = sumRange(0, start);
    const auto sliceLen = sumRange(start, end);
    const auto suffix = sumRange(end, batchSize);
    checkFeatureLengths(f, minLength, maxLength, batchSize);
    const auto total = static_cast<int64_t>(prefix + sliceLen + suffix);
    checkFeatureOffset(f, featureOffset, total);
    starts[f] = featureOffset + static_cast<int64_t>(prefix);
    lens[f] = static_cast<int64_t>(sliceLen);
    featureOffset += total;
  }
}

std::pair<at::Tensor, int64_t> allocateDenseGatherOutput(
    const at::Tensor& reference,
    int64_t totalLen,
    const at::TensorOptions& outputOptions) {
  std::vector<int64_t> outputSizes;
  outputSizes.reserve(static_cast<size_t>(reference.dim()));
  outputSizes.push_back(totalLen);
  int64_t rowElements = 1;
  for (int64_t d = 1; d < reference.dim(); ++d) {
    const auto dimSize = reference.size(d);
    outputSizes.push_back(dimSize);
    rowElements *= dimSize;
  }
  auto output = at::empty(outputSizes, outputOptions);
  return {std::move(output), rowElements * reference.element_size()};
}

TensorPtr tryGatherDenseCpu(
    const TensorPtr& values,
    std::span<const int64_t> starts,
    std::span<const int64_t> lens,
    int64_t totalLen) {
  // Exclude subclasses such as StartEndOffsetTensor whose cat() shifts offsets.
  if (!is<DenseTensor>(values.get()) ||
      values->serializationTag() != kDenseTag) {
    return nullptr;
  }
  const auto* dense = as<const DenseTensor>(values.get());
  const auto batchDim =
      as<const DenseBaseShape>(dense->shape().get())->batchDimension();
  const auto& raw = dense->tensor();
  if (batchDim != 0 || !raw.is_cpu() || !raw.is_contiguous() || raw.dim() < 1) {
    return nullptr;
  }

  auto [output, rowBytes] =
      allocateDenseGatherOutput(raw, totalLen, raw.options());
  if (rowBytes > 0) {
    const auto* basePtr = static_cast<const char*>(raw.data_ptr());
    auto* dst = static_cast<char*>(output.data_ptr());
    size_t remainingBytes = static_cast<size_t>(output.nbytes());
    for (size_t f = 0; f < starts.size(); ++f) {
      const auto len = lens[f];
      if (len > 0) {
        const auto bytes = static_cast<size_t>(len) * rowBytes;
        A11_CHECK_EQ(
            try_checked_memcpy(
                dst, remainingBytes, basePtr + starts[f] * rowBytes, bytes),
            0,
            "gatherFeatureSlices: memcpy destination buffer overflow");
        dst += bytes;
        remainingBytes -= bytes;
      }
    }
  }
  return std::make_shared<DenseTensor>(std::move(output), batchDim);
}

} // namespace

void computeFeatureSliceRanges(
    const at::Tensor& lengths,
    int64_t start,
    int64_t length,
    std::vector<int64_t>& starts,
    std::vector<int64_t>& lens) {
  A11_CHECK_EQ(lengths.dim(), 2, "computeFeatureSliceRanges: expected 2D");
  const auto dtype = lengths.scalar_type();
  A11_CHECK(
      dtype == at::kInt || dtype == at::kLong,
      "computeFeatureSliceRanges: lengths dtype must be int32 or int64, got {}",
      fmt::underlying(dtype));
  const auto numFeatures = lengths.size(0);
  const auto batchSize = lengths.size(1);
  A11_CHECK(
      start >= 0 && length >= 0 && start <= batchSize &&
          length <= batchSize - start,
      "computeFeatureSliceRanges: invalid window start={}, length={} for "
      "batchSize={}",
      start,
      length,
      batchSize);
  const auto end = start + length;

  starts.assign(static_cast<size_t>(numFeatures), 0);
  lens.assign(static_cast<size_t>(numFeatures), 0);
  if (numFeatures == 0 || batchSize == 0) {
    return;
  }

  if (lengths.is_cpu()) {
    const auto cpuLengths = lengths.contiguous();
    if (dtype == at::kInt) {
      scanCpuLengths(
          cpuLengths.const_data_ptr<int32_t>(),
          numFeatures,
          batchSize,
          start,
          end,
          starts,
          lens);
    } else {
      scanCpuLengths(
          cpuLengths.const_data_ptr<int64_t>(),
          numFeatures,
          batchSize,
          start,
          end,
          starts,
          lens);
    }
    return;
  }

  // Per-feature totals, lengths before the window, lengths inside it, and
  // smallest and largest lengths, reduced on the device and copied to the
  // host at once.
  const auto [featureMins, featureMaxes] = at::aminmax(lengths, /*dim=*/1);
  const auto featureStats =
      at::stack({
                    lengths.sum(1),
                    lengths.narrow(1, 0, start).sum(1),
                    lengths.narrow(1, start, length).sum(1),
                    featureMins.to(at::kLong),
                    featureMaxes.to(at::kLong),
                })
          .to(at::kCPU)
          .contiguous();
  const auto* totals = featureStats.const_data_ptr<int64_t>();
  const auto* preceding = totals + numFeatures;
  const auto* inside = preceding + numFeatures;
  const auto* minLengths = inside + numFeatures;
  const auto* maxLengths = minLengths + numFeatures;
  int64_t featureOffset = 0;
  for (int64_t f = 0; f < numFeatures; ++f) {
    checkFeatureLengths(f, minLengths[f], maxLengths[f], batchSize);
    checkFeatureOffset(f, featureOffset, totals[f]);
    starts[f] = featureOffset + preceding[f];
    lens[f] = inside[f];
    featureOffset += totals[f];
  }
}

TensorPtr gatherFeatureSlices(
    const TensorPtr& values,
    std::span<const int64_t> starts,
    std::span<const int64_t> lens) {
  A11_CHECK_EQ(
      starts.size(),
      lens.size(),
      "gatherFeatureSlices: starts and lens size mismatch");
  const auto numFeatures = static_cast<int64_t>(starts.size());
  const auto valueSize = values->batchSize();

  int64_t nonEmptyCount = 0;
  int64_t firstNonEmpty = -1;
  int64_t totalLen = 0;
  for (int64_t f = 0; f < numFeatures; ++f) {
    const auto start = starts[f];
    const auto len = lens[f];
    A11_CHECK(
        start >= 0 && len >= 0 && start <= valueSize &&
            len <= valueSize - start,
        "gatherFeatureSlices: invalid feature {} range: start={}, len={}, "
        "size={}",
        f,
        start,
        len,
        valueSize);
    A11_CHECK_LE(
        totalLen,
        std::numeric_limits<int64_t>::max() - len,
        "gatherFeatureSlices: totalLen overflow at feature {}",
        f);
    if (len > 0) {
      if (firstNonEmpty < 0) {
        firstNonEmpty = f;
      }
      ++nonEmptyCount;
      totalLen += len;
    }
  }

  if (nonEmptyCount == 0) {
    return values->slice(0, 0);
  }
  if (nonEmptyCount == 1) {
    return values->slice(starts[firstNonEmpty], lens[firstNonEmpty]);
  }

  if (auto denseResult = tryGatherDenseCpu(values, starts, lens, totalLen)) {
    return denseResult;
  }

  // General path.
  std::vector<TensorPtr> slices;
  slices.reserve(nonEmptyCount);
  for (int64_t f = 0; f < numFeatures; ++f) {
    if (lens[f] > 0) {
      slices.push_back(values->slice(starts[f], lens[f]));
    }
  }
  A11_CHECK(
      !slices.empty(),
      "gatherFeatureSlices: expected non-empty feature slices");
  return slices[0]->cat(std::span<const TensorPtr>(slices).subspan(1));
}

bool canGatherContiguousCpuDenseSlices(std::span<const at::Tensor> rawTensors) {
  if (rawTensors.empty() || rawTensors[0].dim() < 1) {
    return false;
  }
  const auto& reference = rawTensors[0];
  return std::all_of(
      rawTensors.begin(), rawTensors.end(), [&](const at::Tensor& tensor) {
        return tensor.is_cpu() && tensor.is_contiguous() &&
            tensor.scalar_type() == reference.scalar_type() &&
            tensor.dim() == reference.dim() &&
            tensor.sizes().slice(1) == reference.sizes().slice(1);
      });
}

at::Tensor gatherContiguousCpuDenseSlices(
    std::span<const at::Tensor> rawTensors,
    int64_t numFeatures,
    int64_t totalLen,
    std::span<const std::vector<int64_t>> startsPerTensor,
    std::span<const std::vector<int64_t>> lensPerTensor,
    const std::optional<at::TensorOptions>& allocOptions) {
  A11_CHECK(
      canGatherContiguousCpuDenseSlices(rawTensors),
      "gatherContiguousCpuDenseSlices: expected contiguous CPU tensors with "
      "matching dtype and non-batch sizes");
  const auto numTensors = rawTensors.size();
  A11_CHECK_EQ(startsPerTensor.size(), numTensors);
  A11_CHECK_EQ(lensPerTensor.size(), numTensors);
  int64_t gatheredRows = 0;
  for (size_t t = 0; t < numTensors; ++t) {
    A11_CHECK_EQ(startsPerTensor[t].size(), static_cast<size_t>(numFeatures));
    A11_CHECK_EQ(lensPerTensor[t].size(), static_cast<size_t>(numFeatures));
    const auto rows = rawTensors[t].size(0);
    for (int64_t f = 0; f < numFeatures; ++f) {
      const auto start = startsPerTensor[t][f];
      const auto len = lensPerTensor[t][f];
      A11_CHECK(
          start >= 0 && len >= 0 && start <= rows && len <= rows - start,
          "gatherContiguousCpuDenseSlices: invalid slice for feature {} "
          "tensor {}: start={}, len={}, size={}",
          f,
          t,
          start,
          len,
          rows);
      A11_CHECK_LE(
          len,
          totalLen - gatheredRows,
          "gatherContiguousCpuDenseSlices: slices total more than {} rows",
          totalLen);
      gatheredRows += len;
    }
  }
  A11_CHECK_EQ(
      gatheredRows,
      totalLen,
      "gatherContiguousCpuDenseSlices: slices must total totalLen rows");

  auto [output, rowBytes] = allocateDenseGatherOutput(
      rawTensors[0],
      totalLen,
      resolveAllocOptions(rawTensors[0], allocOptions));
  if (rowBytes > 0) {
    std::vector<const char*> basePtrs(numTensors);
    for (size_t t = 0; t < numTensors; ++t) {
      basePtrs[t] = static_cast<const char*>(rawTensors[t].data_ptr());
    }
    auto* dst = static_cast<char*>(output.data_ptr());
    size_t remainingBytes = output.nbytes();
    for (int64_t f = 0; f < numFeatures; ++f) {
      for (size_t t = 0; t < numTensors; ++t) {
        const auto len = lensPerTensor[t][f];
        if (len > 0) {
          const auto bytes = static_cast<size_t>(len) * rowBytes;
          const char* src = basePtrs[t] + startsPerTensor[t][f] * rowBytes;
          A11_CHECK_EQ(
              try_checked_memcpy(dst, remainingBytes, src, bytes),
              0,
              "gatherContiguousCpuDenseSlices: memcpy destination buffer "
              "overflow");
          dst += bytes;
          remainingBytes -= bytes;
        }
      }
    }
  }
  return output;
}

} // namespace facebook::a11
