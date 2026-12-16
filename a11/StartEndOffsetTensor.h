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

#include <cstdint>
#include <vector>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/TensorAllocation.h"

namespace facebook::a11 {

// Dense tensor holding [N, 2] start/end offset pairs (batchDim=0).
// Overrides cat() to cumulatively shift offsets so that merged batches
// reference non-overlapping ranges, matching the legacy
// DICT_TENSOR_2D_START_END_OFFSETS batch merger semantics.
class StartEndOffsetTensor : public DenseTensor {
 public:
  explicit StartEndOffsetTensor(at::Tensor tensor)
      : DenseTensor(std::move(tensor), 0) {
    A11_CHECK_EQ(
        this->tensor().dim(), 2, "StartEndOffsetTensor requires a 2D tensor");
    A11_CHECK_EQ(
        this->tensor().size(1),
        2,
        "StartEndOffsetTensor requires dim 1 to be 2 (start, end)");
  }

  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override {
    A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
    A11_CHECK(
        !options.padNonBatchDims,
        "StartEndOffsetTensor::cat does not support padNonBatchDims");

    const auto selfDevice = tensor().device();
    const auto selfDtype = tensor().scalar_type();

    std::vector<at::Tensor> shifted;
    shifted.reserve(tensors.size() + 1);
    shifted.push_back(tensor());

    int64_t currentOffset =
        tensor().numel() > 0 ? tensor().select(1, 1).max().item<int64_t>() : 0;

    for (const auto& t : tensors) {
      const auto* startEndTensor = as<const StartEndOffsetTensor>(t.get());
      auto raw = startEndTensor->tensor();

      A11_CHECK_EQ(
          raw.dim(), 2, "StartEndOffsetTensor::cat expects rank-2 tensors");
      A11_CHECK_EQ(
          raw.size(1),
          2,
          "StartEndOffsetTensor::cat expects dim 1 to be 2 (start, end)");
      A11_CHECK(
          raw.device() == selfDevice,
          "StartEndOffsetTensor::cat expects all tensors on the same device");
      A11_CHECK(
          raw.scalar_type() == selfDtype,
          "StartEndOffsetTensor::cat expects all tensors with the same dtype");

      if (raw.numel() > 0 && currentOffset != 0) {
        raw = raw + currentOffset;
      }
      if (raw.numel() > 0) {
        currentOffset = raw.select(1, 1).max().item<int64_t>();
      }
      shifted.push_back(std::move(raw));
    }

    return std::make_shared<StartEndOffsetTensor>(
        catWithOptions(shifted, 0, options.tensorOptions));
  }

  TensorPtr slice(int64_t start, int64_t length) const override {
    start = resolveSliceStart(start, length);
    auto batchDim = as<const DenseBaseShape>(shape().get())->batchDimension();
    return std::make_shared<StartEndOffsetTensor>(
        tensor().narrow(batchDim, start, length));
  }

  std::string_view serializationTag() const override {
    return kStartEndOffsetTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override {
    return DenseTensor::debugRow(row, options);
  }

  // Its rows hold positions in their batch, which cat() shifts.
  std::vector<uint64_t> hashRows() const override {
    A11_FAIL("{} has no rows to hash", serializationTag());
  }

  c10::IValue toIValue() const override {
    return c10::ivalue::Tuple::create({
        serializationTag(),
        tensor(),
    });
  }

  std::string toString() const override {
    return fmt::format("StartEndOffsetTensor(batchSize={})", batchSize());
  }
};
using StartEndOffsetTensorPtr = std::shared_ptr<const StartEndOffsetTensor>;

} // namespace facebook::a11
