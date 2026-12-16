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

#include "a11/encoder/DenseEmbeddingFeature.h"

#include <algorithm>

#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/encoder/Dispatch.h"
#include "a11/encoder/EmbeddingEncoder.h"

namespace facebook::a11::detail {

namespace {

at::Tensor narrowRows(at::Tensor tensor, int64_t numRows) {
  if (numRows == tensor.size(0)) {
    return tensor;
  }
  return tensor.narrow(0, 0, numRows);
}

} // namespace

DenseEmbeddingFeature::DenseEmbeddingFeature(
    at::ScalarType scalarType,
    bool addMask,
    std::optional<at::ScalarType> outputScalarType)
    : inputScalarType_{scalarType},
      outputScalarType_{outputScalarType.value_or(scalarType)},
      addMask_{addMask} {
  checkAllowedScalarConversion(
      inputScalarType_, outputScalarType_, "EMBEDDING");
}

void DenseEmbeddingFeature::beginBatch(int64_t capacity, int64_t maxElements) {
  capacity_ = capacity;
  maxElements_ = maxElements;
  numRows_ = 0;
  width_ = 0;
  data_ = at::Tensor();
  mask_ = at::Tensor();
}

void DenseEmbeddingFeature::write(
    ArrayInputStream& arrays,
    const RowRangesView& rows) {
  // Measure the slice and make room for it.
  reserve(
      numRows_ + rows.numRows,
      measureEmbeddingChild(arrays.decoded(), arrays.hasNulls(), rows).maxLen);

  // View the elements as their own type; encodeEmbeddingChildInto converts
  // into outputScalarType_ when they differ.
  SourceViewBase elements;
  A11_DISPATCH_ALL_TYPES(inputScalarType_, "DenseEmbeddingFeature::write", [&] {
    elements = arrays.elementsView<scalar_t>();
  });

  // Write every position of the slice's rows, padding included.
  encodeEmbeddingChildInto(
      arrays.decoded(),
      arrays.hasNulls(),
      elements,
      inputScalarType_,
      rows,
      width_,
      data_,
      addMask_ ? &mask_ : nullptr,
      numRows_);
  numRows_ += rows.numRows;
}

void DenseEmbeddingFeature::writeAbsent(int64_t numRows) {
  // Make room for the rows, then pad them.
  reserve(numRows_ + numRows, 0);
  if (width_ > 0 && numRows > 0) {
    data_.narrow(0, numRows_, numRows).zero_();
    if (addMask_) {
      mask_.narrow(0, numRows_, numRows).fill_(false);
    }
  }
  numRows_ += numRows;
}

TensorPtr DenseEmbeddingFeature::finishBatch() {
  A11_CHECK(
      data_.defined(), "DenseEmbeddingFeature finishBatch() before a write");

  // Cut the buffers to the rows written.
  lastBatchElements_ = numRows_ * width_;
  auto data = narrowRows(std::move(data_), numRows_);
  TensorPtr tensor;
  if (addMask_) {
    tensor = std::make_shared<DenseMaskedTensor>(
        std::move(data), narrowRows(std::move(mask_), numRows_), 0);
  } else {
    tensor = std::make_shared<DenseTensor>(std::move(data), 0);
  }

  // Leave the feature empty for the next batch.
  beginBatch(0);
  return tensor;
}

void DenseEmbeddingFeature::reserve(int64_t numRows, int64_t width) {
  // Already large enough.
  if (data_.defined() && numRows <= capacity_ && width <= width_) {
    return;
  }

  // Allocate the larger buffers: the width is exact, and the rows double past
  // the capacity, else keep it within maxElements_.
  width = std::max(width, width_);
  const auto capacity = data_.defined() && numRows > capacity_
      ? std::max(numRows, 2 * capacity_)
      : std::max(
            numRows,
            width == 0 ? capacity_ : std::min(capacity_, maxElements_ / width));
  auto data = at::empty({capacity, width}, outputScalarType_);
  at::Tensor mask;
  if (addMask_) {
    mask = at::empty({capacity, width}, at::kBool);
  }

  // Move the rows so far: they keep their values and get (0, false) in the new
  // columns.
  if (data_.defined() && numRows_ > 0) {
    auto rowsSoFar = data.narrow(0, 0, numRows_);
    rowsSoFar.narrow(1, 0, width_).copy_(data_.narrow(0, 0, numRows_));
    rowsSoFar.narrow(1, width_, width - width_).zero_();
    if (addMask_) {
      auto maskSoFar = mask.narrow(0, 0, numRows_);
      maskSoFar.narrow(1, 0, width_).copy_(mask_.narrow(0, 0, numRows_));
      maskSoFar.narrow(1, width_, width - width_).fill_(false);
    }
  }
  data_ = std::move(data);
  mask_ = std::move(mask);
  capacity_ = capacity;
  width_ = width;
}

} // namespace facebook::a11::detail
