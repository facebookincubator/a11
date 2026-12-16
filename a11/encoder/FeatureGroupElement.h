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

// The elements a feature group column encoder builds, one per element of
// the group.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include <ATen/ATen.h>

#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/TensorBase.h"
#include "a11/encoder/BatchBuffer.h"
#include "a11/encoder/DenseEncoder.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/JaggedSinks.h"
#include "a11/encoder/JaggedStream.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::rebatch {

// ----------------------------------------------------------------------------
// FeatureGroupColumnEncoder — a feature group, element by element
// ----------------------------------------------------------------------------

// One element of a feature group over a ROW, built slice by slice across a
// batch from its child of the ROW.
class GroupElement {
 public:
  virtual ~GroupElement() = default;

  // Starts a new input, whose ROW has the element's child at `childIdx`, or
  // lacks it.
  void beginInput(std::optional<velox::column_index_t> childIdx) {
    childIdx_ = childIdx;
  }

  // Bytes the element reserves from the arena for a batch of `numRows` rows.
  virtual int64_t reservedBytes(int64_t numRows) const = 0;

  // Writes `range` of the input, the slice the group began on `row`.
  virtual void append(
      detail::RowInputStream& row,
      detail::VectorRange range,
      detail::JaggedEncodeScratch& scratch) = 0;

  // The batch's tensor, of `numRows` rows. Ends the batch.
  virtual TensorPtr finishBatch(int64_t numRows) = 0;

 protected:
  std::optional<velox::column_index_t> childIdx_;
};

// A jagged element, streamed as its schema declares: its child's events, or
// arrays of items, an OPAQUE child's payloads as its encoder writes them, or
// empty rows when the ROW lacks its child.
class JaggedGroupElement final : public GroupElement {
 public:
  // `metadata`, `schema` and `sizing` must outlive the element.
  JaggedGroupElement(
      const encoder::ColumnMetadata& metadata,
      int64_t featureId,
      const detail::JaggedSchema& schema,
      const SliceSizing& sizing)
      : jagged_{&*metadata.encoding()->jagged()},
        items_{encoder::MetadataView{metadata}.jaggedValues(2)},
        featureId_{featureId},
        schema_{&schema},
        valueType_{leafValueType(schema)},
        sizing_{&sizing},
        stream_{JaggedStream::forSchema(schema)} {}

  int64_t reservedBytes(int64_t /*numRows*/) const override {
    return initedEver_ ? stream_->reservedBytes() : 0;
  }

  void append(
      detail::RowInputStream& row,
      detail::VectorRange range,
      detail::JaggedEncodeScratch& scratch) override {
    // The batch's first slice prepares the stream: from the schema for the
    // first batch, from the batches it has seen after that.
    if (!inited_) {
      if (initedEver_) {
        stream_->reinit(*sizing_);
      } else {
        stream_->init(*schema_, *sizing_);
        initedEver_ = true;
      }
      inited_ = true;
    }

    // A missing child: empty rows.
    if (!childIdx_.has_value()) {
      appendEmpty(range.size);
      return;
    }

    // An OPAQUE child's payloads, read by its type's registered encoder.
    const auto& childType = row.rowType().childAt(*childIdx_);
    if (childType->kind() == velox::TypeKind::OPAQUE) {
      JaggedFeatureSink* sink = stream_.get();
      detail::emitOpaqueInto(
          *childType,
          row.getChildView<std::shared_ptr<void>>(*childIdx_, range),
          *jagged_,
          std::span<const int64_t>(&featureId_, 1),
          range,
          std::span<JaggedFeatureSink*>(&sink, 1));
      return;
    }

    // Events, or arrays of items.
    auto& arrays = row.getChildArrays(*childIdx_);
    if (items_.isDense()) {
      detail::encodeJaggedEventArrayInto(
          arrays, *jagged_, row.rows(), *stream_, scratch);
      return;
    }
    detail::encodeJaggedArrayInto(
        arrays.decoded(),
        *jagged_,
        row.rows(),
        arrays.elements(),
        scratch.outer,
        *stream_);
  }

  TensorPtr finishBatch(int64_t /*numRows*/) override {
    inited_ = false;
    return stream_->build();
  }

 private:
  // The type of the values at the bottom of `schema`.
  static at::ScalarType leafValueType(const detail::JaggedSchema& schema) {
    const auto* level = &schema;
    while (const auto* inner = dynamic_cast<const detail::JaggedSchema*>(
               level->values().get())) {
      level = inner;
    }
    return dynamic_cast<const detail::DenseSchema&>(*level->values())
        .valueType();
  }

  // `numRows` empty rows: no events, or no items.
  void appendEmpty(int64_t numRows) {
    if (items_.isDense()) {
      detail::emitEmptyEvents(
          items_, static_cast<int32_t>(numRows), valueType_, *stream_);
      return;
    }
    int64_t base = 0;
    auto* boundaries = stream_->reserveOffsets(numRows, base);
    std::fill_n(
        boundaries,
        numRows,
        stream_->boundaryRepr() == JaggedRepr::Offsets ? base : 0);
    stream_->reserveValues(0, valueType_);
    stream_->commit(0);
    stream_->commitOffsets(numRows);
  }

  const encoder::JaggedFeatureMetadata* jagged_;
  // An EVENT element's items; empty for a flat jagged one.
  const encoder::MetadataView items_;
  const int64_t featureId_;
  const detail::JaggedSchema* schema_;
  const at::ScalarType valueType_;
  const SliceSizing* sizing_;
  std::unique_ptr<JaggedStream> stream_;
  bool inited_{false};
  bool initedEver_{false};
};

// A dense element: its scalar child's value at each row, masked as its schema
// declares, in buffers of a full batch.
class DenseGroupElement final : public GroupElement {
 public:
  // `sizing` must outlive the element.
  DenseGroupElement(
      std::shared_ptr<const detail::DenseSchema> schema,
      int64_t targetBatchSize,
      const SliceSizing& sizing)
      : buffers_{std::move(schema)},
        targetBatchSize_{targetBatchSize},
        sizing_{&sizing} {}

  int64_t reservedBytes(int64_t numRows) const override {
    return buffers_.reservedBytes(numRows);
  }

  void append(
      detail::RowInputStream& row,
      detail::VectorRange range,
      detail::JaggedEncodeScratch& /*scratch*/) override {
    A11_CHECK(childIdx_.has_value(), "a dense group element needs its child");

    // The batch's first slice allocates its buffers, which every row of each
    // slice writes.
    if (!buffers_.allocated()) {
      buffers_.allocate(targetBatchSize_, sizing_->arena, /*zero=*/false);
    }
    detail::encodeDenseRowChildInto(
        row,
        *childIdx_,
        range,
        buffers_.data(),
        buffers_.mask(),
        accumulatedRows_);
    accumulatedRows_ += range.size;
  }

  TensorPtr finishBatch(int64_t numRows) override {
    accumulatedRows_ = 0;
    return buffers_.finish(numRows);
  }

 private:
  DenseBuffers buffers_;
  const int64_t targetBatchSize_;
  const SliceSizing* sizing_;
  int64_t accumulatedRows_{0};
};

} // namespace facebook::a11::rebatch
