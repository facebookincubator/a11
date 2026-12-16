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

// Column encoders for dense columns.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ATen/ATen.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/TensorBase.h"
#include "a11/encoder/BatchBuffer.h"
#include "a11/encoder/BufferArenaPool.h"
#include "a11/encoder/ColumnEncoder.h"
#include "a11/encoder/DenseEncoder.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::rebatch {

// `metadata`'s output schema over `type`, which must be one dense tensor.
inline std::shared_ptr<const detail::DenseSchema> denseOutputSchema(
    const encoder::ColumnMetadata& metadata,
    const velox::TypePtr& type) {
  auto schema = detail::resolveTensorSchema(metadata, type);
  auto dense = std::dynamic_pointer_cast<const detail::DenseSchema>(schema);
  A11_CHECK(
      dense != nullptr,
      "dense column of type {} emits {}, not one dense tensor",
      type->toString(),
      schema->toString());
  return dense;
}

// ----------------------------------------------------------------------------
// DenseColumnEncoder — encodes directly into pre-allocated tensors
// ----------------------------------------------------------------------------

/// Pre-allocates data (and optionally mask) tensors at the batch size, or,
/// without one (batch mode), at the length of the batch's single append().
/// Each append() writes directly into the pre-allocated tensor — no temporary
/// tensors are created.  On finishBatch(), returns a narrow view if the batch
/// is partial, avoiding reallocation.
///
/// One subclass per input kind holds that kind's input stream, reset by
/// beginInput(), so every slice of one input reuses the views built for it.
class DenseColumnEncoder : public ColumnEncoder {
 public:
  void append(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    // The batch's first append() allocates its buffers, at the batch size or,
    // in batch mode, at this append's length. The zero-fill is skipped when
    // encodeInto() writes every position itself.
    //
    // Safe despite the buffers being sized for a full target batch that a
    // short batch never fills: finishBatch() only hands out the accumulated
    // rows.
    if (!buffers_.allocated()) {
      buffers_.allocate(
          batchSize_.value_or(inputLength), arena_, !writesEveryPosition_);
    } else {
      A11_CHECK(
          batchSize_.has_value(), "A batch-mode batch is a single append()");
    }
    encodeInto(
        {inputOffset, inputLength},
        buffers_.data(),
        buffers_.mask(),
        accumulatedRows_);
    accumulatedRows_ += inputLength;
  }

  // Hands the batch's buffers to the emitted tensor, so the next batch's first
  // append() allocates again. A batch-mode encoder relies on this to take one
  // append() per input.
  TensorPtr finishBatch() override {
    A11_CHECK(
        buffers_.allocated(), "Cannot emit before any data is accumulated");
    auto result = buffers_.finish(accumulatedRows_);
    accumulatedRows_ = 0;
    return result;
  }

  int64_t reservedBytes(int64_t numRows) const override {
    return buffers_.reservedBytes(numRows);
  }

  void beginBatch(const std::shared_ptr<BufferArena>& arena) override {
    arena_ = arena;
  }

 protected:
  // `metadata` must outlive the encoder; it supplies the feature selection.
  // `dense` is the column's dense settings, or DICT's column-major rewrite of
  // them, held by value so the rewrite copies three scalars rather than the
  // metadata, and `schema` the tensor they encode. `writesEveryPosition`:
  // encodeInto() writes every position of each range it is given, so the
  // buffers need no zero-fill.
  DenseColumnEncoder(
      std::optional<int64_t> batchSize,
      const encoder::ColumnMetadata& metadata,
      encoder::DenseFeatureMetadata dense,
      std::shared_ptr<const detail::DenseSchema> schema,
      bool writesEveryPosition)
      : batchSize_{batchSize},
        dense_{std::move(dense)},
        featureSelection_{FeatureSelection::fromColumn(metadata)},
        writesEveryPosition_{writesEveryPosition},
        buffers_{std::move(schema)} {}

  // Writes `rows` of the current input into `data` (and `mask`), starting at
  // `outputOffset` along the batch dimension.
  virtual void encodeInto(
      detail::VectorRange rows,
      at::Tensor& data,
      at::Tensor* mask,
      int64_t outputOffset) = 0;

  const encoder::DenseFeatureMetadata& dense() const {
    return dense_;
  }

  const FeatureSelection& featureSelection() const {
    return featureSelection_;
  }

  uint32_t batchDimension() const {
    return buffers_.batchDimension();
  }

 private:
  std::optional<int64_t> batchSize_;
  encoder::DenseFeatureMetadata dense_;
  FeatureSelection featureSelection_;
  bool writesEveryPosition_;
  DenseBuffers buffers_;
  int64_t accumulatedRows_{0};
  std::shared_ptr<BufferArena> arena_;
};

class DensePrimitiveColumnEncoder final : public DenseColumnEncoder {
 public:
  DensePrimitiveColumnEncoder(
      std::optional<int64_t> batchSize,
      const encoder::ColumnMetadata& metadata,
      encoder::DenseFeatureMetadata dense,
      std::shared_ptr<const detail::DenseSchema> schema)
      : DenseColumnEncoder(
            batchSize,
            metadata,
            std::move(dense),
            std::move(schema),
            /*writesEveryPosition=*/true) {}

  void beginInput(const velox::VectorPtr& column) override {
    inputStream_.reset(column.get());
  }

 private:
  void encodeInto(
      detail::VectorRange rows,
      at::Tensor& data,
      at::Tensor* mask,
      int64_t outputOffset) override {
    detail::encodeDensePrimitiveInto(
        inputStream_,
        data,
        mask,
        detail::RowRangesView::implicitOutputRows({&rows, 1}),
        outputOffset);
  }

  detail::InputStream inputStream_;
};

class DenseRowColumnEncoder final : public DenseColumnEncoder {
 public:
  DenseRowColumnEncoder(
      const velox::TypePtr& type,
      std::optional<int64_t> batchSize,
      const encoder::ColumnMetadata& metadata,
      encoder::DenseFeatureMetadata dense,
      std::shared_ptr<const detail::DenseSchema> schema)
      : DenseColumnEncoder(
            batchSize,
            metadata,
            std::move(dense),
            std::move(schema),
            /*writesEveryPosition=*/true),
        binding_{detail::bindDenseFeatures(
            velox::asRowType(type),
            featureSelection())} {}

  void beginInput(const velox::VectorPtr& column) override {
    binding_.beginInput(*column);
  }

 private:
  void encodeInto(
      detail::VectorRange rows,
      at::Tensor& data,
      at::Tensor* mask,
      int64_t outputOffset) override {
    detail::encodeDenseRowInto(
        binding_, dense(), data, mask, rows, outputOffset, batchDimension());
  }

  detail::RowFeatureBinding binding_;
};

// Skips missing keys and null values, so its buffers need the zero-fill.
class DenseMapColumnEncoder final : public DenseColumnEncoder {
 public:
  DenseMapColumnEncoder(
      const velox::TypePtr& type,
      std::optional<int64_t> batchSize,
      const encoder::ColumnMetadata& metadata,
      encoder::DenseFeatureMetadata dense,
      std::shared_ptr<const detail::DenseSchema> schema)
      : DenseColumnEncoder(
            batchSize,
            metadata,
            std::move(dense),
            std::move(schema),
            /*writesEveryPosition=*/false),
        binding_{detail::bindDenseFeatures(type->asMap(), featureSelection())} {
  }

  void beginInput(const velox::VectorPtr& column) override {
    binding_.beginInput(*column);
  }

 private:
  void encodeInto(
      detail::VectorRange rows,
      at::Tensor& data,
      at::Tensor* mask,
      int64_t outputOffset) override {
    detail::encodeDenseMapInto(
        binding_, dense(), data, mask, rows, outputOffset, batchDimension());
  }

  detail::MapFeatureBinding binding_;
};

// The dense column encoder for a column of `type`, encoding `schema`.
// `metadata` must outlive it.
inline std::unique_ptr<DenseColumnEncoder> makeDenseColumnEncoder(
    const velox::TypePtr& type,
    std::optional<int64_t> batchSize,
    const encoder::ColumnMetadata& metadata,
    encoder::DenseFeatureMetadata dense,
    std::shared_ptr<const detail::DenseSchema> schema) {
  if (type->isPrimitiveType()) {
    return std::make_unique<DensePrimitiveColumnEncoder>(
        batchSize, metadata, std::move(dense), std::move(schema));
  }
  if (type->kind() == velox::TypeKind::ROW) {
    return std::make_unique<DenseRowColumnEncoder>(
        type, batchSize, metadata, std::move(dense), std::move(schema));
  }
  return std::make_unique<DenseMapColumnEncoder>(
      type, batchSize, metadata, std::move(dense), std::move(schema));
}

// ----------------------------------------------------------------------------
// DenseFeatureViewsColumnEncoder — DICT and SINGLE on top of DenseColumnEncoder
// ----------------------------------------------------------------------------

/// Produces per-feature output from a scalar dense ROW or MAP column by
/// composing DenseColumnEncoder.  Every feature has exactly N values, so each
/// one is a view of the same buffer; jagged and embedding columns, whose
/// features differ in size, are encoded elsewhere.  Internally rewrites the
/// dense encoding to COMBINED + columnMajor=true so the inner dense column
/// encoder pre-allocates a single [F, N] tensor (matching how
/// encodeDenseDictRow does it).  On finishBatch(), splits the [F, N] tensor
/// into F per-feature [N] zero-copy views via select(0, i).  DICT wraps them in
/// a DictTensor<int64_t> keyed by feature id; SINGLE is the one-feature case
/// and returns its only view.  Output is observationally identical to what
/// encode() returns for either format.
class DenseFeatureViewsColumnEncoder : public ColumnEncoder {
 public:
  // `metadata` must outlive the encoder.
  DenseFeatureViewsColumnEncoder(
      std::optional<int64_t> batchSize,
      const encoder::ColumnMetadata& metadata,
      const velox::TypePtr& columnType,
      ResolvedFeatureIds resolvedFeatures)
      : resolvedFeatures_{std::move(resolvedFeatures)},
        single_{
            *metadata.outputFormat() == encoder::FeatureOutputFormat::SINGLE} {
    const auto numFeatures = resolvedFeatures_.featureIds.size();
    A11_CHECK(
        !single_ || numFeatures == 1,
        "Dense SINGLE encoding requires exactly 1 feature, got {}",
        numFeatures);
    // The column's features as one column-major COMBINED column: its schema
    // is the [F, N] tensor the views select from.
    auto combined = metadata;
    combined.outputFormat() = encoder::FeatureOutputFormat::COMBINED;
    combined.encoding()->dense_ref()->isColumnMajor() = true;
    inner_ = makeDenseColumnEncoder(
        columnType,
        batchSize,
        metadata,
        *combined.encoding()->dense(),
        denseOutputSchema(combined, columnType));
  }

  // Forwarded, not inherited: this is a wrapper, so the default no-op would
  // leave the inner column encoder holding views into the previous input while
  // still answering append() from it.
  void beginInput(const velox::VectorPtr& column) override {
    inner_->beginInput(column);
  }

  void append(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    inner_->append(vector, inputOffset, inputLength);
  }

  int64_t reservedBytes(int64_t numRows) const override {
    return inner_->reservedBytes(numRows);
  }

  void beginBatch(const std::shared_ptr<BufferArena>& arena) override {
    inner_->beginBatch(arena);
  }

  TensorPtr finishBatch() override {
    auto base = inner_->finishBatch();
    if (single_) {
      return featureView(base, 0);
    }
    std::vector<std::pair<int64_t, TensorPtr>> entries;
    entries.reserve(resolvedFeatures_.featureIds.size());
    for (size_t i = 0; i < resolvedFeatures_.featureIds.size(); ++i) {
      entries.emplace_back(
          resolvedFeatures_.featureIds[i],
          featureView(base, static_cast<int64_t>(i)));
    }
    return std::make_shared<DictTensor<int64_t>>(
        std::move(entries), base->batchSize());
  }

 private:
  // Feature `feature`'s [N] view of the column-major [F, N] batch.
  static TensorPtr featureView(const TensorPtr& base, int64_t feature) {
    if (const auto* dense = try_as<const DenseMaskedTensor>(base.get())) {
      return std::make_shared<DenseMaskedTensor>(
          dense->tensor().select(0, feature),
          dense->mask().select(0, feature),
          0);
    }
    const auto* noMask = as<const DenseTensor>(base.get());
    return std::make_shared<DenseTensor>(
        noMask->tensor().select(0, feature), 0);
  }

  ResolvedFeatureIds resolvedFeatures_;
  bool single_;
  std::unique_ptr<DenseColumnEncoder> inner_;
};

} // namespace facebook::a11::rebatch
