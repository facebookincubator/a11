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

// Column encoders for feature group columns, and jagged columns of them.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/TensorBase.h"
#include "a11/encoder/BatchBuffer.h"
#include "a11/encoder/BufferArenaPool.h"
#include "a11/encoder/ColumnEncoder.h"
#include "a11/encoder/FeatureGroupElement.h"
#include "a11/encoder/FeatureGroupRowJaggedEncoder.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/JaggedColumnEncoder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::rebatch {

// A feature group over a ROW: reads through a FeatureGroupRowJaggedEncoder,
// whose binding decodes each input once for all of its slices and rebinds an
// input of another ROW type itself, or through the one-shot encoders for a
// type it does not stream.
class FeatureGroupRowColumnEncoder final : public JaggedColumnEncoder {
 public:
  FeatureGroupRowColumnEncoder(
      const encoder::ColumnMetadata& metadata,
      const velox::TypePtr& columnType,
      int64_t targetBatchSize)
      : JaggedColumnEncoder(metadata, columnType, targetBatchSize) {
    // The row encoder, for a ROW it streams.
    if (columnType->kind() == velox::TypeKind::ROW) {
      if (auto rowEncoder = detail::FeatureGroupRowJaggedEncoder::create(
              velox::asRowType(columnType), *metadata.encoding()->group())) {
        rowEncoder_.emplace(std::move(*rowEncoder));
      }
    }
  }

  void beginInput(const velox::VectorPtr& column) override {
    if (rowEncoder_.has_value()) {
      rowEncoder_->beginInput(*column);
    }
  }

 private:
  TensorPtr encodeFragment(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength,
      detail::JaggedEncodeScratch& scratch) override {
    // A type the row encoder does not stream: the one-shot encoders.
    if (!rowEncoder_.has_value()) {
      return JaggedColumnEncoder::encodeFragment(
          vector, inputOffset, inputLength, scratch);
    }

    // The slice through the input's binding.
    return rowEncoder_->encode({inputOffset, inputLength}, scratch);
  }

  bool encodeInto(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength,
      std::span<JaggedFeatureSink*> sinks,
      detail::JaggedEncodeScratch& scratch) override {
    // A type the row encoder does not stream: the one-shot streaming paths.
    if (!rowEncoder_.has_value()) {
      return facebook::a11::encodeJaggedInto(
          vector, &metadata(), inputOffset, inputLength, sinks, scratch);
    }

    // The slice through the input's binding.
    rowEncoder_->encodeInto({inputOffset, inputLength}, sinks, scratch);
    return true;
  }

  std::optional<detail::FeatureGroupRowJaggedEncoder> rowEncoder_;
};

/// Encodes a feature group over a ROW into a DICT of its elements by id, each
/// built slice by slice from its child as its own encoding declares (see
/// GroupElement): EVENT and flat jagged elements, OPAQUE children, missing
/// ones, and dense scalars. The ROW is read through an input stream that
/// decodes each input once for all of its slices.
class FeatureGroupColumnEncoder final : public ColumnEncoder {
 public:
  // Whether this class encodes `group` over `rowType`: every element of one of
  // the kinds above.
  static bool handles(
      const encoder::FeatureGroupMetadata& group,
      const velox::RowType& rowType) {
    const auto featureIds = elementIds(group);
    const auto children =
        FeatureSelection::fromIds(featureIds)
            .resolveFeatureIds(rowType, /*rejectNonFeatureChildren=*/true)
            .childIndices;
    for (size_t f = 0; f < featureIds.size(); ++f) {
      const auto& encoding = *(*group.features())[f].metadata()->encoding();
      const velox::Type* childType = children[f].has_value()
          ? rowType.childAt(*children[f]).get()
          : nullptr;
      if (!handlesElement(encoding, childType)) {
        return false;
      }
    }
    return true;
  }

  // `metadata` must outlive the encoder.
  FeatureGroupColumnEncoder(
      const encoder::ColumnMetadata& metadata,
      const velox::TypePtr& columnType,
      int64_t targetBatchSize)
      : group_{&*metadata.encoding()->group()},
        featureIds_{elementIds(*group_)},
        selection_{FeatureSelection::fromIds(featureIds_)},
        schema_{detail::resolveTensorSchema(metadata, columnType)},
        sizing_{.reservedRows = targetBatchSize} {
    // An element per entry of the group's DICT, as its schema declares it.
    const auto* dict =
        dynamic_cast<const detail::DictSchema<int64_t>*>(schema_.get());
    A11_CHECK(
        dict != nullptr && dict->entries().size() == featureIds_.size(),
        "feature group emits {}, not a DICT of its elements",
        schema_->toString());
    const auto& elements = *metadata.encoding()->group()->features();
    elements_.reserve(elements.size());
    for (size_t f = 0; f < elements.size(); ++f) {
      const auto& elementSchema = dict->entries()[f].second;
      if (auto dense = std::dynamic_pointer_cast<const detail::DenseSchema>(
              elementSchema)) {
        elements_.push_back(
            std::make_unique<DenseGroupElement>(
                std::move(dense), targetBatchSize, sizing_));
      } else {
        elements_.push_back(
            std::make_unique<JaggedGroupElement>(
                *elements[f].metadata(),
                featureIds_[f],
                dynamic_cast<const detail::JaggedSchema&>(*elementSchema),
                sizing_));
      }
    }

    // Each element's child of the column's ROW, and the type it binds as.
    rowType_ = velox::asRowType(columnType);
    childIndices_ = resolveChildren(*rowType_);
    childTypes_.resize(featureIds_.size());
    for (size_t f = 0; f < featureIds_.size(); ++f) {
      if (childIndices_[f].has_value()) {
        childTypes_[f] = rowType_->childAt(*childIndices_[f]);
      }
    }
  }

  void beginInput(const velox::VectorPtr& column) override {
    // An input of another ROW type rebinds the elements to its children. An
    // equal type under a new pointer is kept, so later inputs sharing it skip
    // the comparison.
    row_.reset(*column);
    if (column->type().get() != rowType_.get()) {
      if (*column->type() != *rowType_) {
        rebind(column->type()->asRow());
      }
      rowType_ = velox::asRowType(column->type());
    }
    for (size_t f = 0; f < elements_.size(); ++f) {
      elements_[f]->beginInput(childIndices_[f]);
    }
  }

  void append(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    // The slice's rows, then each element's of them.
    accumulatedRows_ += inputLength;
    sizing_.batchRows = accumulatedRows_;
    const detail::VectorRange range{inputOffset, inputLength};
    row_.beginSlice(range);
    for (auto& element : elements_) {
      element->append(row_, range, scratch_);
    }
  }

  TensorPtr finishBatch() override {
    // Each element's tensor, keyed by its id.
    std::vector<std::pair<int64_t, TensorPtr>> entries;
    entries.reserve(elements_.size());
    for (size_t f = 0; f < elements_.size(); ++f) {
      entries.emplace_back(
          featureIds_[f], elements_[f]->finishBatch(accumulatedRows_));
    }
    auto result = std::make_shared<DictTensor<int64_t>>(
        std::move(entries), accumulatedRows_);

    // End the batch: the emitted views now solely hold the arena.
    accumulatedRows_ = 0;
    sizing_.batchRows = 0;
    sizing_.arena = nullptr;
    return result;
  }

  int64_t reservedBytes(int64_t numRows) const override {
    int64_t total = 0;
    for (const auto& element : elements_) {
      total += element->reservedBytes(numRows);
    }
    return total;
  }

  void beginBatch(const std::shared_ptr<BufferArena>& arena) override {
    sizing_.arena = arena;
  }

 private:
  // Each element's child of `rowType`, or nullopt when the ROW lacks it.
  std::vector<std::optional<velox::column_index_t>> resolveChildren(
      const velox::RowType& rowType) const {
    return selection_
        .resolveFeatureIds(rowType, /*rejectNonFeatureChildren=*/true)
        .childIndices;
  }

  // Binds the elements to the children of `rowType`, or throws and keeps the
  // bound ones. A child keeps the type it was first bound with, but an OPAQUE
  // child may change its payload type; a child the ROW lacked so far must be
  // one its element takes, other than OPAQUE, as the element's layout came
  // from its metadata, and one the group lays out as the element was built.
  void rebind(const velox::RowType& rowType) {
    // Each element's child of `rowType`, and the type it binds as, checked
    // before either replaces the bound ones.
    auto childIndices = resolveChildren(rowType);
    auto childTypes = childTypes_;
    for (size_t f = 0; f < featureIds_.size(); ++f) {
      if (!childIndices[f].has_value()) {
        continue;
      }
      const auto& childType = rowType.childAt(*childIndices[f]);
      const auto& firstType = childTypes[f];

      // A child the ROW lacked so far, against the element's schema over it.
      if (firstType == nullptr) {
        A11_CHECK(
            takesNewChild(f, *childType),
            "Feature group feature {} is {} in input type {}, which its element, {}, does not take",
            featureIds_[f],
            childType->toString(),
            rowType.toString(),
            elementSchema(f).toString());
        childTypes[f] = childType;
        continue;
      }

      // A child bound before: of the same type, or both OPAQUE.
      const bool bothOpaque = firstType->kind() == velox::TypeKind::OPAQUE &&
          childType->kind() == velox::TypeKind::OPAQUE;
      A11_CHECK(
          bothOpaque || childType->equivalent(*firstType),
          "Feature group feature {} is {} in input type {}, not {} as first bound",
          featureIds_[f],
          childType->toString(),
          rowType.toString(),
          firstType->toString());
    }

    // Every child passed: bind the elements to them.
    childIndices_ = std::move(childIndices);
    childTypes_ = std::move(childTypes);
  }

  // Whether element `f`, built while the ROW lacked its child, takes a child
  // of `childType`: one it encodes, laid out as it was built. Schemas print
  // every field, so equal strings are equal schemas.
  bool takesNewChild(size_t f, const velox::Type& childType) const {
    const auto& element = *(*group_->features())[f].metadata();
    if (childType.kind() == velox::TypeKind::OPAQUE ||
        !handlesElement(*element.encoding(), &childType)) {
      return false;
    }
    const auto schema =
        detail::tryResolveGroupElementSchema(element, childType);
    return schema != nullptr &&
        schema->toString() == elementSchema(f).toString();
  }

  // Element `f`'s entry of the group's DICT.
  const detail::TensorSchema& elementSchema(size_t f) const {
    return *dynamic_cast<const detail::DictSchema<int64_t>&>(*schema_)
                .entries()[f]
                .second;
  }

  // The ids of `group`'s elements, in order.
  static std::vector<int64_t> elementIds(
      const encoder::FeatureGroupMetadata& group) {
    std::vector<int64_t> ids;
    ids.reserve(group.features()->size());
    for (const auto& element : *group.features()) {
      ids.push_back(*element.featureId());
    }
    return ids;
  }

  // Whether an element of `encoding` over `childType`, null when the ROW lacks
  // it, is of a kind this class encodes: a jagged one over an OPAQUE child, a
  // dense scalar, EVENT of SCALAR items, or flat jagged over ARRAY<T> of
  // scalars, the last two possibly missing.
  static bool handlesElement(
      const encoder::FeatureValueEncoding& encoding,
      const velox::Type* childType) {
    // A dense scalar over a scalar child, which keeps a slot per row.
    const encoder::MetadataView view{encoding};
    if (view.isDense()) {
      if (childType == nullptr || !childType->isPrimitiveType() ||
          !view.isScalar()) {
        return false;
      }
      A11_CHECK_NE(
          fmt::underlying(view.nullHandling()),
          fmt::underlying(encoder::NullHandling::SKIP),
          "Dense primitive encoding keeps a slot per value; SKIP is not supported");
      return true;
    }
    if (!view.isJagged()) {
      return false;
    }

    // A jagged element over an OPAQUE child, as its encoder declares it, which
    // cannot deduplicate its ids.
    if (childType != nullptr && childType->kind() == velox::TypeKind::OPAQUE) {
      A11_CHECK(
          !detail::deduplicatesIds(view.asJagged()),
          "OPAQUE feature group encoding does not support deduplicateFeatureIds");
      return true;
    }

    // EVENT of SCALAR items.
    if (const auto items = view.jaggedValues(2)) {
      return items.isScalar();
    }

    // Flat jagged of SCALAR items over ARRAY<T> of scalars.
    return view.jaggedValues().isScalar() &&
        (childType == nullptr ||
         (childType->kind() == velox::TypeKind::ARRAY &&
          childType->childAt(0)->isPrimitiveType()));
  }

  const encoder::FeatureGroupMetadata* group_;
  const std::vector<int64_t> featureIds_;
  // Borrows featureIds_.
  const FeatureSelection selection_;
  const detail::TensorSchemaPtr schema_;
  // What the elements' buffers are reserved from: the batch's arena, set by
  // beginBatch() and reset in finishBatch(), and its rows so far.
  SliceSizing sizing_;
  std::vector<std::unique_ptr<GroupElement>> elements_;
  // The ROW type the elements are bound to, each element's child of it, and
  // the type each child was first bound with, null until the ROW has it.
  velox::RowTypePtr rowType_;
  std::vector<std::optional<velox::column_index_t>> childIndices_;
  std::vector<velox::TypePtr> childTypes_;
  detail::RowInputStream row_;
  detail::JaggedEncodeScratch scratch_;
  int64_t accumulatedRows_{0};
};

} // namespace facebook::a11::rebatch
