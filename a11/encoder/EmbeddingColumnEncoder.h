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

// Column encoders for dense and jagged EMBEDDING columns.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/ListTensor.h"
#include "a11/TensorBase.h"
#include "a11/encoder/ColumnEncoder.h"
#include "a11/encoder/DenseEmbeddingFeature.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/JaggedEmbeddingBuilder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataView.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::rebatch {

// ----------------------------------------------------------------------------
// DenseEmbeddingColumnEncoder — dense EMBEDDING with per-batch widths
// ----------------------------------------------------------------------------

/// Encodes a dense EMBEDDING column, a ROW of ARRAY<T> features or a
/// MAP<int, ARRAY<T>>, into one zero-padded [N, D] tensor per feature, where D
/// is the widest array among the batch's rows, as encode() does. The binding
/// gives each slice every feature's arrays and rows; each feature builds its
/// tensor across the batch's slices (see DenseEmbeddingFeature).
///
/// `TBinding` is the input's shape: RowFeatureBinding, MapFeatureBinding or,
/// for an ARRAY<T> as one feature, ArrayEmbeddingBinding.
template <typename TBinding>
class DenseEmbeddingColumnEncoder : public ColumnEncoder {
 public:
  // `metadata` must outlive the encoder.
  DenseEmbeddingColumnEncoder(
      TBinding binding,
      std::optional<int64_t> batchSize,
      const encoder::ColumnMetadata& metadata)
      : batchSize_{batchSize},
        outputFormat_{*metadata.outputFormat()},
        binding_{std::move(binding)} {
    // One tensor per feature, with a mask when nulls are masked.
    const encoder::MetadataView view{metadata};
    const bool addMask = view.addsMask();
    const auto valueType = view.asDense().valueType().to_optional();
    for (size_t f = 0; f < binding_.numFeatures(); ++f) {
      features_.emplace_back(
          binding_.scalarType(f),
          addMask,
          detail::leafValueType(valueType, binding_.scalarType(f)));
    }

    // The output formats a dense EMBEDDING column can take.
    A11_CHECK(
        outputFormat_ == encoder::FeatureOutputFormat::LIST ||
            outputFormat_ == encoder::FeatureOutputFormat::DICT ||
            outputFormat_ == encoder::FeatureOutputFormat::SINGLE,
        "EMBEDDING encoding supports LIST, DICT, or SINGLE outputFormat, got {}",
        static_cast<int>(outputFormat_));
    if (outputFormat_ == encoder::FeatureOutputFormat::SINGLE) {
      A11_CHECK_EQ(
          features_.size(),
          1,
          "Dense EMBEDDING SINGLE requires exactly 1 feature");
    }
  }

  void beginInput(const velox::VectorPtr& column) override {
    binding_.beginInput(*column);
  }

  void append(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    // The batch opens on its first slice; a batch-mode batch is that slice.
    if (!batchOpen_) {
      for (auto& feature : features_) {
        feature.beginBatch(batchSize_.value_or(inputLength));
      }
      batchOpen_ = true;
    } else {
      A11_CHECK(
          batchSize_.has_value(), "A batch-mode batch is a single append()");
    }

    // Write each feature's rows of the slice; a feature with no arrays gets
    // padding.
    binding_.beginSlice({inputOffset, inputLength});
    for (size_t f = 0; f < features_.size(); ++f) {
      if (auto* arrays = binding_.getArrayInputStream(f)) {
        features_[f].write(*arrays, binding_.rows(f));
      } else {
        features_[f].writeAbsent(inputLength);
      }
    }
    numRows_ += inputLength;
  }

  TensorPtr finishBatch() override {
    A11_CHECK(batchOpen_, "Cannot emit before any data is accumulated");
    const auto numRows = numRows_;

    // Each feature's tensor, keyed by its id.
    std::vector<std::pair<int64_t, TensorPtr>> entries;
    entries.reserve(features_.size());
    for (size_t f = 0; f < features_.size(); ++f) {
      entries.emplace_back(binding_.featureId(f), features_[f].finishBatch());
    }

    // Close the batch.
    numRows_ = 0;
    batchOpen_ = false;

    // Wrap the tensors in the output format.
    switch (outputFormat_) {
      case encoder::FeatureOutputFormat::LIST: {
        std::vector<TensorPtr> elements;
        elements.reserve(entries.size());
        for (auto& [id, tensor] : entries) {
          elements.push_back(std::move(tensor));
        }
        return std::make_shared<ListTensor>(std::move(elements), numRows);
      }
      case encoder::FeatureOutputFormat::DICT:
        return std::make_shared<DictTensor<int64_t>>(
            std::move(entries), numRows);
      case encoder::FeatureOutputFormat::SINGLE:
        A11_CHECK_EQ(entries.size(), 1);
        return std::move(entries.begin()->second);
      case encoder::FeatureOutputFormat::COMBINED:
        break;
    }
    A11_FAIL(
        "EMBEDDING encoding supports LIST, DICT, or SINGLE outputFormat, got {}",
        static_cast<int>(outputFormat_));
  }

 private:
  const std::optional<int64_t> batchSize_;
  const encoder::FeatureOutputFormat outputFormat_;
  TBinding binding_;
  std::vector<detail::DenseEmbeddingFeature> features_;
  int64_t numRows_{0};
  bool batchOpen_{false};
};

using DenseEmbeddingRowColumnEncoder =
    DenseEmbeddingColumnEncoder<detail::RowFeatureBinding>;
using DenseEmbeddingMapColumnEncoder =
    DenseEmbeddingColumnEncoder<detail::MapFeatureBinding>;

// An ARRAY column as one feature, read through an input stream that decodes
// each input once for all of its slices: an ARRAY<T> of scalars, or with
// `elements` kArrays, an ARRAY<ARRAY<T>>, whose inner arrays' elements give its
// type.
class ArrayEmbeddingBinding {
 public:
  explicit ArrayEmbeddingBinding(
      const velox::Type& columnType,
      detail::ArrayElements elements = detail::ArrayElements::kScalars)
      : scalarType_{detail::toScalarType(
            elements == detail::ArrayElements::kArrays
                ? columnType.childAt(0)->childAt(0)->kind()
                : columnType.childAt(0)->kind())} {}

  size_t numFeatures() const {
    return 1;
  }
  int64_t featureId(size_t /*f*/) const {
    return 0;
  }
  at::ScalarType scalarType(size_t /*f*/) const {
    return scalarType_;
  }

  void beginInput(const velox::BaseVector& column) {
    input_.reset(column);
  }
  void beginSlice(detail::VectorRange range) {
    range_ = range;
  }
  detail::ArrayInputStream* getArrayInputStream(size_t /*f*/) {
    return &input_;
  }
  detail::RowRangesView rows(size_t /*f*/) const {
    return detail::RowRangesView::implicitOutputRows(
        std::span<const detail::VectorRange>(&range_, 1));
  }

 private:
  const at::ScalarType scalarType_;
  detail::ArrayInputStream input_;
  detail::VectorRange range_{};
};

using DenseEmbeddingArrayColumnEncoder =
    DenseEmbeddingColumnEncoder<ArrayEmbeddingBinding>;

// ----------------------------------------------------------------------------
// JaggedEmbeddingColumnEncoder — jagged EMBEDDING with per-batch widths
// ----------------------------------------------------------------------------

/// Encodes a jagged column with an EMBEDDING leaf (candidates per row)
/// into one JaggedTensor per feature over shared per-row candidate boundaries,
/// as encode() does. The binding gives each slice every feature's candidate
/// lists; the builder lays them out across the batch's slices (see
/// JaggedEmbeddingBuilder).
///
/// `TBinding` is the input's shape: RowFeatureBinding for a ROW of
/// ARRAY<ARRAY<T>> features, to LIST or DICT, or ArrayEmbeddingBinding for a
/// bare ARRAY<ARRAY<T>>, one feature, emitted alone whatever the format.
template <typename TBinding>
class JaggedEmbeddingColumnEncoder : public ColumnEncoder {
 public:
  // `metadata` must outlive the encoder.
  JaggedEmbeddingColumnEncoder(
      TBinding binding,
      std::vector<detail::JaggedEmbeddingBuilder::Feature> features,
      std::optional<int64_t> batchSize,
      const encoder::ColumnMetadata& metadata)
      : batchSize_{batchSize},
        outputFormat_{*metadata.outputFormat()},
        binding_{std::move(binding)},
        column_{
            std::move(features),
            detail::boundaryRepr(metadata),
            detail::JaggedEmbeddingBuilder::addsMask(*metadata.encoding())} {
    // One feature per list the binding reads.
    A11_CHECK_EQ(
        column_.numFeatures(),
        binding_.numFeatures(),
        "Jagged EMBEDDING features must match the binding's");

    // The output formats a jagged EMBEDDING column can take.
    A11_CHECK(
        outputFormat_ != encoder::FeatureOutputFormat::COMBINED,
        "Jagged EMBEDDING encoding supports LIST, DICT, or SINGLE outputFormat, got {}",
        static_cast<int>(outputFormat_));
  }

  void beginInput(const velox::VectorPtr& column) override {
    binding_.beginInput(*column);
  }

  void append(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    // The batch opens on its first slice; a batch-mode batch is that slice,
    // and sizes its candidates exactly. Streaming sizes them for the previous
    // batch's.
    if (!batchOpen_) {
      column_.beginBatch(
          batchSize_.value_or(inputLength),
          batchSize_.has_value() ? lastNumCandidates_ : 0);
      batchOpen_ = true;
    } else {
      A11_CHECK(
          batchSize_.has_value(), "A batch-mode batch is a single append()");
    }
    column_.append(binding_, {inputOffset, inputLength});
  }

  TensorPtr finishBatch() override {
    A11_CHECK(batchOpen_, "Cannot emit before any data is accumulated");
    const auto numRows = column_.numRows();
    lastNumCandidates_ = column_.numCandidates();
    auto entries = column_.finishBatch();
    batchOpen_ = false;

    // A bare ARRAY's one feature alone, whatever the format.
    if constexpr (std::is_same_v<TBinding, ArrayEmbeddingBinding>) {
      return std::move(entries.front().second);
    } else {
      return detail::wrapEntries(std::move(entries), outputFormat_, numRows);
    }
  }

 private:
  const std::optional<int64_t> batchSize_;
  const encoder::FeatureOutputFormat outputFormat_;
  TBinding binding_;
  detail::JaggedEmbeddingBuilder column_;
  int64_t lastNumCandidates_{0};
  bool batchOpen_{false};
};

using JaggedEmbeddingRowColumnEncoder =
    JaggedEmbeddingColumnEncoder<detail::RowFeatureBinding>;
using JaggedEmbeddingArrayColumnEncoder =
    JaggedEmbeddingColumnEncoder<ArrayEmbeddingBinding>;

} // namespace facebook::a11::rebatch
