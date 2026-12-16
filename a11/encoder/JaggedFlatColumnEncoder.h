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

// Jagged column encoders for flat features: an ARRAY's, a ROW's or a MAP's,
// an OPAQUE payload's, presence bitmasks, and padded COMBINED rows.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "a11/Exceptions.h"
#include "a11/TensorBase.h"
#include "a11/encoder/BitmaskEncoder.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/JaggedColumnEncoder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::rebatch {

// A FLAT ARRAY<T>, one feature, or a FLAT_WEIGHTED SINGLE MAP<K, V>, one
// feature's keys and their weights, read through an input stream that decodes
// each input once for all of its slices.
class JaggedArrayColumnEncoder final : public JaggedColumnEncoder {
 public:
  using JaggedColumnEncoder::JaggedColumnEncoder;

  void beginInput(const velox::VectorPtr& column) override {
    inputStream_.reset(*column);
  }

 private:
  bool encodeInto(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength,
      std::span<JaggedFeatureSink*> sinks,
      detail::JaggedEncodeScratch& scratch) override {
    // One feature, so one sink.
    if (sinks.size() != 1) {
      return false;
    }

    // Copy the slice's arrays through the input's decodes: a MAP's keys and
    // their weights, or an ARRAY's elements.
    const detail::VectorRange range{inputOffset, inputLength};
    const auto rows = detail::RowRangesView::implicitOutputRows(
        std::span<const detail::VectorRange>(&range, 1));
    if (inputStream_.hasWeights()) {
      detail::encodeJaggedWeightedInto(
          inputStream_, rows, scratch.outer, *sinks[0]);
    } else {
      detail::encodeJaggedArrayInto(
          inputStream_.decoded(),
          jagged(),
          rows,
          inputStream_.elements(),
          scratch.outer,
          *sinks[0]);
    }
    return true;
  }

  detail::ArrayInputStream inputStream_;
};

// A FLAT ROW<ARRAY<T>...> or FLAT_WEIGHTED ROW<MAP<K, V>...>, one feature per
// selected child, or a FLAT MAP<int, ARRAY<T>> or FLAT_WEIGHTED
// MAP<int, MAP<K, V>>, one feature per selected key, read through a binding
// that decodes each input once for all of its slices. A ROW binding rebinds an
// input of another ROW type itself.
template <typename TBinding>
class JaggedFlatColumnEncoder final : public JaggedColumnEncoder {
 public:
  JaggedFlatColumnEncoder(
      TBinding binding,
      const encoder::ColumnMetadata& metadata,
      const velox::TypePtr& columnType,
      int64_t targetBatchSize)
      : JaggedColumnEncoder(metadata, columnType, targetBatchSize),
        binding_{std::move(binding)} {}

  void beginInput(const velox::VectorPtr& column) override {
    binding_.beginInput(*column);
  }

  // A KeyedJaggedTensor batch's completing rows go straight into it: each
  // feature's right after the feature's streamed values.
  TensorPtr finishBatchWith(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    if constexpr (std::is_same_v<TBinding, detail::RowFeatureBinding>) {
      if (streamsKeyedJagged()) {
        const detail::VectorRange range{inputOffset, inputLength};
        binding_.beginSlice(range);
        return finishKeyedJaggedWith(
            inputLength,
            [&](size_t f,
                JaggedFeatureSink& sink,
                detail::JaggedEncodeScratch& scratch) {
              detail::encodeJaggedFlatFeatureInto(
                  binding_, jagged(), range, f, sink, scratch);
            });
      }
    }
    return JaggedColumnEncoder::finishBatchWith(
        vector, inputOffset, inputLength);
  }

 private:
  bool encodeInto(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength,
      std::span<JaggedFeatureSink*> sinks,
      detail::JaggedEncodeScratch& scratch) override {
    // One sink per bound feature.
    if (sinks.size() != binding_.numFeatures()) {
      return false;
    }

    // Stream the slice through the binding beginInput() reset.
    detail::encodeJaggedFlatInto(
        binding_, jagged(), {inputOffset, inputLength}, sinks, scratch);
    return true;
  }

  TBinding binding_;
};

using JaggedFlatRowColumnEncoder =
    JaggedFlatColumnEncoder<detail::RowFeatureBinding>;
using JaggedFlatMapColumnEncoder =
    JaggedFlatColumnEncoder<detail::MapFeatureBinding>;

// An OPAQUE column, flat or nested: its registered encoder expands each
// payload into the selected features, read through an input stream that builds
// the payloads' view once per input.
class JaggedOpaqueColumnEncoder final : public JaggedColumnEncoder {
 public:
  using JaggedColumnEncoder::JaggedColumnEncoder;

  void beginInput(const velox::VectorPtr& column) override {
    inputStream_.reset(column.get());
  }

 private:
  bool encodeInto(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength,
      std::span<JaggedFeatureSink*> sinks,
      detail::JaggedEncodeScratch& /*scratch*/) override {
    // One sink per declared feature: an OPAQUE column has no children to
    // resolve them against, so the declared ids are the output.
    if (!featureSelection_.hasIds() || featureSelection_.ids().empty() ||
        sinks.size() != featureSelection_.ids().size()) {
      return false;
    }

    // The slice's payloads, through the view the input stream builds once.
    detail::emitOpaqueInto(
        *inputStream_.vector().type(),
        inputStream_.getView<std::shared_ptr<void>>(),
        jagged(),
        featureSelection_.ids(),
        {inputOffset, inputLength},
        sinks);
    return true;
  }

  const FeatureSelection featureSelection_{
      FeatureSelection::fromColumn(metadata())};
  detail::InputStream inputStream_;
};

// A bitmask column, a flat ROW<ARRAY<T>...> or grouped
// ROW<ROW<ARRAY<T>...>...>: a KeyedJaggedTensor of each group's presence
// bitmasks, read through its binding, which decodes each input once for all of
// its slices. The slice that completes a batch writes straight into it.
class JaggedBitmaskColumnEncoder final : public JaggedColumnEncoder {
 public:
  JaggedBitmaskColumnEncoder(
      const encoder::ColumnMetadata& metadata,
      const velox::TypePtr& columnType,
      int64_t targetBatchSize)
      : JaggedColumnEncoder(metadata, columnType, targetBatchSize),
        binding_{
            velox::asRowType(columnType),
            FeatureSelection::fromColumn(this->metadata()),
            *this->metadata().encoding()->jagged()} {}

  void beginInput(const velox::VectorPtr& column) override {
    binding_.beginInput(*column);
  }

  TensorPtr finishBatchWith(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    if (!streamsKeyedJagged()) {
      return JaggedColumnEncoder::finishBatchWith(
          vector, inputOffset, inputLength);
    }
    binding_.beginSlice({inputOffset, inputLength});
    return finishKeyedJaggedWith(
        inputLength,
        [&](size_t g,
            JaggedFeatureSink& sink,
            detail::JaggedEncodeScratch& /*scratch*/) {
          binding_.encodeGroupInto(g, sink);
        });
  }

 private:
  bool encodeInto(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength,
      std::span<JaggedFeatureSink*> sinks,
      detail::JaggedEncodeScratch& /*scratch*/) override {
    // One sink per group.
    if (sinks.size() != binding_.numGroups()) {
      return false;
    }
    binding_.beginSlice({inputOffset, inputLength});
    for (size_t g = 0; g < sinks.size(); ++g) {
      binding_.encodeGroupInto(g, *sinks[g]);
    }
    return true;
  }

  detail::BitmaskBinding binding_;
};

} // namespace facebook::a11::rebatch
