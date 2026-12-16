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

// Jagged column encoders for EVENT columns.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <cstdint>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include <ATen/ATen.h>

#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/TensorBase.h"
#include "a11/encoder/BatchBuffer.h"
#include "a11/encoder/EventCandidates.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/JaggedColumnEncoder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::rebatch {

// An EVENT COMBINED ROW<ARRAY<ARRAY<T>>...>: each row's events as candidate
// slots, the most any feature has, and a KeyedJaggedTensor of every feature
// over them, read through a binding that decodes each input once for all of
// its slices. The slice that completes a batch writes straight into it.
class JaggedEventCombinedColumnEncoder final : public JaggedColumnEncoder {
 public:
  JaggedEventCombinedColumnEncoder(
      const encoder::ColumnMetadata& metadata,
      const velox::TypePtr& columnType,
      int64_t targetBatchSize)
      : JaggedColumnEncoder(metadata, columnType, targetBatchSize),
        binding_{detail::bindEventCombinedFeatures(
            velox::asRowType(columnType),
            FeatureSelection::fromColumn(metadata))},
        inner_{skippingNulls(*jagged().valueEncoding()->jagged())} {
    // Each row's candidates, as the column's repr holds them, of a full batch,
    // and the [keys, slots] lengths, as many slots as the batch's events.
    const auto schema = detail::resolveTensorSchema(metadata, columnType);
    const auto& events = dynamic_cast<const detail::JaggedSchema&>(*schema);
    repr_ = events.repr();
    boundaries_.init({0}, at::kLong, 0, targetBatchSize);
    slotLengths_.init(
        {0},
        dynamic_cast<const detail::KeyedJaggedSchema&>(*events.values())
            .indexType(),
        0);
  }

  void beginInput(const velox::VectorPtr& column) override {
    binding_.beginInput(*column);
  }

  TensorPtr finishBatch() override {
    if (!streamsEventKeyedJagged()) {
      return JaggedColumnEncoder::finishBatch();
    }
    return endStreamedBatch(buildEvents(numSlots_, 0, {}));
  }

  // The slice that completes a batch writes its slots straight after the
  // batch's earlier ones.
  TensorPtr finishBatchWith(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    if (!streamsEventKeyedJagged()) {
      return JaggedColumnEncoder::finishBatchWith(
          vector, inputOffset, inputLength);
    }
    const auto numCandidates = beginCandidates({inputOffset, inputLength});
    const auto streamedSlots = numSlots_;
    appendBoundaries();
    return endStreamedBatch(buildEvents(
        streamedSlots,
        numCandidates,
        [&](size_t f,
            JaggedFeatureSink& sink,
            detail::JaggedEncodeScratch& scratch) {
          detail::encodeJaggedEventCandidatesInto(
              binding_, inner_, counts_, numCandidates, f, sink, scratch);
        }));
  }

  int64_t reservedBytes(int64_t numRows) const override {
    return JaggedColumnEncoder::reservedBytes(numRows) +
        boundaries_.nextReservedBytes() + slotLengths_.nextReservedBytes();
  }

 private:
  bool encodeInto(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength,
      std::span<JaggedFeatureSink*> sinks,
      detail::JaggedEncodeScratch& scratch) override {
    // One sink per feature.
    if (sinks.size() != binding_.numFeatures()) {
      return false;
    }

    // The rows' candidates, then each feature's events in their slots.
    const auto numCandidates = beginCandidates({inputOffset, inputLength});
    appendBoundaries();
    for (size_t f = 0; f < sinks.size(); ++f) {
      detail::encodeJaggedEventCandidatesInto(
          binding_, inner_, counts_, numCandidates, f, *sinks[f], scratch);
    }
    return true;
  }

  // Begins the slice `range`: each row's candidates, the most events any
  // feature has. Returns the slice's candidates.
  int64_t beginCandidates(detail::VectorRange range) {
    binding_.beginSlice(range);
    if (binding_.numFeatures() == 0) {
      counts_.assign(range.size, 0);
      return 0;
    }
    lists_.clear();
    for (size_t f = 0; f < binding_.numFeatures(); ++f) {
      const auto* events = binding_.getArrayInputStream(f);
      A11_CHECK(
          events != nullptr,
          "EVENT COMBINED feature {} is missing",
          binding_.featureId(f));
      lists_.push_back(events);
    }
    return detail::countEventCandidates(binding_.rows(0), lists_, counts_);
  }

  // Writes the slice's rows' candidates after the batch's earlier rows: each
  // row's count, or its first slot, as the column's repr holds them.
  void appendBoundaries() {
    if (!boundariesPrepared_) {
      boundaries_.prepare(outputSizing());
      boundariesPrepared_ = true;
    }
    const auto numRows = static_cast<int64_t>(counts_.size());
    detail::writeEventBoundaries(
        counts_,
        numSlots_,
        repr_,
        reinterpret_cast<int64_t*>(boundaries_.reserve(numRows)));
    numSlots_ += std::accumulate(counts_.begin(), counts_.end(), int64_t{0});
    boundaries_.commit(numRows);
  }

  // The batch: its KeyedJaggedTensor of candidate slots, the `streamedSlots`
  // and `tailSlots` more, which `encodeTail` writes, under each row's
  // candidates. Ends the batch's buffers.
  TensorPtr buildEvents(
      int64_t streamedSlots,
      int64_t tailSlots,
      const EncodeTail& encodeTail) {
    const auto numKeys = static_cast<int64_t>(binding_.numFeatures());
    slotLengths_.prepare(outputSizing(), numKeys * (streamedSlots + tailSlots));
    auto keyed =
        buildKeyedJagged(streamedSlots, tailSlots, encodeTail, slotLengths_);
    auto boundaries = boundaries_.view();
    boundaries_.release();
    numSlots_ = 0;
    boundariesPrepared_ = false;
    return std::make_shared<JaggedTensor>(
        std::move(keyed), std::move(boundaries), repr_);
  }

  // `inner` under SKIP null handling, as encode() writes the items.
  static encoder::JaggedFeatureMetadata skippingNulls(
      encoder::JaggedFeatureMetadata inner) {
    auto dense = *inner.valueEncoding()->dense();
    dense.nullHandling() = encoder::NullHandling::SKIP;
    inner.valueEncoding()->set_dense(std::move(dense));
    return inner;
  }

  detail::RowFeatureBinding binding_;
  const encoder::JaggedFeatureMetadata inner_;
  JaggedRepr repr_{JaggedRepr::Offsets};
  // The batch's rows' candidates, its [keys, slots] lengths, from the batch's
  // arena, and its slots so far.
  BatchBuffer boundaries_;
  GrowableBuffer slotLengths_;
  int64_t numSlots_{0};
  bool boundariesPrepared_{false};
  // The current slice's features' events, and its rows' candidates.
  std::vector<const detail::ArrayInputStream*> lists_;
  std::vector<int64_t> counts_;
};

// A nested ARRAY<ARRAY<T>> with SINGLE output: one feature, read through an
// input stream that decodes the outer arrays, the inner arrays and their
// elements once per input.
class JaggedEventArrayColumnEncoder final : public JaggedColumnEncoder {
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
    // One feature, and only SINGLE output: the column has no feature keying to
    // build a DICT or LIST from.
    if (outputFormat() != encoder::FeatureOutputFormat::SINGLE ||
        sinks.size() != 1) {
      return false;
    }

    // Copy the slice's nested arrays through the input's decodes.
    detail::encodeJaggedEventArrayInto(
        inputStream_, jagged(), {inputOffset, inputLength}, *sinks[0], scratch);
    return true;
  }

  detail::ArrayInputStream inputStream_;
};

} // namespace facebook::a11::rebatch
