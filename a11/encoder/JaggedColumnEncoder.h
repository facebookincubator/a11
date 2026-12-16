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

// The base column encoder for jagged columns, which streams their features
// into streams prepared from the column's output schema.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <ATen/ATen.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/TensorAllocation.h"
#include "a11/TensorBase.h"
#include "a11/encoder/BatchBuffer.h"
#include "a11/encoder/BufferArenaPool.h"
#include "a11/encoder/ColumnEncoder.h"
#include "a11/encoder/EncodeColumn.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/JaggedStream.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::rebatch {

// Writes the rows that complete a KeyedJaggedTensor batch straight into it,
// one feature at a time: the feature's values after those already in `values`,
// and their weights in `weights` when it has them, and its lengths into
// `lengths`, the feature's row of the batch's lengths past its streamed rows. A
// KeyedJaggedTensor column streams SKIP features, so no mask.
class KeyedJaggedTailSink final : public JaggedFeatureSink {
 public:
  KeyedJaggedTailSink(
      GrowableBuffer& values,
      GrowableBuffer* FOLLY_NULLABLE weights,
      int64_t* lengths,
      int64_t numRows)
      : values_{values},
        weights_{weights},
        lengths_{lengths},
        numRows_{numRows} {}

  char* reserveValues(int64_t count, at::ScalarType dtype) override {
    A11_CHECK_EQ(
        static_cast<int>(dtype),
        static_cast<int>(values_.dtype()),
        "KeyedJaggedTensor value dtype changed across slices");
    return values_.reserve(count);
  }

  char* reserveWeights(int64_t count, at::ScalarType dtype) override {
    A11_CHECK(
        weights_ != nullptr,
        "An unweighted KeyedJaggedTensor column has no weights");
    A11_CHECK_EQ(
        static_cast<int>(dtype),
        static_cast<int>(weights_->dtype()),
        "KeyedJaggedTensor weight dtype changed across slices");
    return weights_->reserve(count);
  }

  // Ids as the KeyedJaggedTensor's values hold them.
  [[nodiscard]] at::ScalarType idType(
      at::ScalarType /*inputType*/) const override {
    return values_.dtype();
  }

  bool* reserveMask(int64_t /*count*/) override {
    A11_FAIL("A streamed KeyedJaggedTensor column has no mask");
  }

  int64_t* reserveOffsets(int64_t numRows, int64_t& outBase) override {
    A11_CHECK_EQ(numRows, numRows_, "KeyedJaggedTensor tail row count");
    outBase = 0;
    return lengths_;
  }

  void commit(int64_t numValues) override {
    values_.commit(numValues);
    if (weights_ != nullptr) {
      weights_->commit(numValues);
    }
  }

  void commitOffsets(int64_t numRows) override {
    A11_CHECK_EQ(numRows, numRows_, "KeyedJaggedTensor tail row count");
  }

  [[nodiscard]] JaggedRepr boundaryRepr() const override {
    return JaggedRepr::Lengths;
  }

 private:
  GrowableBuffer& values_;
  GrowableBuffer* FOLLY_NULLABLE weights_;
  int64_t* lengths_;
  int64_t numRows_;
};

/// Encodes jagged and feature group columns.  A column whose output schema its
/// streams can init from -- a JaggedTensor, or a DictTensor<int64_t>/ListTensor
/// of per-feature JaggedTensors, whose (possibly nested) values bottom out in
/// 1-D Dense{NoMask,Weighted}/DenseMaskedTensor leaves -- streams each slice's
/// values (and, for nested EVENT / jagged-inner feature group columns, its
/// inner jagged) into growable buffers and writes rebased offsets into a
/// reserved buffer, cat()-free in finishBatch().  Any other column
/// (KeyedJaggedTensor from COMBINED event, variable-width embedding leaves,
/// dedup) buffers fragments and cat()s them in finishBatch().
///
/// On its own it streams a column by appending each slice's encoded fragment.
/// A subclass per streaming shape overrides encodeInto() to write slices
/// straight into the streams instead.
class JaggedColumnEncoder : public ColumnEncoder {
 public:
  // A column of `columnType` whose output schema its streams can init from
  // streams from its first slice; any other encodes every slice as a fragment.
  JaggedColumnEncoder(
      const encoder::ColumnMetadata& metadata,
      const velox::TypePtr& columnType,
      int64_t targetBatchSize)
      : metadata_{&metadata},
        // Variable-width EMBEDDING leaves need padding across fragments: each
        // slice encodes D as its own widest inner array.
        catOptions_{
            .padNonBatchDims = encoder::MetadataView{metadata}.anyLeaf(
                &encoder::MetadataView::isEmbedding)},
        targetBatchSize_{targetBatchSize},
        sizing_{.reservedRows = targetBatchSize} {
    auto schema = detail::resolveTensorSchema(metadata, columnType);
    if (tryTakeFeatures(*schema)) {
      schema_ = std::move(schema);
      streaming_ = true;
      streams_.reserve(featureSchemas_.size());
      for (const auto* featureSchema : featureSchemas_) {
        streams_.push_back(JaggedStream::forSchema(*featureSchema));
      }

      // A KeyedJaggedTensor's key streams, flat, hold its ids in its index
      // type, which weighted ids widen to.
      if (container_ == Container::KeyedJagged ||
          container_ == Container::EventKeyedJagged) {
        for (auto& stream : streams_) {
          static_cast<FlatJaggedStream&>(*stream).widenIds();
        }
      }
    }
  }

  void append(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) override {
    accumulatedRows_ += inputLength;
    sizing_.batchRows = accumulatedRows_;

    if (!streaming_) {
      gBufferStats().onFragment();
      fragments_.push_back(
          encodeFragment(vector, inputOffset, inputLength, scratch_));
      return;
    }

    // First slice of each batch prepares the buffers (released on emit): the
    // first batch's from the column's schema, and every later batch's from the
    // config stored by the first. Then fall through to stream this slice
    // straight through the sink (or, for an intoDisabled_ shape,
    // encode()+append below).
    if (!streamsInited_) {
      if (streamsInitedEver_) {
        initStreamsFromStored();
      } else {
        initStreamsFromSchema();
      }
    }

    // Buffers are live: flatten this slice straight into them. encodeJaggedInto
    // returns false for shapes it does not stream (e.g. COMBINED/ROW); once
    // that happens the shape is fixed, so fall back to encode()+append
    // thereafter.
    if (!intoDisabled_) {
      if (encodeInto(vector, inputOffset, inputLength, sinkPtrs_, scratch_)) {
        return;
      }
      intoDisabled_ = true;
    }
    gBufferStats().onFragment();
    auto fragment = encodeFragment(vector, inputOffset, inputLength, scratch_);
    appendFragment(*fragment);
  }

  TensorPtr finishBatch() override {
    if (streaming_) {
      A11_CHECK(
          streamsInitedEver_,
          "Cannot emit before any data is accumulated in streaming mode");
      return endStreamedBatch(buildStreamed());
    }
    A11_CHECK(
        !fragments_.empty(), "Cannot emit before any data is accumulated");
    TensorPtr result;
    if (fragments_.size() > 1) {
      result =
          fragments_[0]->cat(std::span(fragments_).subspan(1), catOptions_);
    } else {
      result = materializeTensorWithOptions(fragments_[0], catOptions_);
    }
    fragments_.clear();
    accumulatedRows_ = 0;
    return result;
  }

  int64_t reservedBytes(int64_t numRows) const override {
    A11_CHECK_EQ(numRows, targetBatchSize_);

    // A KeyedJaggedTensor reserves what it emits: its lengths, and its values
    // and weights from the batches it has seen. Its key streams allocate on the
    // heap.
    if (streaming_ && container_ == Container::KeyedJagged) {
      return keyedJaggedLengths_.nextReservedBytes() +
          keyedJaggedValuesReservedBytes();
    }
    if (streaming_ && container_ == Container::EventKeyedJagged) {
      return keyedJaggedValuesReservedBytes();
    }

    if (!streaming_ || !streamsInitedEver_) {
      return 0;
    }
    int64_t total = 0;
    for (const auto& stream : streams_) {
      total += stream->reservedBytes();
    }
    return total;
  }

  void beginBatch(const std::shared_ptr<BufferArena>& arena) override {
    // A KeyedJaggedTensor's key streams only stage earlier slices, which the
    // batch copies into its output: only the output takes the arena.
    if (container_ == Container::KeyedJagged ||
        container_ == Container::EventKeyedJagged) {
      outputSizing_.arena = arena;
      return;
    }
    sizing_.arena = arena;
  }

 protected:
  const encoder::ColumnMetadata& metadata() const {
    return *metadata_;
  }

  const encoder::JaggedFeatureMetadata& jagged() const {
    return *metadata_->encoding()->jagged();
  }

  encoder::FeatureOutputFormat outputFormat() const {
    return *metadata_->outputFormat();
  }

  // Writes feature `f` of a KeyedJaggedTensor batch's completing rows into
  // `sink`.
  using EncodeTail = std::function<
      void(size_t f, JaggedFeatureSink& sink, detail::JaggedEncodeScratch&)>;

  // Whether the column streams a KeyedJaggedTensor per key, so
  // finishKeyedJaggedWith() can complete its batches.
  bool streamsKeyedJagged() const {
    return streaming_ && container_ == Container::KeyedJagged && !intoDisabled_;
  }

  // Whether the column streams an EVENT COMBINED KeyedJaggedTensor per key,
  // whose batches its encoder builds.
  bool streamsEventKeyedJagged() const {
    return streaming_ && container_ == Container::EventKeyedJagged &&
        !intoDisabled_;
  }

  // finishBatch() of a KeyedJaggedTensor batch that `tailRows` more rows
  // complete, which `encodeTail` writes straight into it feature by feature.
  TensorPtr finishKeyedJaggedWith(
      int64_t tailRows,
      const EncodeTail& encodeTail) {
    return endStreamedBatch(buildRowKeyedJagged(tailRows, encodeTail));
  }

  // The batch arena's sizing, which a KeyedJaggedTensor batch's output
  // buffers allocate from, and the bytes its values and weights reserve.
  const SliceSizing& outputSizing() const {
    return outputSizing_;
  }

  int64_t keyedJaggedValuesReservedBytes() const {
    return keyedJaggedValues_.nextReservedBytes() +
        (keyedJaggedWeights_.has_value()
             ? keyedJaggedWeights_->nextReservedBytes()
             : 0);
  }

  // Encodes `inputLength` rows of `vector` from `inputOffset` into a fragment:
  // every slice of a column that does not stream, or that its kernel declines.
  // Uses the one-shot encoder.
  virtual TensorPtr encodeFragment(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength,
      detail::JaggedEncodeScratch& /*scratch*/) {
    return detail::encodeColumn(vector, metadata_, {inputOffset, inputLength});
  }

  // Streams the same rows into `sinks`, one per feature. Returns false when
  // the column's shape does not stream; every later slice then goes through
  // encodeFragment(). Nothing streams by default.
  virtual bool encodeInto(
      const velox::VectorPtr& /*vector*/,
      velox::vector_size_t /*inputOffset*/,
      velox::vector_size_t /*inputLength*/,
      std::span<JaggedFeatureSink*> /*sinks*/,
      detail::JaggedEncodeScratch& /*scratch*/) {
    return false;
  }

 private:
  // What a column's features are emitted in: a bare JaggedTensor, a
  // DictTensor or ListTensor of one per feature, or a KeyedJaggedTensor of
  // every feature, each streamed as its own JaggedTensor of lengths: over the
  // batch's rows, or over its events' candidate slots, under each row's
  // candidates (EVENT COMBINED).
  enum class Container { Single, Dict, List, KeyedJagged, EventKeyedJagged };

  // Records the features of `schema`, the column's output schema, and their
  // container, when a stream holds every one: one bare feature, a
  // KeyedJaggedTensor's keys, or a DICT's or LIST's. False for any other.
  bool tryTakeFeatures(const detail::TensorSchema& schema) {
    // A KeyedJaggedTensor of candidate slots under each row's candidates, or
    // one bare feature.
    if (const auto* jagged =
            dynamic_cast<const detail::JaggedSchema*>(&schema)) {
      if (const auto* keyed = dynamic_cast<const detail::KeyedJaggedSchema*>(
              jagged->values().get())) {
        return tryTakeEventKeyedJagged(*jagged, *keyed);
      }
      return tryTakeEach(Container::Single, {jagged}, {});
    }

    // A feature per KeyedJaggedTensor key.
    if (const auto* keyed =
            dynamic_cast<const detail::KeyedJaggedSchema*>(&schema)) {
      return tryTakeKeyedJagged(*keyed);
    }

    // A feature per DICT entry, by its key.
    if (const auto* dict =
            dynamic_cast<const detail::DictSchema<int64_t>*>(&schema)) {
      std::vector<const detail::TensorSchema*> features;
      std::vector<int64_t> keys;
      for (const auto& [key, feature] : dict->entries()) {
        keys.push_back(key);
        features.push_back(feature.get());
      }
      return tryTakeEach(Container::Dict, features, std::move(keys));
    }

    // A feature per LIST element.
    if (const auto* list = dynamic_cast<const detail::ListSchema*>(&schema)) {
      std::vector<const detail::TensorSchema*> features;
      for (const auto& feature : list->elements()) {
        features.push_back(feature.get());
      }
      return tryTakeEach(Container::List, features, {});
    }
    return false;
  }

  // Records `features` and their `container`, a DICT's by `dictKeys`, when a
  // stream holds every one. False otherwise.
  bool tryTakeEach(
      Container container,
      const std::vector<const detail::TensorSchema*>& features,
      std::vector<int64_t> dictKeys) {
    std::vector<const detail::JaggedSchema*> featureSchemas;
    featureSchemas.reserve(features.size());
    for (const auto* feature : features) {
      if (!JaggedStream::canInitFrom(*feature)) {
        return false;
      }
      featureSchemas.push_back(
          dynamic_cast<const detail::JaggedSchema*>(feature));
    }
    container_ = container;
    dictKeys_ = std::move(dictKeys);
    featureSchemas_ = std::move(featureSchemas);
    return true;
  }

  // Records a feature per KeyedJaggedTensor key of `keyed`, each a jagged level
  // of lengths over the shared values: a flat column's features, unweighted or
  // weighted, or a bitmask column's groups. False for any other.
  bool tryTakeKeyedJagged(const detail::KeyedJaggedSchema& keyed) {
    const auto* values =
        dynamic_cast<const detail::DenseSchema*>(keyed.values().get());
    if (values == nullptr) {
      return false;
    }
    const bool weighted =
        values->companion() == detail::DenseSchema::Companion::kWeights;
    auto keySchema = std::make_shared<const detail::JaggedSchema>(
        keyed.values(), JaggedRepr::Lengths);
    if (values->companion() == detail::DenseSchema::Companion::kMask ||
        !JaggedStream::canInitFrom(*keySchema)) {
      return false;
    }
    container_ = Container::KeyedJagged;
    keys_ = keyed.keys();
    indexType_ = keyed.indexType();
    valueType_ = values->valueType();
    featureSchemas_.assign(keys_.size(), keySchema.get());
    keySchema_ = std::move(keySchema);

    // The output's buffers: the [keys, rows] lengths of a full batch, and the
    // values and their weights, sized from the batches the column has seen.
    keyedJaggedLengths_.init(
        {0},
        indexType_,
        0,
        static_cast<int64_t>(keys_.size()) * targetBatchSize_);
    keyedJaggedValues_.init({0}, valueType_, 0);
    if (weighted) {
      keyedJaggedWeights_.emplace();
      keyedJaggedWeights_->init({0}, values->weightType(), 0);
    }
    return true;
  }

  // Records a feature per key of `keyed`, the KeyedJaggedTensor of candidate
  // slots under each row's candidates that `events` is: each key a jagged
  // level of lengths over the slots, of unweighted values. False for any
  // other.
  bool tryTakeEventKeyedJagged(
      const detail::JaggedSchema& events,
      const detail::KeyedJaggedSchema& keyed) {
    const auto* values =
        dynamic_cast<const detail::DenseSchema*>(keyed.values().get());
    if (values == nullptr ||
        values->companion() != detail::DenseSchema::Companion::kNone) {
      return false;
    }
    auto keySchema = std::make_shared<const detail::JaggedSchema>(
        keyed.values(), JaggedRepr::Lengths);
    if (!JaggedStream::canInitFrom(*keySchema)) {
      return false;
    }
    container_ = Container::EventKeyedJagged;
    keys_ = keyed.keys();
    indexType_ = keyed.indexType();
    valueType_ = values->valueType();
    featureSchemas_.assign(keys_.size(), keySchema.get());
    keySchema_ = std::move(keySchema);

    // The output's values, sized from the batches the column has seen; the
    // encoder holds each row's candidates and the [keys, slots] lengths.
    keyedJaggedValues_.init({0}, valueType_, 0);
    return true;
  }

  // Initializes one stream per feature from its schema, for the column's first
  // batch.
  void initStreamsFromSchema() {
    for (size_t i = 0; i < streams_.size(); ++i) {
      // Candidate slots are as many as the batch's events, not its rows.
      if (container_ == Container::EventKeyedJagged) {
        streams_[i]->initInner(*featureSchemas_[i], sizing_);
      } else {
        streams_[i]->init(*featureSchemas_[i], sizing_);
      }
    }
    rebuildSinkPtrs();
    streamsInited_ = true;
    streamsInitedEver_ = true;
  }

  // Re-prepares the streams' buffers for a new batch from the config stored at
  // initStreamsFromSchema(), without encoding a fragment.
  void initStreamsFromStored() {
    A11_CHECK(
        streamsInitedEver_,
        "initStreamsFromStored requires a prior initStreamsFromSchema()");
    for (auto& stream : streams_) {
      stream->reinit(sizing_);
    }
    rebuildSinkPtrs();
    streamsInited_ = true;
  }

  // Rebuilds sinkPtrs_ from the (stable-address) streams_.  Called once per
  // (re)init rather than per slice, since streams_ addresses are fixed at
  // construction.
  void rebuildSinkPtrs() {
    sinkPtrs_.clear();
    sinkPtrs_.reserve(streams_.size());
    for (auto& stream : streams_) {
      sinkPtrs_.push_back(stream.get());
    }
  }

  // Appends an encoded fragment's per-feature leaves into the live streams.
  // A KeyedJaggedTensor holds no per-feature JaggedTensor to append: its
  // column streams only through its kernel.
  void appendFragment(const TensorBase& fragment) {
    A11_CHECK(
        container_ != Container::KeyedJagged,
        "a KeyedJaggedTensor column streams only through its kernel");
    for (uint32_t i = 0; i < streams_.size(); ++i) {
      streams_[i]->append(leafAt(fragment, i));
    }
  }

  const JaggedTensor& leafAt(const TensorBase& fragment, uint32_t i) const {
    if (container_ == Container::Dict) {
      return *as<const JaggedTensor>(
          as<const DictTensor<int64_t>>(&fragment)->valueAt(i).get());
    }
    if (container_ == Container::List) {
      return *as<const JaggedTensor>(
          as<const ListTensor>(&fragment)->at(i).get());
    }
    return *as<const JaggedTensor>(&fragment); // Single
  }

 protected:
  // Ends a streamed batch: the emitted views now solely hold the arena.
  TensorPtr endStreamedBatch(TensorPtr result) {
    streamsInited_ = false;
    accumulatedRows_ = 0;
    sizing_.arena = nullptr;
    outputSizing_.arena = nullptr;
    return result;
  }

  // The batch's KeyedJaggedTensor: each key's `streamedRows` and then
  // `tailRows` more, which `encodeTail` writes straight after them, so the tail
  // is copied once, into place. Each key's lengths are a row of the [keys,
  // rows] lengths in the index type, laid out in `lengths`, which the caller
  // prepared, and its values follow the previous key's. No keys leave int64
  // values.
  TensorPtr buildKeyedJagged(
      int64_t streamedRows,
      int64_t tailRows,
      const EncodeTail& encodeTail,
      BatchBuffer& lengths) {
    const int64_t numRows = streamedRows + tailRows;
    const auto numKeys = static_cast<int64_t>(streams_.size());

    // One values buffer for every key, of at least the streamed values: it
    // reserves from the batches it has seen, and grows if the tail needs more.
    // It and the lengths come from the batch's arena when it has one.
    int64_t streamedValues = 0;
    if (streamedRows > 0) {
      for (const auto& stream : streams_) {
        streamedValues += stream->numValues();
      }
    }
    keyedJaggedValues_.prepare(outputSizing_, streamedValues);
    GrowableBuffer* weights = nullptr;
    if (keyedJaggedWeights_.has_value()) {
      weights = &*keyedJaggedWeights_;
      weights->prepare(outputSizing_, streamedValues);
    }
    const int64_t numLengths = numKeys * numRows;
    char* lengthsBytes = lengths.reserve(numLengths);

    // Each key: its streamed rows, by raw memcpy since per-key tensor views
    // and ATen copies add up over hundreds of keys per batch, then the tail's.
    // The lengths are converted to the index type as they are copied.
    const auto valueBytes = c10::elementSize(valueType_);
    const auto weightBytes =
        weights != nullptr ? c10::elementSize(weights->dtype()) : 0;
    const auto fill = [&](auto* lengthsData) {
      using TIndex = std::remove_pointer_t<decltype(lengthsData)>;
      constexpr bool kInt64 = std::is_same_v<TIndex, int64_t>;
      for (int64_t key = 0; key < numKeys; ++key) {
        auto* keyLengths = lengthsData + key * numRows;

        // The key's streamed lengths and values.
        if (streamedRows > 0) {
          // A KeyedJaggedTensor's key streams are flat (tryTakeFeatures()).
          const auto& stream =
              static_cast<const FlatJaggedStream&>(*streams_[key]);
          std::copy_n(stream.boundariesData(), streamedRows, keyLengths);
          if (const auto count = stream.numValues(); count > 0) {
            std::memcpy(
                keyedJaggedValues_.reserve(count),
                stream.valuesData(),
                count * valueBytes);
            keyedJaggedValues_.commit(count);
            if (weights != nullptr) {
              std::memcpy(
                  weights->reserve(count),
                  stream.weightsData(),
                  count * weightBytes);
              weights->commit(count);
            }
          }
        }

        // The key's tail. The sink writes int64 lengths: in place, or into
        // tailLengths_ and then converted.
        if (tailRows > 0) {
          int64_t* tailLengths = nullptr;
          if constexpr (kInt64) {
            tailLengths = keyLengths + streamedRows;
          } else {
            tailLengths_.resize(tailRows);
            tailLengths = tailLengths_.data();
          }
          KeyedJaggedTailSink sink(
              keyedJaggedValues_, weights, tailLengths, tailRows);
          encodeTail(static_cast<size_t>(key), sink, scratch_);
          if constexpr (!kInt64) {
            std::copy_n(tailLengths, tailRows, keyLengths + streamedRows);
          }
        }
      }
    };
    if (indexType_ == at::kInt) {
      fill(reinterpret_cast<int32_t*>(lengthsBytes));
    } else {
      fill(reinterpret_cast<int64_t*>(lengthsBytes));
    }
    lengths.commit(numLengths);

    // End the batch: the streams' next reservations, the lengths and the
    // values.
    if (streamedRows > 0) {
      for (auto& stream : streams_) {
        stream->endBatch();
      }
    }
    auto lengthsView = lengths.view().view({numKeys, numRows});
    lengths.release();
    auto values = keyedJaggedValues_.view();
    keyedJaggedValues_.release();
    if (weights != nullptr) {
      auto weightsView = weights->view();
      weights->release();
      return std::make_shared<KeyedJaggedTensor>(
          keys_,
          std::move(lengthsView),
          std::make_shared<DenseWeightedTensor>(
              std::move(values), std::move(weightsView), 0));
    }
    return std::make_shared<KeyedJaggedTensor>(
        keys_,
        std::move(lengthsView),
        std::make_shared<DenseTensor>(std::move(values), 0));
  }

 private:
  // The batch's KeyedJaggedTensor over its rows, `tailRows` of them written by
  // `encodeTail`, in the [keys, rows] lengths of a full batch.
  TensorPtr buildRowKeyedJagged(
      int64_t tailRows,
      const EncodeTail& encodeTail) {
    keyedJaggedLengths_.prepare(outputSizing_);
    return buildKeyedJagged(
        accumulatedRows_, tailRows, encodeTail, keyedJaggedLengths_);
  }

  TensorPtr buildStreamed() {
    if (container_ == Container::KeyedJagged) {
      return buildRowKeyedJagged(0, {});
    }
    if (container_ == Container::Single) {
      // Single always has exactly one stream; guard the access so a
      // future zero-stream Single fails loudly instead of reading out of
      // bounds.
      A11_CHECK(
          !streams_.empty(),
          "buildStreamed: Single container requires an initialized stream");
      return streams_[0]->build();
    }
    // Dict/List: an empty projection (e.g. an all-INPUT_ONLY jagged MAP that
    // converts to empty featureIds) has zero streams; encode()
    // returns the matching empty DICT/LIST, so build one here (empty streams_
    // -> empty built -> empty container) rather than failing.
    std::vector<TensorPtr> built;
    built.reserve(streams_.size());
    for (auto& stream : streams_) {
      built.push_back(stream->build());
    }
    if (container_ == Container::Dict) {
      A11_CHECK_EQ(
          dictKeys_.size(),
          built.size(),
          "dictKeys_ size mismatch with streams");
      std::vector<std::pair<int64_t, TensorPtr>> entries;
      entries.reserve(built.size());
      for (uint32_t i = 0; i < built.size(); ++i) {
        entries.emplace_back(dictKeys_[i], std::move(built[i]));
      }
      return std::make_shared<DictTensor<int64_t>>(
          std::move(entries), accumulatedRows_);
    }
    return std::make_shared<ListTensor>(std::move(built), accumulatedRows_);
  }

  const encoder::ColumnMetadata* metadata_;
  const TensorCatOptions catOptions_;
  int64_t targetBatchSize_;
  int64_t accumulatedRows_{0};

  // Whether the column streams, decided from its output schema at
  // construction.
  bool streaming_{false};
  bool streamsInited_{false};
  // True once initStreamsFromSchema() has run (first-ever slice); gates the
  // per-batch re-prepare (initStreamsFromStored) for batches 2..N.
  bool streamsInitedEver_{false};
  // Set once encodeJaggedInto declines this column's shape; thereafter the
  // streaming path uses encode()+append (the shape is fixed for the column).
  bool intoDisabled_{false};

  Container container_{Container::Single};
  std::vector<int64_t> dictKeys_;
  // The column's output schema, for a column whose streams hold its features,
  // and each feature's: each points into schema_, which owns them for the
  // column's life.
  detail::TensorSchemaPtr schema_;
  std::vector<const detail::JaggedSchema*> featureSchemas_;
  // A KeyedJaggedTensor's keys, the type of its lengths, and of its values,
  // and the schema of each key's stream, which its output schema does not
  // hold.
  std::vector<std::string> keys_;
  at::ScalarType indexType_{at::kLong};
  at::ScalarType valueType_{at::kLong};
  detail::TensorSchemaPtr keySchema_;
  // The buffers each batch's KeyedJaggedTensor is laid out in: its lengths, of
  // a full batch, and its values, reserved at the largest batch so far. Both
  // allocate from outputSizing_, which holds the batch's arena; the values
  // size as a heap buffer did, from no slice.
  BatchBuffer keyedJaggedLengths_;
  GrowableBuffer keyedJaggedValues_;
  // The values' weights, for weighted ids only.
  std::optional<GrowableBuffer> keyedJaggedWeights_;
  SliceSizing outputSizing_;
  // A key's tail lengths, before they are converted to an int32 index type.
  std::vector<int64_t> tailLengths_;
  std::vector<std::unique_ptr<JaggedStream>> streams_;
  // Scratch reused across slices to pass streams_ as JaggedFeatureSink*.
  std::vector<JaggedFeatureSink*> sinkPtrs_;
  // Coalesced-ranges scratch reused across slices (its .ranges vectors keep
  // their heap capacity) so encodeJaggedInto doesn't reallocate per slice.
  detail::JaggedEncodeScratch scratch_;

  // Fallback path (unsupported shapes): buffer fragments, cat on emit.
  std::vector<TensorPtr> fragments_;

  // What the streams' buffers are reserved from: the batch arena, set by
  // beginBatch() and reset in finishBatch() so the emitted views become the
  // arena's owners, and the slice being appended.
  SliceSizing sizing_;
};

} // namespace facebook::a11::rebatch
