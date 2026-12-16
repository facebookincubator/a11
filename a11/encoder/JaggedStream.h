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

// The streams a jagged column encoder assembles each feature of a batch in.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <cstdint>
#include <memory>
#include <utility>

#include <ATen/ATen.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/TensorBase.h"
#include "a11/encoder/BatchBuffer.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"

namespace facebook::a11::rebatch {

// Streams one feature's JaggedTensor into growable buffers, reproducing
// JaggedTensor::cat without holding fragments: its rebased offsets into
// offsets_, and the level below them as each kind of stream holds it -- flat
// values (FlatJaggedStream), or another stream (NestedJaggedStream, for EVENT
// and jagged-inner feature group columns). Every level uses 1D offsets,
// matching JaggedTensor::cat's 1D path applied recursively.
//
// Also acts as a JaggedFeatureSink so encodeJaggedInto() can flatten a slice's
// values/weights/mask/offsets straight into these buffers, skipping the
// intermediate fragment tensor that append() would otherwise copy from.
class JaggedStream : public JaggedFeatureSink {
 public:
  // Whether a stream can init() from `schema`, a feature's output schema,
  // before any slice: a jagged level of int64 boundaries over 1-D dense
  // values, weighted, masked or neither, or over another such level, as a
  // nested stream.
  static bool canInitFrom(const detail::TensorSchema& schema) {
    // A jagged level of int64 boundaries.
    const auto* jagged = dynamic_cast<const detail::JaggedSchema*>(&schema);
    if (jagged == nullptr || jagged->boundaryType() != at::kLong) {
      return false;
    }

    // Over 1-D dense values, or another level a stream can init from.
    const auto* values =
        dynamic_cast<const detail::DenseSchema*>(jagged->values().get());
    if (values != nullptr) {
      return values->sizes().size() == 1;
    }
    return canInitFrom(*jagged->values());
  }

  // The stream for `schema`, which it canInitFrom(): nested over another
  // level, else flat.
  static std::unique_ptr<JaggedStream> forSchema(
      const detail::JaggedSchema& schema);

  // Prepares a stream for its first batch from `schema`, which it
  // canInitFrom(). The offsets are reserved for `sizing`'s reserved rows; the
  // values, or a nested stream's inner stream, are deferred until the first
  // slice that writes them, which sizes them for the batch.
  void init(const detail::JaggedSchema& schema, const SliceSizing& sizing) {
    A11_CHECK(
        canInitFrom(schema), "a stream cannot init from {}", schema.toString());
    initOffsets(at::kLong, sizing, /*inner=*/false);
    initLevels(schema, sizing);
  }

  // As init(), for a nested stream's inner stream: its rows per batch are not
  // known, so its offsets are sized by the first slice that writes them too.
  void initInner(
      const detail::JaggedSchema& schema,
      const SliceSizing& sizing) {
    initOffsets(at::kLong, sizing, /*inner=*/true);
    initLevels(schema, sizing);
  }

  // Re-prepares an already-init()-d stream's buffers for a new batch WITHOUT a
  // fragment: each buffer reserves from its capacity or the batches it has
  // seen.  The column's schema (kinds, per-buffer sizes/dtype) is constant
  // across batches, so this reproduces init()'s buffer state from stored
  // config -- letting batches 2..N skip the per-batch first-slice fragment
  // when the slice streams through the sink.
  void reinit(const SliceSizing& sizing) {
    reinitLevels(sizing);
    offsets_->prepare(sizing);
    runningValues_ = 0;
  }

  // Bytes this stream (plus its inner, if nested) reserves from the arena for
  // the next batch -- summed by the encoder to size the arena.
  int64_t reservedBytes() const {
    return levelsReservedBytes() + offsets_->nextReservedBytes();
  }

  void append(const JaggedTensor& jt) {
    const auto* values = jt.values().get();
    const int64_t n = jt.batchSize();
    // a11 JaggedTensor offsets are batchSize-length (one per row), not
    // batchSize+1; reserveView(n) matches the copy below.
    A11_CHECK_EQ(
        jt.boundaries().numel(),
        n,
        "a11 jagged boundaries length must equal batchSize");
    // Every fragment of a column must carry the same boundary representation
    // as the stream adopted from the first one.  A mismatch means some producer
    // disagrees about whether this column emits offsets or lengths -- rebasing
    // lengths (or failing to rebase offsets) would silently corrupt the batch,
    // so fail loudly instead of converting here.
    A11_CHECK_EQ(
        static_cast<int>(jt.repr()),
        static_cast<int>(repr_),
        "jagged fragment representation differs from the stream's");
    auto dst = offsets_->reserveView(n);
    dst.copy_(jt.boundaries());
    // Rebase offsets by the running count of the rows they index into (inner
    // jagged rows when nested, dense elements when leaf) -- JaggedTensor::cat's
    // 1D shift.  Lengths are per-row and never rebase.
    if (repr_ == JaggedRepr::Offsets && runningValues_ != 0) {
      dst.add_(runningValues_);
    }
    offsets_->commit(n);

    appendValues(*values);
    runningValues_ += values->batchSize();
  }

  // Builds the emitted JaggedTensor and releases the buffers (the emitted views
  // keep their storage alive); the next batch re-inits fresh buffers.
  TensorPtr build() {
    auto result =
        std::make_shared<JaggedTensor>(buildValues(), offsets_->view(), repr_);
    endBatch();
    return result;
  }

  // The batch's offsets or lengths so far, one per row.
  const int64_t* boundariesData() const {
    return reinterpret_cast<const int64_t*>(offsets_->data());
  }

  // The number of values the batch holds so far.
  int64_t numValues() const {
    return runningValues_;
  }

  // Ends the batch without building it: releases the buffers, which keep what
  // they held for the next batch's reservation (any views taken keep their
  // storage alive).
  void endBatch() {
    releaseLevels();
    offsets_->release();
  }

  // ---- JaggedFeatureSink: the offsets, at every level ----

  // Reserves numRows int64 slots in the persistent offset buffer and returns
  // the write pointer; the emit core's offset builder writes rebased offsets
  // (0-based cumulative + outBase) straight in, fusing the rebase into the
  // offset pass (no scratch offsets tensor + copy).  outBase = runningValues_
  // (flat: running value count; nested outer: running inner-row count),
  // captured before commit()/commitNestedRows() advances it.  offsets_ is a
  // GrowableBuffer, so it grows if a batch exceeds its reservation.
  int64_t* reserveOffsets(int64_t numRows, int64_t& outBase) override {
    // A lengths column needs no rebase -- the builder writes per-row counts
    // straight into the reserved rows -- so a running base would go unread.
    outBase = repr_ == JaggedRepr::Lengths ? 0 : runningValues_;
    return reinterpret_cast<int64_t*>(offsets_->reserve(numRows));
  }

  void commitOffsets(int64_t numRows) override {
    offsets_->commit(numRows);
  }

  // Lets JaggedEncoder/FeatureGroupEncoder write per-row lengths straight into
  // the reserved rows instead of cumulative offsets, so a lengths column never
  // materializes offsets at all.
  [[nodiscard]] JaggedRepr boundaryRepr() const override {
    return repr_;
  }

 protected:
  // The level below the offsets, as each kind of stream holds it.

  // Prepares it for the first batch from `schema`, deferred, and records the
  // stream's repr.
  virtual void initLevels(
      const detail::JaggedSchema& schema,
      const SliceSizing& sizing) = 0;
  // Re-prepares it for a new batch.
  virtual void reinitLevels(const SliceSizing& sizing) = 0;
  // The bytes it reserves for the next batch.
  virtual int64_t levelsReservedBytes() const = 0;
  // Appends a fragment's values.
  virtual void appendValues(const TensorBase& values) = 0;
  // Builds the batch's values.
  virtual TensorPtr buildValues() = 0;
  // Releases its buffers at the end of a batch.
  virtual void releaseLevels() = 0;

  // The offsets of `dtype`: one per row of the batch, which `sizing` reserves,
  // or for a nested stream's inner stream (`inner`), as many as its first
  // write and the batches it has seen suggest.
  void
  initOffsets(at::ScalarType dtype, const SliceSizing& sizing, bool inner) {
    if (inner) {
      auto offsets = std::make_unique<GrowableBuffer>();
      offsets->init({0}, dtype, 0);
      offsets_ = std::move(offsets);
    } else {
      offsets_ = std::make_unique<BatchBuffer>();
      offsets_->init({0}, dtype, 0, sizing.reservedRows);
    }
    offsets_->prepare(sizing);
  }

  // What offsets_ accumulates, fixed by the column's schema; append() rebases
  // only when it is Offsets.
  JaggedRepr repr_{JaggedRepr::Offsets};
  std::unique_ptr<BatchBuffer> offsets_;
  int64_t runningValues_{0};
};

// A stream whose offsets index flat values: the values in data_, and their
// mask or weights in second_.
class FlatJaggedStream final : public JaggedStream {
 public:
  // The batch's values so far, numValues() of them, and a weighted stream's
  // weights. Only read when there are some, since deferred values have no
  // buffer.
  const char* valuesData() const {
    return data_.data();
  }

  const char* weightsData() const {
    return second_.data();
  }

  // ---- JaggedFeatureSink: the values ----

  // Ids as written, or as the schema holds them when the stream widens ids,
  // as a KeyedJaggedTensor's key streams do.
  [[nodiscard]] at::ScalarType idType(at::ScalarType inputType) const override {
    return widensIds_ ? data_.dtype() : inputType;
  }

  // Lets WEIGHTED ids widen to the type the schema holds them as.
  void widenIds() {
    widensIds_ = true;
  }

  char* reserveValues(int64_t count, at::ScalarType dtype) override {
    A11_CHECK_EQ(
        static_cast<int>(dtype),
        static_cast<int>(data_.dtype()),
        "streamed jagged value dtype changed across slices");
    return data_.reserve(count);
  }

  char* reserveWeights(int64_t count, at::ScalarType dtype) override {
    A11_CHECK_EQ(
        static_cast<int>(dtype),
        static_cast<int>(second_.dtype()),
        "streamed jagged weight dtype changed across slices");
    return second_.reserve(count);
  }

  bool* reserveMask(int64_t count) override {
    A11_CHECK_EQ(
        static_cast<int>(second_.dtype()),
        static_cast<int>(at::kBool),
        "reserveMask requires a bool mask buffer");
    return reinterpret_cast<bool*>(second_.reserve(count));
  }

  void commit(int64_t numValues) override {
    data_.commit(numValues);
    if (kind_ != Kind::NoMask) {
      second_.commit(numValues);
    }
    runningValues_ += numValues;
  }

 protected:
  void initLevels(const detail::JaggedSchema& schema, const SliceSizing& sizing)
      override {
    repr_ = schema.repr();
    valuesBatchDim_ = 0;
    runningValues_ = 0;

    // Its values, and their mask or weights.
    const auto& values =
        dynamic_cast<const detail::DenseSchema&>(*schema.values());
    kind_ = kindOf(values.companion());
    data_.init({0}, values.valueType(), 0);
    data_.prepare(sizing);
    if (kind_ != Kind::NoMask) {
      second_.init(
          {0}, kind_ == Kind::Mask ? at::kBool : values.weightType(), 0);
      second_.prepare(sizing);
    }
  }

  void reinitLevels(const SliceSizing& sizing) override {
    data_.prepare(sizing);
    if (kind_ != Kind::NoMask) {
      second_.prepare(sizing);
    }
  }

  int64_t levelsReservedBytes() const override {
    int64_t total = data_.nextReservedBytes();
    if (kind_ != Kind::NoMask) {
      total += second_.nextReservedBytes();
    }
    return total;
  }

  void appendValues(const TensorBase& values) override {
    if (kind_ == Kind::NoMask) {
      data_.append(as<const DenseTensor>(&values)->tensor());
    } else if (kind_ == Kind::Weighted) {
      const auto* d = as<const DenseWeightedTensor>(&values);
      data_.append(d->tensor());
      second_.append(d->weights());
    } else {
      const auto* d = as<const DenseMaskedTensor>(&values);
      data_.append(d->tensor());
      second_.append(d->mask());
    }
  }

  TensorPtr buildValues() override {
    if (kind_ == Kind::NoMask) {
      return std::make_shared<DenseTensor>(data_.view(), valuesBatchDim_);
    }
    if (kind_ == Kind::Weighted) {
      return std::make_shared<DenseWeightedTensor>(
          data_.view(), second_.view(), valuesBatchDim_);
    }
    return std::make_shared<DenseMaskedTensor>(
        data_.view(), second_.view(), valuesBatchDim_);
  }

  void releaseLevels() override {
    data_.release();
    if (kind_ != Kind::NoMask) {
      second_.release();
    }
  }

 private:
  // What the values carry besides themselves.
  enum class Kind { NoMask, Mask, Weighted };

  // The kind of a stream whose values carry `companion`.
  static Kind kindOf(detail::DenseSchema::Companion companion) {
    switch (companion) {
      case detail::DenseSchema::Companion::kNone:
        return Kind::NoMask;
      case detail::DenseSchema::Companion::kMask:
        return Kind::Mask;
      case detail::DenseSchema::Companion::kWeights:
        return Kind::Weighted;
    }
    A11_FAIL("Unknown dense companion");
  }

  Kind kind_{Kind::NoMask};
  bool widensIds_{false};
  uint32_t valuesBatchDim_{0};
  GrowableBuffer data_;
  GrowableBuffer second_; // mask (Mask) or weights (Weighted)
};

// A stream whose offsets index another stream's rows: an EVENT or
// jagged-inner feature group column. The sink writes its outer offsets via
// reserveOffsets()/commitOffsets() and advances the running inner-row count
// via commitNestedRows(), then drives the inner stream through nestedInner();
// values are only ever reserved on the inner stream.
class NestedJaggedStream final : public JaggedStream {
 public:
  explicit NestedJaggedStream(const detail::JaggedSchema& schema)
      : inner_{forSchema(
            dynamic_cast<const detail::JaggedSchema&>(*schema.values()))} {}

  // ---- JaggedFeatureSink: the inner stream ----

  char* reserveValues(int64_t /*count*/, at::ScalarType /*dtype*/) override {
    A11_FAIL("nested streams reserve values via the inner sink, not the outer");
  }

  char* reserveWeights(int64_t /*count*/, at::ScalarType /*dtype*/) override {
    A11_FAIL(
        "nested streams reserve weights via the inner sink, not the outer");
  }

  bool* reserveMask(int64_t /*count*/) override {
    A11_FAIL("nested streams reserve masks via the inner sink, not the outer");
  }

  void commit(int64_t /*numValues*/) override {
    A11_FAIL("nested streams commit values via the inner sink, not the outer");
  }

  // Exposes the inner stream so encodeJaggedInto can flatten the inner jagged,
  // and advances runningValues_ (the running inner-row count outer offsets
  // rebase onto) -- the sink-path equivalent of append()'s `runningValues_ +=
  // values->batchSize()`.
  JaggedFeatureSink* nestedInner() override {
    return inner_.get();
  }

  void commitNestedRows(int64_t numInnerRows) override {
    runningValues_ += numInnerRows;
  }

 protected:
  void initLevels(const detail::JaggedSchema& schema, const SliceSizing& sizing)
      override {
    repr_ = schema.repr();
    runningValues_ = 0;

    // Its inner stream, whose offsets the first slice sizes too.
    inner_->initInner(
        dynamic_cast<const detail::JaggedSchema&>(*schema.values()), sizing);
  }

  void reinitLevels(const SliceSizing& sizing) override {
    inner_->reinit(sizing);
  }

  int64_t levelsReservedBytes() const override {
    return inner_->reservedBytes();
  }

  void appendValues(const TensorBase& values) override {
    inner_->append(*as<const JaggedTensor>(&values));
  }

  TensorPtr buildValues() override {
    return inner_->build();
  }

  // The inner stream releases its own buffers when it builds.
  void releaseLevels() override {}

 private:
  // Streams the inner jagged (values of the outer jagged).
  std::unique_ptr<JaggedStream> inner_;
};

inline std::unique_ptr<JaggedStream> JaggedStream::forSchema(
    const detail::JaggedSchema& schema) {
  if (dynamic_cast<const detail::JaggedSchema*>(schema.values().get()) !=
      nullptr) {
    return std::make_unique<NestedJaggedStream>(schema);
  }
  return std::make_unique<FlatJaggedStream>();
}

} // namespace facebook::a11::rebatch
