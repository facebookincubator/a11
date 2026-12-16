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
#include <memory>
#include <optional>

#include <ATen/ATen.h>
#include <folly/CppAttributes.h>

#include "a11/JaggedTensor.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/OpaqueEncoderRegistry.h"
#include "a11/encoder/TensorEncoder.h"

namespace facebook::a11::detail {

/// One-shot JaggedFeatureSink for the allocating encode() path: each reserve*()
/// allocates an exact-size tensor, reserveOffsets() allocates this fragment's
/// offsets tensor with base = 0 (single fragment -> no running rebase), and
/// commit() wraps them into the
/// JaggedTensor(Dense{NoMask,Weighted}/DenseMaskedTensor) that encode()
/// returns.  This lets the allocating leaves (encodeJaggedArray and the
/// weighted encodeWeightedJaggedMapImpl) share the emitJaggedArrayInto /
/// emitWeightedInto offset+flatten cores instead of each keeping a parallel
/// allocating copy.
class TensorSink : public JaggedFeatureSink {
 public:
  explicit TensorSink(JaggedRepr repr) : repr_(repr) {}

  [[nodiscard]] JaggedRepr boundaryRepr() const override;

  char* reserveValues(int64_t count, at::ScalarType dtype) override;

  char* reserveWeights(int64_t count, at::ScalarType dtype) override;

  bool* reserveMask(int64_t count) override;

  int64_t* reserveOffsets(int64_t numRows, int64_t& outBase) override;

  void commitOffsets(int64_t numRows) override;

  void commit(int64_t numValues) override;

  JaggedFeatureSink* nestedInner() override;

  void commitNestedRows(int64_t numInnerRows) override;

  /// Valid after commit() (leaf) or after the inner sink was driven (nested);
  /// the sink is single-use.  Null when the sink was never driven.
  TensorPtr takeResult() &&;

 private:
  at::Tensor values_;
  at::Tensor weights_;
  at::Tensor mask_;
  // For a nested column this holds the OUTER offsets, stored verbatim.
  at::Tensor boundaries_;
  TensorPtr result_;
  // What boundaries_ holds, from the column's metadata.
  JaggedRepr repr_{JaggedRepr::Offsets};
  // Nested columns only: the inner jagged's one-shot sink.
  std::unique_ptr<TensorSink> inner_;
};

/// Wraps one feature's sink to hold its encoder to the drive contract as it
/// writes, rather than inspecting the tensor afterwards. The framework cannot
/// see inside a payload, so the protocol is the only thing it can check: each
/// buffer reserved once and committed once, the counts agreeing, boundaries
/// covering exactly the values written, and weights or a mask sized to match.
/// Nested levels get the same treatment through nestedInner().
///
/// This is what lets the streaming path be checked at all. There is no
/// materialised tensor there to cross-examine, so before this an encoder that
/// reported numRows while driving fewer went unnoticed.
///
/// Per-row boundary rules are enforced as the rows are committed, so a bad
/// boundary is rejected rather than forwarded to the wrapped sink. The rules
/// that depend on the value count cannot be known until the drive is over and
/// are checked by validate(), which the caller must invoke afterwards.
class ValidatingOpaqueSink final : public JaggedFeatureSink {
 public:
  /// `valueTypes` are the types the encoder declared it writes for the
  /// feature; reserving a buffer of any other is rejected.
  ValidatingOpaqueSink(
      JaggedFeatureSink& sink,
      int64_t featureId,
      encoder::OpaqueValueTypes valueTypes)
      : sink_{sink}, featureId_{featureId}, valueTypes_{valueTypes} {}

  char* reserveValues(int64_t count, at::ScalarType dtype) override;

  char* reserveWeights(int64_t count, at::ScalarType dtype) override;

  bool* reserveMask(int64_t count) override;

  int64_t* reserveOffsets(int64_t numRows, int64_t& outBase) override;

  void commit(int64_t numValues) override;

  void commitOffsets(int64_t numRows) override;

  void commitValidatedOffsets(int64_t numRows, int64_t childCount) override;

  /// Null when the wrapped sink has no nested level.
  JaggedFeatureSink* FOLLY_NULLABLE nestedInner() override;

  void commitNestedRows(int64_t numInnerRows) override;

  [[nodiscard]] JaggedRepr boundaryRepr() const override;

  /// Checks what only becomes knowable once the drive is over: that the
  /// encoder wrote every buffer its metadata declares, drove `expectedRows`
  /// rows, and left boundaries covering exactly the values it committed.
  /// Recurses into the nested level for a jagged value encoding.
  void validate(
      int64_t expectedRows,
      const encoder::JaggedFeatureMetadata& metadata) const;

 private:
  void commitOffsetsImpl(
      int64_t numRows,
      std::optional<int64_t> validatedChildCount);

  void validateBoundaries(int64_t childCount) const;

  // Takes the buffer rather than reading reservedBoundaries_: commitOffsets
  // has already null-checked it and is about to clear it.
  void scanBoundaries(const int64_t* FOLLY_NONNULL boundaries, int64_t numRows);

  JaggedFeatureSink& sink_;
  const int64_t featureId_;
  const encoder::OpaqueValueTypes valueTypes_;
  std::unique_ptr<ValidatingOpaqueSink> inner_;
  int64_t* reservedBoundaries_{nullptr};
  int64_t boundaryTotal_{0};
  int64_t lastBoundary_{0};
  int64_t boundaryBase_{0};
  int64_t reservedRows_{0};
  int64_t committedRows_{0};
  int64_t reservedValues_{0};
  int64_t committedValues_{0};
  int64_t reservedWeights_{0};
  int64_t reservedMask_{0};
  int64_t committedNestedRows_{0};
  std::optional<int64_t> validatedChildCount_;
  bool offsetsReserved_{false};
  bool offsetsCommitted_{false};
  bool valuesReserved_{false};
  bool valuesCommitted_{false};
  bool weightsReserved_{false};
  bool maskReserved_{false};
  bool nestedRowsCommitted_{false};
};

/// `numRows` empty rows of an EVENT feature with `items` into `sink`: no
/// events, and no items of `valueType`, with the weights or mask `items`
/// declares. `sink` must have a nested level.
void emitEmptyEvents(
    encoder::MetadataView items,
    int32_t numRows,
    at::ScalarType valueType,
    JaggedFeatureSink& sink);

} // namespace facebook::a11::detail
