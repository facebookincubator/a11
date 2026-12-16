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

#include <limits>
#include <optional>

#include <ATen/ATen.h>

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/InputStream.h"

namespace facebook::a11::detail {

/// One dense EMBEDDING feature's [N, D] tensor, built slice by slice across a
/// batch, where D is the widest array among the batch's rows.
///
/// D is known only once the batch is complete, so the buffer takes the width
/// of the batch's first slice and is re-padded when a later slice is wider. A
/// batch of one slice never re-pads. Every slice writes every position of its
/// rows, padding included, so the buffer is allocated without a zero-fill; a
/// re-pad fills only the new columns of the rows so far.
///
/// N need not be known up front either: a slice past the capacity grows the
/// buffer, doubling it, in the same reallocation as any re-pad.
class DenseEmbeddingFeature {
 public:
  /// `addMask` adds a bool mask that is false at padding and null elements.
  /// `outputScalarType`, when set, is the buffer's element type: `scalarType`
  /// itself, or a type that holds every `scalarType` exactly (float into
  /// double). Unset keeps `scalarType`.
  DenseEmbeddingFeature(
      at::ScalarType scalarType,
      bool addMask,
      std::optional<at::ScalarType> outputScalarType = std::nullopt);

  at::ScalarType scalarType() const {
    return outputScalarType_;
  }

  /// Starts a batch sized for `capacity` rows, but for no more rows than
  /// `maxElements` elements hold at the batch's width: a capacity carried from
  /// the previous batch would otherwise take a wider batch's width (see
  /// lastBatchElements()).
  void beginBatch(
      int64_t capacity,
      int64_t maxElements = std::numeric_limits<int64_t>::max());

  /// The elements the last finished batch held, its rows times its width.
  int64_t lastBatchElements() const {
    return lastBatchElements_;
  }

  /// Appends the slice's `rows` of `arrays`, growing the buffer first if the
  /// slice has wider arrays or more rows than it holds.
  void write(ArrayInputStream& arrays, const RowRangesView& rows);

  /// Appends `numRows` rows of padding, for a slice with no arrays for this
  /// feature.
  void writeAbsent(int64_t numRows);

  /// The batch's rows, as a DenseTensor or, with a mask, a DenseMaskedTensor.
  /// Ends the batch.
  TensorPtr finishBatch();

 private:
  // Makes the buffer hold at least `numRows` rows of at least `width`,
  // allocating it on the batch's first slice.
  void reserve(int64_t numRows, int64_t width);

  at::ScalarType inputScalarType_;
  at::ScalarType outputScalarType_;
  bool addMask_;
  int64_t capacity_{0};
  int64_t maxElements_{std::numeric_limits<int64_t>::max()};
  int64_t lastBatchElements_{0};
  int64_t numRows_{0};
  int64_t width_{0};
  at::Tensor data_;
  at::Tensor mask_;
};

} // namespace facebook::a11::detail
