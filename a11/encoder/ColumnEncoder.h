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

// The interface a column encoder implements: it encodes one column of
// a RebatchEncoder's batches, slice by slice.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <cstdint>
#include <memory>

#include "a11/TensorBase.h"
#include "a11/encoder/BufferArenaPool.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11 {

// ----------------------------------------------------------------------------
// ColumnEncoder base — forward-declared in the header for ColumnInfo.
// ----------------------------------------------------------------------------

// A column encoder owns one output column and reads its input through a
// feature binding, or through an input stream when the column has no features
// (see FeatureBinding.h for the layers).

class ColumnEncoder {
 public:
  virtual ~ColumnEncoder() = default;

  // Announces that the slices that follow all come from `column`, until the
  // next call. Column encoders that hold state borrowed from the previous
  // input invalidate it here.
  //
  // Called rather than inferred: comparing vector addresses would accept a new
  // vector allocated where a freed one was.
  virtual void beginInput(const velox::VectorPtr& /*column*/) {}

  // Encodes rows [inputOffset, inputOffset + inputLength) from the vector
  // and appends them to the column encoder's internal buffer.
  virtual void append(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) = 0;

  // Produces the accumulated tensor for all rows seen since the last
  // finishBatch() and resets internal state.
  virtual TensorPtr finishBatch() = 0;

  // append()s the rows that complete the batch, then finishBatch()es. Column
  // encoders that can write these last rows straight into the emitted tensor,
  // instead of buffering them first, override it.
  virtual TensorPtr finishBatchWith(
      const velox::VectorPtr& vector,
      velox::vector_size_t inputOffset,
      velox::vector_size_t inputLength) {
    append(vector, inputOffset, inputLength);
    return finishBatch();
  }

  // Bytes this column will sub-allocate from the arena for a batch of
  // `numRows` rows, or 0 if it cannot tell yet.  Summed by the encoder to size
  // the arena; must equal what the batch then allocates.
  virtual int64_t reservedBytes(int64_t /*numRows*/) const {
    return 0;
  }

  // Provides the arena to sub-allocate this batch's buffers from, or nullptr
  // to allocate them standalone.  Called at the start of every batch, in both
  // modes, before any append().  A buffer whose reservation exceeds the arena's
  // remaining capacity spills to a standalone allocation.
  // Called with nullptr once the batch is emitted, so the encoder holds no
  // arena between batches.
  virtual void beginBatch(const std::shared_ptr<BufferArena>& /*arena*/) {}
};

} // namespace facebook::a11
