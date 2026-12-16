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

#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "a11/JaggedTensor.h"
#include "a11/TensorBase.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/type/Type.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11 {

class ColumnEncoder;
class BufferArena;
class ArenaPool;

/// One emitted batch: the per-column encoded tensors (input schema order,
/// restricted to columns present in the metadata) plus the arena they were
/// written into.  Carrying the arena WITH the batch ties the batch's backing
/// storage to the batch object itself: a discarded batch drops its arena
/// (releasing an SHM segment back to its pool), and a downstream consumer can
/// recover exactly which arena/segment a batch's tensors live in -- so no
/// separate per-batch bookkeeping can fall out of lockstep with emits.  `arena`
/// is null when the encoder was constructed with no ArenaPool.
struct EncodedBatch {
  std::vector<TensorPtr> tensors;
  std::shared_ptr<BufferArena> arena;
};

/// Accumulates variable-sized Velox RowVectors and produces fixed-size encoded
/// batches.  Fuses rebatching and encoding into a single step: each input is
/// sliced to fit the target batch size, encoded per-column via `encode()`, and
/// accumulated until a full batch is ready.
///
/// Dense columns are pre-allocated at the target batch size and filled via
/// encodeDenseInto().  Jagged and dict columns stream each slice straight into
/// growable buffers (encodeJaggedInto) -- no per-slice fragment is held and no
/// `cat()` runs on emit; shapes the streaming path does not support fall back
/// to accumulating `encode()` fragments and `cat()`-ing them on emit.  Partial
/// final batches are emitted via `flush()` using a narrow view (no
/// reallocation).
class RebatchEncoder {
 public:
  /// Constructs an encoder that produces batches of `targetBatchSize` rows.
  /// `inputType` maps column names from `metadata` to child indices.  The
  /// storage of emitted tensors (dense buffers and the cat outputs of
  /// jagged/dict columns) is allocated from the default CPU allocator.
  /// `arenaPool` supplies the per-batch buffer arena all columns sub-allocate
  /// from.  nullptr (the default) uses NO arena: every buffer is a standalone
  /// allocation from the default CPU allocator.  Pass an explicit pool -- e.g.
  /// a shared-memory-backed one -- to route every
  /// output batch's tensors through that arena implementation.  The pool is
  /// referenced only through the abstract ArenaPool interface, so the encoder
  /// never depends on a concrete (e.g. shared-memory) backing.
  ///
  /// What each column's jagged boundaries hold is NOT a parameter here: it is
  /// carried per column by ColumnMetadata.boundaryRepr, so a schema mixing
  /// lengths and offsets columns encodes correctly.
  RebatchEncoder(
      int64_t targetBatchSize,
      encoder::TensorEncodingMetadata metadata,
      const velox::RowTypePtr& inputType,
      ArenaPool* arenaPool = nullptr);

  /// Same, sharing `metadata` instead of copying it.
  RebatchEncoder(
      int64_t targetBatchSize,
      std::shared_ptr<const encoder::TensorEncodingMetadata> metadata,
      const velox::RowTypePtr& inputType,
      ArenaPool* arenaPool = nullptr);

  ~RebatchEncoder();

  /// Encodes rows from `input` and buffers the results.  May produce zero or
  /// more complete batches depending on input size and buffered state.  Returns
  /// the number of complete batches ready to take, including ones from earlier
  /// calls not taken yet.
  int64_t add(const velox::RowVectorPtr& input);

  /// Returns the next complete batch, or nullopt if none is ready.
  std::optional<EncodedBatch> takeNext();

  /// Flushes remaining buffered rows as a partial batch.  Returns nullopt if
  /// no rows are buffered.
  std::optional<EncodedBatch> flush();

  /// Discards the buffered partial and releases its arena references.
  /// Complete batches ready to take remain unchanged.
  void discardBuffered();

  /// Number of rows buffered but not yet emitted as a complete batch.
  int64_t bufferedRows() const {
    return bufferedRows_;
  }

  /// Number of complete batches ready to take.
  int64_t batchesReady() const {
    return static_cast<int64_t>(batchesReady_.size());
  }

 private:
  struct ColumnInfo {
    std::string name;
    uint32_t childIndex;
    std::unique_ptr<ColumnEncoder> encoder;
  };

  // Encodes and accumulates a range of the input for each column.
  void addVector(
      const velox::RowVectorPtr& input,
      velox::vector_size_t offset,
      velox::vector_size_t length);

  // Builds an EncodedBatch from the column encoders and resets state. With
  // `completing`, its rows [offset, offset + length) complete the batch: each
  // column encoder finishes with them, which lets it write them straight into
  // the emitted tensors.
  EncodedBatch emitBatch(
      const velox::RowVectorPtr& completing = nullptr,
      velox::vector_size_t offset = 0,
      velox::vector_size_t length = 0);

  // Acquires this batch's arena (sized to the sum of the columns' reservations)
  // and hands it to every column, at the start of each batch.
  void beginBatch();

  int64_t targetBatchSize_;
  // The column encoders hold pointers into it.
  std::shared_ptr<const encoder::TensorEncodingMetadata> metadata_;
  // The injected arena pool, or nullptr for no arena (per-buffer standalone
  // allocation).  Non-owning: the caller owns the pool's lifetime.
  ArenaPool* arenaPool_;
  // Forwarded to every encode() this instance drives (see the ctor doc).
  std::vector<ColumnInfo> columns_;
  int64_t bufferedRows_{0};
  // The arena backing the batch currently being accumulated.  Held as the
  // "builder" reference during fill; dropped in emitBatch() so the emitted
  // tensors' storage deleters become the arena's sole owners.
  std::shared_ptr<BufferArena> currentArena_;
  std::deque<EncodedBatch> batchesReady_;
};

struct TensorEncoderOptions {
  /// Rows per emitted batch, which selects streaming mode. Unset selects batch
  /// mode: each add() emits one batch holding exactly the rows added, encoded
  /// as encode() encodes them.
  std::optional<int64_t> batchSize;
  /// Storage for emitted tensors; see RebatchEncoder. Each batch takes one
  /// arena from it. In batch mode, only the columns encoded through a column
  /// encoder (plain dense ones) allocate from it.
  ArenaPool* arenaPool{nullptr};
};

/// Encodes a stream of RowVectors into EncodedBatches holding one tensor per
/// column in the metadata, in input schema order. In streaming mode (with a
/// batch size), every batch holds exactly that many rows except the one flush()
/// returns. In batch mode (without one), each add() produces one batch of
/// exactly its input's rows, including an empty batch for an empty input.
class TensorEncoder {
 public:
  /// Shares `metadata` rather than copying it, so building an encoder per
  /// input costs no metadata copy.
  TensorEncoder(
      std::shared_ptr<const encoder::TensorEncodingMetadata> metadata,
      const velox::RowTypePtr& inputType,
      TensorEncoderOptions options = {});

  // Copying would duplicate buffered rows, and RebatchEncoder is not movable.
  TensorEncoder(const TensorEncoder&) = delete;
  TensorEncoder& operator=(const TensorEncoder&) = delete;
  TensorEncoder(TensorEncoder&&) = delete;
  TensorEncoder& operator=(TensorEncoder&&) = delete;

  ~TensorEncoder();

  /// Encodes `input` and returns the number of batches ready to take, including
  /// ones from earlier calls not taken yet.
  int64_t add(const velox::RowVectorPtr& input);

  /// Returns the next ready batch, or nullopt if none is ready.
  std::optional<EncodedBatch> next();

  /// Emits the buffered rows as a partial batch, or nullopt if none are
  /// buffered. Batch mode never buffers.
  std::optional<EncodedBatch> flush();

  /// Rows added but not yet in a ready batch.
  int64_t bufferedRows() const;

  /// Batches ready to take with next().
  int64_t batchesReady() const;

 private:
  struct Column {
    uint32_t childIndex;
    const encoder::ColumnMetadata* metadata;
    // Encodes the column when set; otherwise detail::encodeColumn() does.
    std::unique_ptr<ColumnEncoder> encoder;
  };

  std::shared_ptr<const encoder::TensorEncodingMetadata> metadata_;

  // Streaming mode.
  std::optional<RebatchEncoder> rebatch_;

  // Batch mode. `columns_` points into `metadata_`.
  ArenaPool* arenaPool_;
  std::vector<Column> columns_;
  std::deque<EncodedBatch> ready_;
};

/// Debug instrumentation for the streaming jagged GrowableBuffer (size /
/// realloc / emit stats).  No-op unless enabled.  Used by benchmarks to profile
/// the buffer reserve + doubling growth policy.  Stats are global (not
/// thread-partitioned), so enable only in single-encoder (benchmark) contexts.
void setRebatchBufferStatsEnabled(bool enabled);

/// Logs the aggregated GrowableBuffer stats, and the jagged column slices
/// encoded as fragments, to stderr and resets the counters, so successive
/// calls report per-interval stats.
void logRebatchBufferStats();

/// Returns the number of GrowableBuffer emits recorded since the last reset
/// (each streamed jagged buffer bumps this on emit).  Non-resetting; requires
/// setRebatchBufferStatsEnabled(true).  Tests use it to confirm a column took
/// the streaming path rather than the fragment-cat fallback (which allocates no
/// GrowableBuffer).
int64_t rebatchBufferEmitCount();

/// Returns the number of GrowableBuffer allocations avoided by refilling an
/// existing buffer in place, since the last reset.  Non-resetting; requires
/// setRebatchBufferStatsEnabled(true).  Only the arena-off path reuses, so this
/// stays 0 when an arena pool is installed.
int64_t rebatchBufferReuseCount();

/// Returns the number of times a GrowableBuffer grew past its reservation since
/// the last reset.  Non-resetting; requires setRebatchBufferStatsEnabled(true).
int64_t rebatchBufferGrowCount();

/// Returns the number of jagged column slices encoded as one-shot fragments
/// since the last reset: a column's first slice, which classifies its shape,
/// and every slice of a shape that does not stream.
/// Non-resetting; requires setRebatchBufferStatsEnabled(true).
int64_t rebatchFragmentCount();

} // namespace facebook::a11
