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

#include "a11/encoder/RebatchEncoder.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <ATen/ATen.h>
#include <ATen/core/LegacyTypeDispatch.h>

#include "a11/Exceptions.h"
#include "a11/encoder/BatchBuffer.h"
#include "a11/encoder/BufferArenaPool.h"
#include "a11/encoder/ColumnEncoder.h"
#include "a11/encoder/DenseColumnEncoder.h"
#include "a11/encoder/EmbeddingColumnEncoder.h"
#include "a11/encoder/EncodeColumn.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/FeatureGroupColumnEncoder.h"
#include "a11/encoder/JaggedColumnEncoder.h"
#include "a11/encoder/JaggedEmbeddingBuilder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/JaggedEventColumnEncoder.h"
#include "a11/encoder/JaggedFlatColumnEncoder.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11 {

using namespace rebatch;

namespace {

// SINGLE output on a ROW or MAP column unwraps its one feature, so such
// columns go to DenseFeatureViewsColumnEncoder instead.
bool canUseDenseEncoder(
    const encoder::DenseFeatureMetadata& dense,
    encoder::FeatureOutputFormat outputFormat,
    const velox::Type& columnType) {
  return (outputFormat == encoder::FeatureOutputFormat::COMBINED ||
          (outputFormat == encoder::FeatureOutputFormat::SINGLE &&
           columnType.isPrimitiveType())) &&
      *dense.featureType() == encoder::DenseFeatureType::SCALAR;
}

bool canUseDenseFeatureViewsEncoder(
    const encoder::DenseFeatureMetadata& dense,
    encoder::FeatureOutputFormat outputFormat,
    const velox::Type& columnType) {
  return (outputFormat == encoder::FeatureOutputFormat::DICT ||
          (outputFormat == encoder::FeatureOutputFormat::SINGLE &&
           !columnType.isPrimitiveType())) &&
      *dense.featureType() == encoder::DenseFeatureType::SCALAR;
}

// The column encoder for a column both modes encode through input streams: a
// dense column, scalar (COMBINED, SINGLE or DICT) or EMBEDDING, or a jagged
// column with an EMBEDDING leaf. nullptr for any other column. `metadata` must
// outlive it.
std::unique_ptr<ColumnEncoder> makeStreamingColumnEncoder(
    const encoder::ColumnMetadata& metadata,
    const velox::TypePtr& columnType,
    std::optional<int64_t> batchSize) {
  if (detail::JaggedEmbeddingBuilder::handles(
          *metadata.encoding(), *metadata.outputFormat(), *columnType)) {
    // A bare ARRAY's one feature, of id 0.
    if (columnType->kind() == velox::TypeKind::ARRAY) {
      ArrayEmbeddingBinding binding{
          *columnType, detail::ArrayElements::kArrays};
      const auto valueType =
          detail::JaggedEmbeddingBuilder::valueType(*metadata.encoding());
      std::vector<detail::JaggedEmbeddingBuilder::Feature> features{
          {.id = 0,
           .scalarType = binding.scalarType(0),
           .outputScalarType =
               detail::leafValueType(valueType, binding.scalarType(0))}};
      return std::make_unique<JaggedEmbeddingArrayColumnEncoder>(
          std::move(binding), std::move(features), batchSize, metadata);
    }

    // A ROW's features.
    const auto rowType = velox::asRowType(columnType);
    const auto selection = FeatureSelection::fromColumn(metadata);
    auto binding = detail::bindEventEmbeddingFeatures(rowType, selection);
    auto features = detail::JaggedEmbeddingBuilder::rowFeatures(
        *rowType,
        selection,
        binding,
        detail::JaggedEmbeddingBuilder::valueType(*metadata.encoding()));
    return std::make_unique<JaggedEmbeddingRowColumnEncoder>(
        std::move(binding), std::move(features), batchSize, metadata);
  }
  const encoder::MetadataView view{metadata};
  if (!view.isDense()) {
    return nullptr;
  }
  const auto& dense = view.asDense();
  // EMBEDDING: a ROW of ARRAY features, a MAP<int, ARRAY<T>>, or an ARRAY<T>.
  if (view.isEmbedding()) {
    if (columnType->kind() == velox::TypeKind::ARRAY) {
      A11_CHECK(
          *metadata.outputFormat() == encoder::FeatureOutputFormat::SINGLE,
          "EMBEDDING encoding of an ARRAY column supports only SINGLE "
          "outputFormat, got {}",
          static_cast<int>(*metadata.outputFormat()));
      return std::make_unique<DenseEmbeddingArrayColumnEncoder>(
          ArrayEmbeddingBinding{*columnType}, batchSize, metadata);
    }
    const auto selection = FeatureSelection::fromColumn(metadata);
    if (columnType->kind() == velox::TypeKind::MAP) {
      return std::make_unique<DenseEmbeddingMapColumnEncoder>(
          detail::bindEmbeddingFeatures(columnType->asMap(), selection),
          batchSize,
          metadata);
    }
    A11_CHECK(
        columnType->kind() == velox::TypeKind::ROW,
        "EMBEDDING encoding requires ROW<ARRAY<T>...>, MAP<int, ARRAY<T>> or "
        "ARRAY<T> input, got: {}",
        columnType->toString());
    return std::make_unique<DenseEmbeddingRowColumnEncoder>(
        detail::bindEmbeddingFeatures(velox::asRowType(columnType), selection),
        batchSize,
        metadata);
  }
  const auto outputFormat = *metadata.outputFormat();
  if (canUseDenseEncoder(dense, outputFormat, *columnType)) {
    return makeDenseColumnEncoder(
        columnType,
        batchSize,
        metadata,
        dense,
        denseOutputSchema(metadata, columnType));
  }
  if (canUseDenseFeatureViewsEncoder(dense, outputFormat, *columnType)) {
    return std::make_unique<DenseFeatureViewsColumnEncoder>(
        batchSize,
        metadata,
        columnType,
        FeatureSelection::fromColumn(metadata).resolveFeatureIds(*columnType));
  }
  return nullptr;
}

// The column encoder for a jagged or feature group column: a subclass for each
// shape a streaming path reads, picked the way encodeJaggedInto() picks one per
// slice, and the fragment-only base for the rest. `metadata` must outlive it.
std::unique_ptr<JaggedColumnEncoder> makeJaggedColumnEncoder(
    const encoder::ColumnMetadata& metadata,
    const velox::TypePtr& columnType,
    int64_t targetBatchSize) {
  const encoder::MetadataView view{metadata};
  const auto values = view.jaggedValues();
  const auto kind = columnType->kind();

  // A feature group over a ROW reads through its own row encoder.
  if (view.isGroup() && kind == velox::TypeKind::ROW) {
    return std::make_unique<FeatureGroupRowColumnEncoder>(
        metadata, columnType, targetBatchSize);
  }

  // Only a jagged column that streams per feature has a streaming path.
  const auto fragments = [&]() -> std::unique_ptr<JaggedColumnEncoder> {
    return std::make_unique<JaggedColumnEncoder>(
        metadata, columnType, targetBatchSize);
  };

  // A bitmask column's groups as a KeyedJaggedTensor: its kernel streams each
  // group's bitmasks.
  const auto schema = detail::resolveTensorSchema(metadata, columnType);
  if (dynamic_cast<const detail::KeyedJaggedSchema*>(schema.get()) != nullptr &&
      values.isBitmask()) {
    return std::make_unique<JaggedBitmaskColumnEncoder>(
        metadata, columnType, targetBatchSize);
  }

  // A ROW's features as a KeyedJaggedTensor (COMBINED), unweighted or
  // weighted: its kernel streams each feature through the binding, as a FLAT
  // column's.
  if (kind == velox::TypeKind::ROW &&
      dynamic_cast<const detail::KeyedJaggedSchema*>(schema.get()) != nullptr &&
      values.isDense()) {
    const auto rowType = velox::asRowType(columnType);
    const auto selection = FeatureSelection::fromColumn(metadata);
    return std::make_unique<JaggedFlatRowColumnEncoder>(
        values.isWeighted()
            ? detail::bindKeyedJaggedWeightedFeatures(rowType, selection)
            : detail::bindJaggedFeatures(rowType, selection),
        metadata,
        columnType,
        targetBatchSize);
  }

  // A ROW's EVENT features as a KeyedJaggedTensor of candidate slots (EVENT
  // COMBINED), of unweighted items: its kernel streams each feature's events
  // into their slots.
  if (kind == velox::TypeKind::ROW) {
    if (const auto* events =
            dynamic_cast<const detail::JaggedSchema*>(schema.get())) {
      if (const auto* keyed = dynamic_cast<const detail::KeyedJaggedSchema*>(
              events->values().get())) {
        const auto* denseSchema =
            dynamic_cast<const detail::DenseSchema*>(keyed->values().get());
        if (denseSchema != nullptr &&
            denseSchema->companion() == detail::DenseSchema::Companion::kNone) {
          return std::make_unique<JaggedEventCombinedColumnEncoder>(
              metadata, columnType, targetBatchSize);
        }
      }
    }
  }

  if (!view.isJagged() ||
      !detail::streamsPerFeature(view.asJagged(), *metadata.outputFormat())) {
    return fragments();
  }

  // Nested: an OPAQUE payload, or an ARRAY<ARRAY<T>>.
  if (values.isJagged()) {
    switch (kind) {
      case velox::TypeKind::OPAQUE:
        return std::make_unique<JaggedOpaqueColumnEncoder>(
            metadata, columnType, targetBatchSize);
      case velox::TypeKind::ARRAY:
        return std::make_unique<JaggedEventArrayColumnEncoder>(
            metadata, columnType, targetBatchSize);
      default:
        return fragments();
    }
  }
  if (!values.isDense()) {
    return fragments();
  }

  // Flat: one encoder per input type. FLAT_WEIGHTED defines only SKIP null
  // handling: any other has no streaming path, and encode() reports it.
  const bool weighted = values.isWeighted();
  if (weighted && !values.skipsNulls()) {
    return fragments();
  }
  switch (kind) {
    case velox::TypeKind::ARRAY:
      if (!values.isScalar()) {
        return fragments();
      }
      return std::make_unique<JaggedArrayColumnEncoder>(
          metadata, columnType, targetBatchSize);
    case velox::TypeKind::ROW: {
      const auto rowType = velox::asRowType(columnType);
      const auto selection = FeatureSelection::fromColumn(metadata);
      return std::make_unique<JaggedFlatRowColumnEncoder>(
          weighted ? detail::bindJaggedWeightedFeatures(rowType, selection)
                   : detail::bindJaggedFeatures(rowType, selection),
          metadata,
          columnType,
          targetBatchSize);
    }
    case velox::TypeKind::MAP: {
      // A weighted SINGLE MAP<K, V> is one feature's keys and weights itself:
      // arrays with weights, as a bare column reads them.
      const auto& mapType = columnType->asMap();
      if (weighted && mapType.valueType()->kind() != velox::TypeKind::MAP &&
          *metadata.outputFormat() == encoder::FeatureOutputFormat::SINGLE) {
        return std::make_unique<JaggedArrayColumnEncoder>(
            metadata, columnType, targetBatchSize);
      }
      const auto selection = FeatureSelection::fromColumn(metadata);
      return std::make_unique<JaggedFlatMapColumnEncoder>(
          weighted ? detail::bindJaggedWeightedFeatures(mapType, selection)
                   : detail::bindJaggedFeatures(mapType, selection),
          metadata,
          columnType,
          targetBatchSize);
    }
    case velox::TypeKind::OPAQUE:
      return std::make_unique<JaggedOpaqueColumnEncoder>(
          metadata, columnType, targetBatchSize);
    default:
      return fragments();
  }
}

std::unique_ptr<ColumnEncoder> makeColumnEncoder(
    const encoder::ColumnMetadata& metadata,
    const velox::TypePtr& columnType,
    int64_t targetBatchSize) {
  // A feature group over a ROW of elements it builds one by one.
  if (const encoder::MetadataView view{metadata}; view.isGroup() &&
      columnType->kind() == velox::TypeKind::ROW &&
      FeatureGroupColumnEncoder::handles(view.asGroup(), columnType->asRow())) {
    return std::make_unique<FeatureGroupColumnEncoder>(
        metadata, columnType, targetBatchSize);
  }
  if (auto encoder =
          makeStreamingColumnEncoder(metadata, columnType, targetBatchSize)) {
    return encoder;
  }
  // A JaggedColumnEncoder handles all remaining formats: jagged and feature
  // group.  It streams the common Jagged / Dict / List shapes
  // (including nested EVENT / jagged-inner feature group Jagged-of-Jagged) and
  // falls back to buffer-then-cat for the rest (KeyedJaggedTensor from COMBINED
  // event, dedup, string-keyed / 2D-offset jagged, and the jagged columns with
  // an EMBEDDING leaf that JaggedEmbeddingColumnEncoder does not take, which
  // produce variable-width [N, D] tensors needing padding across fragments).
  return makeJaggedColumnEncoder(metadata, columnType, targetBatchSize);
}

// Calls `fn(childIndex, name, column)` for each child of `inputType` that has
// metadata, in input schema order, so emitted batches align positionally with
// the input schema rather than the metadata map's alphabetical order. Every
// metadata column must exist in `inputType`.
template <typename Fn>
void forEachEncodedColumn(
    const encoder::TensorEncodingMetadata& metadata,
    const velox::RowType& inputType,
    Fn&& fn) {
  const auto& columns = *metadata.columns();
  size_t found = 0;
  for (uint32_t childIndex = 0; childIndex < inputType.size(); ++childIndex) {
    const auto& name = inputType.nameOf(childIndex);
    auto it = columns.find(name);
    if (it == columns.end()) {
      continue;
    }
    fn(childIndex, name, it->second);
    ++found;
  }
  A11_CHECK_EQ(
      found,
      columns.size(),
      "Encoding metadata has columns absent from the input schema");
}

} // namespace

// ----------------------------------------------------------------------------
// RebatchEncoder
// ----------------------------------------------------------------------------

RebatchEncoder::RebatchEncoder(
    int64_t targetBatchSize,
    encoder::TensorEncodingMetadata metadata,
    const velox::RowTypePtr& inputType,
    ArenaPool* arenaPool)
    : RebatchEncoder(
          targetBatchSize,
          std::make_shared<const encoder::TensorEncodingMetadata>(
              std::move(metadata)),
          inputType,
          arenaPool) {}

RebatchEncoder::RebatchEncoder(
    int64_t targetBatchSize,
    std::shared_ptr<const encoder::TensorEncodingMetadata> metadata,
    const velox::RowTypePtr& inputType,
    ArenaPool* arenaPool)
    : targetBatchSize_{targetBatchSize},
      metadata_{std::move(metadata)},
      arenaPool_{arenaPool} {
  A11_CHECK_GT(targetBatchSize_, 0, "Target batch size must be positive");
  A11_CHECK(metadata_ != nullptr, "RebatchEncoder: metadata must be set");

  columns_.reserve(metadata_->columns()->size());
  forEachEncodedColumn(
      *metadata_,
      *inputType,
      [&](uint32_t childIndex,
          const std::string& name,
          const encoder::ColumnMetadata& column) {
        columns_.push_back(
            ColumnInfo{
                name,
                childIndex,
                makeColumnEncoder(
                    column, inputType->childAt(childIndex), targetBatchSize_),
            });
      });
}

RebatchEncoder::~RebatchEncoder() = default;

int64_t RebatchEncoder::add(const velox::RowVectorPtr& input) {
  // Encoded tensors never require grad, so skip autograd's per-view
  // bookkeeping on the many small views fragment encodes and cats create.
  at::AutoDispatchBelowADInplaceOrView noAutogradViews;
  auto inputSize = static_cast<velox::vector_size_t>(input->size());
  velox::vector_size_t consumed{0};

  // Every slice below reads this one input, so anything a column encoder holds
  // borrowed from the PREVIOUS input dies here -- before the first slice, not
  // after the last, so a partially consumed input cannot leave state behind.
  for (auto& col : columns_) {
    col.encoder->beginInput(input->childAt(col.childIndex));
  }

  while (consumed < inputSize) {
    if (bufferedRows_ == 0) {
      // Start of a new batch: acquire (and hand out) the batch arena before any
      // column initializes its buffers.
      beginBatch();
    }
    auto remaining =
        static_cast<velox::vector_size_t>(targetBatchSize_ - bufferedRows_);
    auto take = std::min(
        remaining, static_cast<velox::vector_size_t>(inputSize - consumed));

    // Rows that complete the batch go straight into it.
    if (bufferedRows_ + take == targetBatchSize_) {
      batchesReady_.push_back(emitBatch(input, consumed, take));
      bufferedRows_ = 0;
      consumed += take;
      continue;
    }

    addVector(input, consumed, take);
    bufferedRows_ += take;
    consumed += take;
  }

  return static_cast<int64_t>(batchesReady_.size());
}

std::optional<EncodedBatch> RebatchEncoder::takeNext() {
  if (batchesReady_.empty()) {
    return std::nullopt;
  }
  auto batch = std::move(batchesReady_.front());
  batchesReady_.pop_front();
  return batch;
}

std::optional<EncodedBatch> RebatchEncoder::flush() {
  if (bufferedRows_ == 0) {
    return std::nullopt;
  }
  at::AutoDispatchBelowADInplaceOrView noAutogradViews; // see add()
  auto batch = emitBatch();
  bufferedRows_ = 0;
  return batch;
}

void RebatchEncoder::discardBuffered() {
  (void)flush();
}

void RebatchEncoder::addVector(
    const velox::RowVectorPtr& input,
    velox::vector_size_t offset,
    velox::vector_size_t length) {
  for (auto& col : columns_) {
    col.encoder->append(input->childAt(col.childIndex), offset, length);
  }
}

void RebatchEncoder::beginBatch() {
  int64_t total = 0;
  for (auto& col : columns_) {
    total += col.encoder->reservedBytes(targetBatchSize_);
  }
  // No pool -> no arena: currentArena_ stays null and every buffer allocates
  // standalone (the column encoders and GrowableBuffers treat a null arena as
  // "spill everything").  A pool is injected only when a backing worth pooling
  // exists (e.g. the shared-memory segment pool).
  currentArena_ = arenaPool_ != nullptr ? arenaPool_->acquire(total) : nullptr;
  for (auto& col : columns_) {
    col.encoder->beginBatch(currentArena_);
  }
}

EncodedBatch RebatchEncoder::emitBatch(
    const velox::RowVectorPtr& completing,
    velox::vector_size_t offset,
    velox::vector_size_t length) {
  // Each column's tensor, finished with the completing rows when there are
  // some.
  EncodedBatch batch;
  batch.tensors.reserve(columns_.size());
  for (auto& col : columns_) {
    batch.tensors.push_back(
        completing != nullptr
            ? col.encoder->finishBatchWith(
                  completing->childAt(col.childIndex), offset, length)
            : col.encoder->finishBatch());
  }

  // Hand the batch its arena and drop every builder reference: the
  // emitted tensors' storage deleters plus this batch-held reference now own
  // the arena, so it rotates back to its pool once the batch and its tensors
  // are gone.  Tying the arena to the batch (not a side FIFO) lets a discarded
  // batch release its backing atomically, and lets the consumer recover exactly
  // which arena (and thus SHM segment) the batch's tensors were written into.
  batch.arena = std::move(currentArena_);
  for (auto& col : columns_) {
    col.encoder->beginBatch(nullptr);
  }
  return batch;
}

// ----------------------------------------------------------------------------
// TensorEncoder
// ----------------------------------------------------------------------------

TensorEncoder::TensorEncoder(
    std::shared_ptr<const encoder::TensorEncodingMetadata> metadata,
    const velox::RowTypePtr& inputType,
    TensorEncoderOptions options)
    : metadata_{std::move(metadata)}, arenaPool_{options.arenaPool} {
  A11_CHECK(metadata_ != nullptr, "TensorEncoder: metadata must be set");
  if (options.batchSize.has_value()) {
    rebatch_.emplace(
        *options.batchSize, metadata_, inputType, options.arenaPool);
    return;
  }
  forEachEncodedColumn(
      *metadata_,
      *inputType,
      [&](uint32_t childIndex,
          const std::string& /*name*/,
          const encoder::ColumnMetadata& column) {
        columns_.push_back(
            Column{
                childIndex,
                &column,
                makeStreamingColumnEncoder(
                    column, inputType->childAt(childIndex), std::nullopt)});
      });
}

TensorEncoder::~TensorEncoder() = default;

int64_t TensorEncoder::add(const velox::RowVectorPtr& input) {
  if (rebatch_.has_value()) {
    return rebatch_->add(input);
  }
  const detail::VectorRange rows{0, input->size()};
  std::shared_ptr<BufferArena> arena;
  if (arenaPool_ != nullptr) {
    int64_t bytes = 0;
    for (const auto& column : columns_) {
      if (column.encoder != nullptr) {
        bytes += column.encoder->reservedBytes(input->size());
      }
    }
    arena = arenaPool_->acquire(bytes);
  }
  EncodedBatch batch;
  batch.tensors.reserve(columns_.size());
  for (const auto& column : columns_) {
    const auto& child = input->childAt(column.childIndex);
    if (column.encoder != nullptr) {
      column.encoder->beginBatch(arena);
      column.encoder->beginInput(child);
      column.encoder->append(child, 0, input->size());
      batch.tensors.push_back(column.encoder->finishBatch());
      // See RebatchEncoder::emitBatch().
      column.encoder->beginBatch(nullptr);
    } else {
      batch.tensors.push_back(
          detail::encodeColumn(child, column.metadata, rows));
    }
  }
  batch.arena = std::move(arena);
  ready_.push_back(std::move(batch));
  return static_cast<int64_t>(ready_.size());
}

std::optional<EncodedBatch> TensorEncoder::next() {
  if (rebatch_.has_value()) {
    return rebatch_->takeNext();
  }
  if (ready_.empty()) {
    return std::nullopt;
  }
  auto batch = std::move(ready_.front());
  ready_.pop_front();
  return batch;
}

std::optional<EncodedBatch> TensorEncoder::flush() {
  if (rebatch_.has_value()) {
    return rebatch_->flush();
  }
  return std::nullopt;
}

int64_t TensorEncoder::bufferedRows() const {
  return rebatch_.has_value() ? rebatch_->bufferedRows() : 0;
}

int64_t TensorEncoder::batchesReady() const {
  return rebatch_.has_value() ? rebatch_->batchesReady()
                              : static_cast<int64_t>(ready_.size());
}

// ----------------------------------------------------------------------------
// Debug buffer-stats API (see RebatchEncoder.h). No-op unless enabled.
// ----------------------------------------------------------------------------
void setRebatchBufferStatsEnabled(bool enabled) {
  gBufferStats().enabled.store(enabled, std::memory_order_relaxed);
}

void logRebatchBufferStats() {
  auto& s = gBufferStats();
  const int64_t emits = s.emits.load(std::memory_order_relaxed);
  const int64_t reuses = s.reuses.load(std::memory_order_relaxed);
  const int64_t reallocs = s.reallocSize.load(std::memory_order_relaxed);
  const int64_t sumUsed = s.sumUsed.load(std::memory_order_relaxed);
  const int64_t sumCap = s.sumCap.load(std::memory_order_relaxed);
  const int64_t maxUsed = s.maxUsed.load(std::memory_order_relaxed);
  const int64_t maxCap = s.maxCap.load(std::memory_order_relaxed);
  fprintf(
      stderr,
      "a11 jagged column fragments: %lld\n",
      static_cast<long long>(s.fragments.load(std::memory_order_relaxed)));
  if (emits == 0) {
    fprintf(stderr, "a11 GrowableBuffer stats: no emits recorded\n");
  } else {
    fprintf(
        stderr,
        "a11 GrowableBuffer stats: emits=%lld reuses=%lld reallocs=%lld "
        "(reallocs/emit=%.3f) | "
        "size(used) avg=%.0f max=%lld | reserved(cap) avg=%.0f max=%lld | "
        "over-alloc total=%.2fx max=%.2fx\n",
        static_cast<long long>(emits),
        static_cast<long long>(reuses),
        static_cast<long long>(reallocs),
        static_cast<double>(reallocs) / static_cast<double>(emits),
        static_cast<double>(sumUsed) / static_cast<double>(emits),
        static_cast<long long>(maxUsed),
        static_cast<double>(sumCap) / static_cast<double>(emits),
        static_cast<long long>(maxCap),
        sumUsed > 0 ? static_cast<double>(sumCap) / static_cast<double>(sumUsed)
                    : 0.0,
        maxUsed > 0 ? static_cast<double>(maxCap) / static_cast<double>(maxUsed)
                    : 0.0);
  }
  s.emits.store(0, std::memory_order_relaxed);
  s.fragments.store(0, std::memory_order_relaxed);
  s.reuses.store(0, std::memory_order_relaxed);
  s.reallocSize.store(0, std::memory_order_relaxed);
  s.sumUsed.store(0, std::memory_order_relaxed);
  s.sumCap.store(0, std::memory_order_relaxed);
  s.maxUsed.store(0, std::memory_order_relaxed);
  s.maxCap.store(0, std::memory_order_relaxed);
}

int64_t rebatchBufferEmitCount() {
  return gBufferStats().emits.load(std::memory_order_relaxed);
}

int64_t rebatchBufferReuseCount() {
  return gBufferStats().reuses.load(std::memory_order_relaxed);
}

int64_t rebatchBufferGrowCount() {
  return gBufferStats().reallocSize.load(std::memory_order_relaxed);
}

int64_t rebatchFragmentCount() {
  return gBufferStats().fragments.load(std::memory_order_relaxed);
}

} // namespace facebook::a11
