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

// The buffers column encoders assemble a batch in, the arena they reserve
// them from, and the stats they record.
//
// Internal to RebatchEncoder: included by RebatchEncoder.cpp and the other
// headers it includes.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ATen/ATen.h>
#include <folly/synchronization/AtomicUtil.h>

#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/TensorBase.h"
#include "a11/encoder/BufferArenaPool.h"
#include "a11/encoder/ResolveTensorSchema.h"

namespace facebook::a11::rebatch {

// ----------------------------------------------------------------------------
// GrowableBufferStats — debug instrumentation for the streaming jagged
// GrowableBuffer.  Disabled by default (one relaxed load when off, so the hot
// path pays nothing); enable via setRebatchBufferStatsEnabled to profile the
// reserve/doubling policy.  Aggregated across all GrowableBuffers (values +
// weight/mask) over the current run.
// ----------------------------------------------------------------------------
struct GrowableBufferStats {
  std::atomic<bool> enabled{false};
  // Reuse only exists on the arena-off path: with an arena every batch carves a
  // fresh region and reuse is the pool's job (arena rotation), so `reuses`
  // stays 0 there by design.
  std::atomic<int64_t> reuses{0}; // in-place reuses (use_count==1, no alloc)
  std::atomic<int64_t> reallocSize{0}; // realloc: capacity exceeded (grow)
  std::atomic<int64_t> emits{0}; // buffers emitted (end of batch)
  std::atomic<int64_t> fragments{0}; // slices encoded as one-shot fragments
  std::atomic<int64_t> sumUsed{0}; // sum of used_ at emit
  std::atomic<int64_t> maxUsed{0}; // max used_ at emit
  std::atomic<int64_t> sumCap{0}; // sum of cap_ at emit (reserved)
  std::atomic<int64_t> maxCap{0}; // max cap_ at emit

  static void bumpMax(std::atomic<int64_t>& m, int64_t v) {
    folly::atomic_fetch_max_cond(m, v, std::memory_order_relaxed);
  }
  void bump(std::atomic<int64_t>& counter) {
    if (enabled.load(std::memory_order_relaxed)) {
      counter.fetch_add(1, std::memory_order_relaxed);
    }
  }
  void onReuse() {
    bump(reuses);
  }
  void onReallocSize() {
    bump(reallocSize);
  }
  void onFragment() {
    bump(fragments);
  }
  void onEmit(int64_t used, int64_t cap) {
    if (!enabled.load(std::memory_order_relaxed) || cap == 0) {
      return;
    }
    emits.fetch_add(1, std::memory_order_relaxed);
    sumUsed.fetch_add(used, std::memory_order_relaxed);
    sumCap.fetch_add(cap, std::memory_order_relaxed);
    bumpMax(maxUsed, used);
    bumpMax(maxCap, cap);
  }
};

inline GrowableBufferStats& gBufferStats() {
  static GrowableBufferStats stats;
  return stats;
}

// Aligns `value` up to a multiple of `align` (a power of two).
inline int64_t arenaAlignUp(int64_t value, int64_t align) {
  return (value + align - 1) & ~(align - 1);
}

// Bytes an arena region of `sizes`/`dtype` consumes -- matches allocate()'s
// aligned advance, so the same formula both sizes the arena (reservedBytes) and
// requests the region.
inline int64_t arenaRegionBytes(c10::IntArrayRef sizes, at::ScalarType dtype) {
  int64_t numel = 1;
  for (auto s : sizes) {
    numel *= s;
  }
  return arenaAlignUp(
      numel * static_cast<int64_t>(c10::elementSize(dtype)), kArenaAlignment);
}

// Allocates `sizes`/`dtype` from `arena` as a from_blob view into a bump-
// allocated sub-region whose storage deleter holds the arena alive; or, if the
// arena is null or its remaining capacity is too small, a standalone tensor.
// `zero` zero-fills (dense MAP columns require zeroed backing, since they skip
// missing keys and null values; dense primitive and ROW columns and jagged
// buffers write every position they expose and pass false).  Sets `fromArena`
// so the caller can tell whether a later grow must spill.
inline at::Tensor allocateFromArena(
    c10::IntArrayRef sizes,
    at::ScalarType dtype,
    const std::shared_ptr<BufferArena>& arena,
    bool zero,
    bool& fromArena) {
  const auto options = at::TensorOptions().dtype(dtype);
  if (arena) {
    int64_t numel = 1;
    for (auto s : sizes) {
      numel *= s;
    }
    const int64_t bytes = numel * static_cast<int64_t>(c10::elementSize(dtype));
    char* ptr = arena->allocate(bytes, kArenaAlignment, zero);
    if (ptr != nullptr) {
      fromArena = true;
      auto holder = arena;
      return at::from_blob(
          ptr, sizes, [holder = std::move(holder)](void*) {}, options);
    }
  }
  fromArena = false;
  return zero ? at::zeros(sizes, options) : at::empty(sizes, options);
}

// ----------------------------------------------------------------------------
// DenseBuffers — a dense tensor's buffers, laid out as its schema declares
// ----------------------------------------------------------------------------

/// A batch's buffers for a dense tensor of `schema`: its values, and its mask
/// when the schema carries one, each with the schema's fixed sizes and the
/// batch dimension sized when allocated. finish() hands them to the tensor the
/// schema declares.
class DenseBuffers {
 public:
  explicit DenseBuffers(std::shared_ptr<const detail::DenseSchema> schema)
      : schema_{std::move(schema)} {
    // Values with no weights, every size but the batch's fixed.
    A11_CHECK(
        schema_->companion() != detail::DenseSchema::Companion::kWeights,
        "dense buffers carry no weights: {}",
        schema_->toString());
    for (size_t d = 0; d < schema_->sizes().size(); ++d) {
      A11_CHECK(
          d == schema_->batchDimension() || schema_->sizes()[d].has_value(),
          "dense buffers need every size but the batch's fixed: {}",
          schema_->toString());
    }
  }

  uint32_t batchDimension() const {
    return schema_->batchDimension();
  }

  bool allocated() const {
    return data_.defined();
  }

  // Bytes allocate() takes from an arena for `numRows` rows.
  int64_t reservedBytes(int64_t numRows) const {
    const auto dims = sizes(numRows);
    int64_t bytes = arenaRegionBytes(dims, schema_->valueType());
    if (masked()) {
      bytes += arenaRegionBytes(dims, at::kBool);
    }
    return bytes;
  }

  // Allocates the buffers for `numRows` rows from `arena`, or standalone when
  // it is null or too small, zero-filled when `zero`.
  void allocate(
      int64_t numRows,
      const std::shared_ptr<BufferArena>& arena,
      bool zero) {
    const auto dims = sizes(numRows);
    bool fromArena = false;
    data_ =
        allocateFromArena(dims, schema_->valueType(), arena, zero, fromArena);
    if (masked()) {
      mask_ = allocateFromArena(dims, at::kBool, arena, zero, fromArena);
    }
  }

  at::Tensor& data() {
    return data_;
  }

  // The mask, or nullptr when the schema carries none.
  at::Tensor* mask() {
    return masked() ? &mask_ : nullptr;
  }

  // The tensor of the first `numRows` rows, which takes the buffers: the next
  // batch allocates again.
  TensorPtr finish(int64_t numRows) {
    auto data = narrow(std::move(data_), numRows);
    if (masked()) {
      return std::make_shared<DenseMaskedTensor>(
          std::move(data),
          narrow(std::move(mask_), numRows),
          schema_->batchDimension());
    }
    return std::make_shared<DenseTensor>(
        std::move(data), schema_->batchDimension());
  }

 private:
  bool masked() const {
    return schema_->companion() == detail::DenseSchema::Companion::kMask;
  }

  // The schema's sizes, the batch dimension's `numRows`.
  c10::SmallVector<int64_t, 2> sizes(int64_t numRows) const {
    c10::SmallVector<int64_t, 2> dims;
    for (const auto& size : schema_->sizes()) {
      dims.push_back(size.value_or(numRows));
    }
    return dims;
  }

  // `tensor`'s first `numRows` rows along the batch dimension.
  at::Tensor narrow(at::Tensor tensor, int64_t numRows) const {
    const auto batchDimension = schema_->batchDimension();
    if (numRows == tensor.size(batchDimension)) {
      return tensor;
    }
    return tensor.narrow(batchDimension, 0, numRows);
  }

  std::shared_ptr<const detail::DenseSchema> schema_;
  at::Tensor data_;
  at::Tensor mask_;
};

// ----------------------------------------------------------------------------
// JaggedColumnEncoder — stream values into growable buffers
// ----------------------------------------------------------------------------

// Batch buffer of `sizes` (batch dim overridden to `batchLen`) sub-allocated
// from `arena` (a from_blob view into a bump region whose storage deleter holds
// the arena alive), or standalone if the arena is null/exhausted.  `fromArena`
// reports which, so a later grow knows whether it is spilling.
struct BatchBufferAlloc {
  at::Tensor tensor;
  bool fromArena;
};
inline BatchBufferAlloc allocateBatchBuffer(
    std::vector<int64_t> sizes,
    uint32_t batchDim,
    int64_t batchLen,
    at::ScalarType dtype,
    const std::shared_ptr<BufferArena>& arena) {
  A11_CHECK_LT(batchDim, sizes.size(), "batchDim out of range for sizes");
  sizes[batchDim] = batchLen;
  bool fromArena = false;
  auto tensor =
      allocateFromArena(sizes, dtype, arena, /*zero=*/false, fromArena);
  return {std::move(tensor), fromArena};
}

// What a batch's buffers are reserved from: the arena the batch allocates
// from, and, for a buffer whose first write sizes it, the batch's reserved rows
// and its rows so far, through the slice being written, to scale that write to
// the batch (+10% headroom). The earlier rows count too: a buffer's first write
// can follow rows that wrote nothing to it.
struct SliceSizing {
  // The rows the batch reserves.
  int64_t reservedRows{0};
  // The batch's rows so far, through the slice being written.
  int64_t batchRows{0};
  // The arena the batch allocates from; null without one.
  std::shared_ptr<BufferArena> arena;

  // The elements to reserve for the batch when the slice writes `count`.
  int64_t reservation(int64_t count) const {
    const int64_t rows = std::max<int64_t>(batchRows, 1);
    return std::max<int64_t>(1, count * reservedRows * 11 / (rows * 10));
  }
};

// A single buffer that a batch's values are streamed into along `batchDim`, of
// a fixed capacity. A batch is prepare()d without allocating: the first write
// allocates the batch's capacity, from the batch's arena when it has one. With
// an arena the region is sub-allocated from it and reuse is handled by arena
// rotation, not per-buffer. Without one the buffer owns its heap allocation,
// so a compatible, uniquely-owned, large-enough buffer is refilled in place
// rather than reallocated -- the arena-off path must stay
// allocation-for-allocation what it was before arenas existed. A batch cannot
// exceed the capacity.
class BatchBuffer {
 public:
  BatchBuffer() = default;
  BatchBuffer(const BatchBuffer&) = default;
  BatchBuffer& operator=(const BatchBuffer&) = default;
  [[maybe_unused]] BatchBuffer(BatchBuffer&&) = default;
  [[maybe_unused]] BatchBuffer& operator=(BatchBuffer&&) = default;
  virtual ~BatchBuffer() = default;

  // Sets what the buffer holds: `capacity` elements per batch, of
  // `exampleSizes` but along `batchDim`, of `dtype`. An allocation of the same
  // elements is kept, to refill in place.
  void init(
      at::IntArrayRef exampleSizes,
      at::ScalarType dtype,
      uint32_t batchDim,
      int64_t capacity) {
    capacity_ = capacity;
    if (dtype_ == dtype && batchDim_ == batchDim && sizesMatch(exampleSizes)) {
      return;
    }
    sizes_.assign(exampleSizes.begin(), exampleSizes.end());
    dtype_ = dtype;
    batchDim_ = batchDim;
    buf_ = at::Tensor();
    used_ = 0;
    cap_ = 0;
  }

  // Prepares the buffer for a batch without allocating it: its first reserve()
  // or append() allocates, from `sizing`'s arena. `sizing` is read then, not
  // now, and must outlive the batch.
  void prepare(const SliceSizing& sizing) {
    A11_CHECK(!sizes_.empty(), "prepare requires a prior init()");
    sizing_ = &sizing;
    used_ = 0;
  }

  // Bytes the buffer reserves from the arena for its next batch.
  int64_t nextReservedBytes() const {
    return reservedBytesFor(nextCapacity());
  }

  // Bytes this buffer reserves from the arena for `batchLen` elements --
  // matches the arena's aligned advance so Sum() over a batch's buffers sizes
  // it exactly.
  int64_t reservedBytesFor(int64_t batchLen) const {
    A11_CHECK_LT(
        batchDim_, sizes_.size(), "reservedBytesFor before a prior init()");
    std::vector<int64_t> sizes = sizes_;
    sizes[batchDim_] = batchLen;
    return arenaRegionBytes(sizes, dtype_);
  }

  void append(const at::Tensor& src) {
    const int64_t s = src.size(batchDim_);
    if (s == 0) {
      return;
    }
    A11_CHECK(
        sizesMatch(src.sizes()),
        "append: src non-batch dims must match the buffer");
    if (sizing_ != nullptr) {
      allocate(s);
    }
    if (used_ + s > cap_) {
      overflow(used_ + s);
    }
    buf_.narrow(batchDim_, used_, s).copy_(src);
    used_ += s;
  }

  // Reserves room for `count` more elements along batchDim_ and returns a
  // writable pointer to the start of the uncommitted region.  Callers write
  // exactly `count` elements then call commit(count).  Used by the streaming
  // JaggedFeatureSink path to flatten values directly into the buffer.
  char* reserve(int64_t count) {
    if (sizing_ != nullptr) {
      // A write of nothing cannot size the batch: the first that writes
      // something does.
      if (count == 0) {
        alignas(std::max_align_t) static char noElements[1];
        return noElements;
      }
      allocate(count);
    }
    if (used_ + count > cap_) {
      overflow(used_ + count);
    }
    return static_cast<char*>(buf_.data_ptr()) +
        used_ * buf_.stride(batchDim_) * buf_.element_size();
  }

  void commit(int64_t count) {
    A11_CHECK_LE(used_ + count, cap_, "commit exceeds reserved capacity");
    used_ += count;
  }

  // Ensures capacity for `count` more elements and returns a writable tensor
  // view of the uncommitted region [used_, used_ + count) along batchDim_.
  // Callers fill the view (e.g. copy_/add_ for rebased offsets) then commit().
  at::Tensor reserveView(int64_t count) {
    reserve(count);
    // Nothing written yet, nor now: an empty view.
    if (sizing_ != nullptr) {
      return view();
    }
    return buf_.narrow(batchDim_, used_, count);
  }

  at::ScalarType dtype() const {
    return dtype_;
  }

  // The filled region's first byte, for readers that need no tensor view.
  const char* data() const {
    return static_cast<const char*>(buf_.const_data_ptr());
  }

  // Zero-copy view of the filled region.  The returned tensor shares (and keeps
  // alive) the storage -- and, if arena-backed, the arena -- so releasing the
  // buffer afterwards is safe.  detach() severs the autograd view link: a plain
  // narrow() is tracked as a differentiable view whose retained base tensor is
  // a second TensorImpl over the same storage, leaving storage use_count == 2
  // and defeating the in-place offsets->lengths reuse in the terminal legacy
  // unwrap (JaggedTensor::offsets_to_lengths gates on use_count == 1). detach()
  // still shares the storage (zero-copy, keeps the arena alive via the DataPtr)
  // but retains no base, so use_count == 1 and the in-place path fires.
  at::Tensor view() const {
    // A batch nothing was written to: empty.
    if (sizing_ != nullptr) {
      auto sizes = sizes_;
      sizes.at(batchDim_) = 0;
      return at::empty(sizes, dtype_);
    }
    return buf_.narrow(batchDim_, 0, used_).detach();
  }

  // End of batch.  Arena-backed: drop this buffer's handle (the emitted view
  // keeps the storage, and the arena, alive) so the arena can rotate back to
  // its pool; the next reinit() sub-allocates from the next arena.  Arena-off:
  // KEEP the allocation so the next init/reinit can refill it in place once the
  // emitted view is gone -- dropping it here would force a fresh malloc per
  // batch, which is what this path did before arenas existed.
  void release() {
    largestBatch_ = std::max(largestBatch_.value_or(0), used_);
    // A batch nothing was written to allocated nothing.
    gBufferStats().onEmit(used_, sizing_ != nullptr ? 0 : cap_);
    sizing_ = nullptr;
    if (spillSink_ != nullptr) {
      buf_ = at::Tensor();
    }
    used_ = 0;
  }

 protected:
  // The capacity to allocate for a batch whose first write is `firstWrite`
  // elements, under `sizing`.
  virtual int64_t capacityFor(
      const SliceSizing& /*sizing*/,
      int64_t /*firstWrite*/) const {
    return capacity_;
  }

  // Makes room for `needed` elements, more than the capacity.
  virtual void overflow(int64_t needed) {
    A11_FAIL(
        "a batch buffer holds at most {} elements, but a batch needs {}",
        cap_,
        needed);
  }

  // The capacity the next batch allocates, for sizing the arena.
  virtual int64_t nextCapacity() const {
    return capacity_;
  }

  bool sizesMatch(at::IntArrayRef s) const {
    if (sizes_.size() != s.size()) {
      return false;
    }
    for (size_t i = 0; i < s.size(); ++i) {
      // allocateBatchBuffer overwrites the batch dim with cap_, so only the
      // per-element (trailing) dims must match for the buffer to be reusable;
      // the batch-dim entry varies per fragment and is irrelevant.
      if (i != batchDim_ && sizes_[i] != s[i]) {
        return false;
      }
    }
    return true;
  }

  // Allocates the batch's capacity, the first write being `count` elements:
  // refilling the allocation in place where it can.
  void allocate(int64_t count) {
    const auto& sizing = *std::exchange(sizing_, nullptr);
    const auto capacity = std::max<int64_t>(capacityFor(sizing, count), 1);
    if (tryReuseInPlace(sizing.arena, capacity)) {
      return;
    }
    cap_ = capacity;
    reallocateFrom(sizing.arena);
  }

  // Arena-off fast path: refill the existing allocation instead of making a new
  // one.  Only legal when nothing else can still see the buffer -- the previous
  // batch's emitted view shares this storage, so use_count > 1 means the
  // consumer has not dropped it yet and overwriting would corrupt it.  Returns
  // false (caller allocates) whenever an arena is in play: an arena region
  // belongs to the batch that carved it, and reuse there is the pool rotating
  // whole arenas, not this buffer holding one region across batches.
  bool tryReuseInPlace(
      const std::shared_ptr<BufferArena>& arena,
      int64_t reservedBatch) {
    if (arena != nullptr || !buf_.defined() ||
        buf_.storage().use_count() != 1 ||
        cap_ < std::max<int64_t>(reservedBatch, 1)) {
      return false;
    }
    used_ = 0;
    gBufferStats().onReuse();
    return true;
  }

  // Points buf_ at a fresh region for cap_ elements, from `arena` when it can
  // serve one.  A region the arena could not serve is a standalone allocation,
  // i.e. a spill, and arena->allocate() has already booked it -- remember how
  // much so a later grow() books only its delta instead of double-counting.
  void reallocateFrom(const std::shared_ptr<BufferArena>& arena) {
    used_ = 0;
    spillSink_ = arena.get();
    auto alloc = allocateBatchBuffer(sizes_, batchDim_, cap_, dtype_, arena);
    buf_ = std::move(alloc.tensor);
    // Tells a later grow() whether the arena already booked this region as a
    // spill, so it deltas instead of double-counting.
    spilledBookedBytes_ = (spillSink_ != nullptr && !alloc.fromArena)
        ? reservedBytesFor(cap_)
        : 0;
  }

  std::vector<int64_t> sizes_;
  at::ScalarType dtype_{at::kFloat};
  uint32_t batchDim_{0};
  int64_t used_{0};
  int64_t cap_{0};
  // Cumulative bytes already booked as spilled for the current batch's grown
  // buffer, so repeated grows delta-book (see grow()).
  int64_t spilledBookedBytes_{0};
  // Non-owning; the arena this batch's region came from, used to attribute a
  // spill.  Valid during fill (the encoder holds the arena's builder ref).
  BufferArena* spillSink_{nullptr};
  at::Tensor buf_;
  // Set from prepare() until the batch's first write: what the batch allocates
  // from.
  const SliceSizing* sizing_{nullptr};
  int64_t capacity_{0};
  // The most elements any batch so far held.
  std::optional<int64_t> largestBatch_;
};

// A batch buffer whose capacity is an informed guess -- its largest batch so
// far plus 10%, or for its first batch the first write scaled to the batch
// (SliceSizing) -- and that grows (doubling) when a batch exceeds it, into a
// standalone allocation (a spill), since an arena region cannot grow in place.
// The 10% headroom matters: reserving the exact maximum spills on every new
// maximum, which keeps happening across thousands of buffers long after warmup.
class GrowableBuffer final : public BatchBuffer {
 public:
  // Sets what the buffer holds: elements of `exampleSizes` but along
  // `batchDim`, of `dtype`.
  void
  init(at::IntArrayRef exampleSizes, at::ScalarType dtype, uint32_t batchDim) {
    BatchBuffer::init(exampleSizes, dtype, batchDim, /*capacity=*/0);
  }

  // Prepares the buffer for a batch of at least `atLeast` elements, as
  // BatchBuffer::prepare().
  void prepare(const SliceSizing& sizing, int64_t atLeast = 0) {
    atLeast_ = atLeast;
    BatchBuffer::prepare(sizing);
  }

 protected:
  int64_t capacityFor(const SliceSizing& sizing, int64_t firstWrite)
      const override {
    const auto guess = largestBatch_.has_value()
        ? *largestBatch_ * 11 / 10
        : sizing.reservation(firstWrite);
    return std::max(guess, atLeast_);
  }

  void overflow(int64_t needed) override {
    grow(std::max(needed, cap_ * 2));
  }

  // Before its first batch is released, the first batch's capacity.
  int64_t nextCapacity() const override {
    return largestBatch_.has_value()
        ? std::max<int64_t>(*largestBatch_ * 11 / 10, 1)
        : capacity_;
  }

 private:
  // Grows to `newCap` by spilling to a standalone (non-arena) buffer -- an
  // arena region cannot grow in place -- copying the committed prefix over.
  void grow(int64_t newCap) {
    auto grown =
        allocateBatchBuffer(sizes_, batchDim_, newCap, dtype_, nullptr);
    if (used_ > 0) {
      grown.tensor.narrow(batchDim_, 0, used_)
          .copy_(buf_.narrow(batchDim_, 0, used_));
    }
    buf_ = std::move(grown.tensor);
    cap_ = newCap;
    // The grown buffer is a standalone (non-arena) heap allocation.  Book its
    // bytes as spilled -- delta across repeated grows of one buffer -- so
    // bytes_spilled reflects ALL non-arena writes, not only the arena
    // segment-exhaustion path (allocate() returning nullptr).
    if (spillSink_ != nullptr) {
      const int64_t grownBytes = reservedBytesFor(newCap);
      spillSink_->recordSpill(grownBytes - spilledBookedBytes_);
      spilledBookedBytes_ = grownBytes;
    }
    gBufferStats().onReallocSize();
  }

  int64_t atLeast_{0};
};

} // namespace facebook::a11::rebatch
