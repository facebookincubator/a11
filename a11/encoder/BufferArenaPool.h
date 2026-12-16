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

namespace facebook::a11 {

// All arena sub-region offsets are aligned to this (matching the CPU
// allocator's alignment) so every carved tensor is suitably aligned for its
// dtype / SIMD.  The encoder sizes each buffer's reservation aligned to this so
// Sum(reservations) matches the arena's bump layout exactly.
constexpr int64_t kArenaAlignment = 64;

// Cumulative pool counters (a non-destructive snapshot).  A high reuse ratio
// (reuses / acquires) means arena rotation is working.
//
// `spills` / `bytesSpilled` count STANDALONE (non-arena) allocations, from
// either route the encoder can take one: the arena could not serve the region
// (allocate() returned nullptr), or a buffer outgrew its region and had to
// realloc off-arena (recordSpill()).  A buffer that spills and then grows
// counts each standalone allocation once, and its bytes are delta-booked so
// growing does not re-count what the first fallback already booked.
struct ArenaPoolStats {
  int64_t acquires{0}; // total acquire() calls (one per output batch)
  int64_t reuses{0}; // acquire() reused a pooled arena
  int64_t freshAllocs{0}; // acquire() created a new arena (pool was empty)
  int64_t grows{0}; // acquire() reused an arena but grew its backing
  int64_t spills{0}; // standalone (non-arena) allocations
  int64_t sumRequestedBytes{0}; // Sum of requiredBytes over all acquire() calls
  int64_t maxRequestedBytes{0}; // Largest single-batch requiredBytes seen
  int64_t bytesServed{
      0}; // Bytes of buffers that fit the arena (bump-allocated)
  int64_t bytesSpilled{0}; // Bytes of those standalone allocations
};

// A single contiguous byte region that many small per-column buffers
// bump-allocate sub-regions from, so all of one output batch's tensors share
// one allocation.  The encoder fills it during accumulation, emits tensors that
// view sub-regions of it, then hands the batch downstream; the arena is rotated
// back into its pool once every tensor viewing it has been released.
//
// Abstract so the backing can differ (default: CPU heap; future: a shared
// memory segment from ShmSegmentPool for direct-to-SHM encoding).
class BufferArena {
 public:
  virtual ~BufferArena() = default;

  // Prepares the arena for a new batch: ensures capacity is >= requiredBytes
  // (growing the backing if needed) and resets the bump cursor to 0.  Called by
  // the pool at acquire() time, when no views are outstanding, so growing the
  // backing cannot invalidate a live tensor.
  virtual void reset(int64_t requiredBytes) = 0;

  // Bump-allocates `bytes` aligned up to `align` and returns a writable pointer
  // into the arena, or nullptr if it would exceed capacity (the caller then
  // spills that one buffer to a standalone allocation).  If `zero`, the region
  // is zero-filled first (dense MAP columns require zeroed backing, since they
  // skip missing keys and null values; dense primitive and ROW columns and
  // jagged buffers write every position they expose and pass false).
  virtual char* allocate(int64_t bytes, int64_t align, bool zero) = 0;

  virtual int64_t capacity() const = 0;

  // Records (against this arena's pool) that a buffer overflowed its arena
  // region and spilled to a standalone (non-arena heap) allocation.
  // `spilledBytes` is the byte size of that non-arena allocation, booked into
  // bytesSpilled so the spill accounting reflects EVERY non-arena write (e.g. a
  // GrowableBuffer grow), not only the arena segment-exhaustion path.
  virtual void recordSpill(int64_t spilledBytes) = 0;
};

// Pool of reusable BufferArenas.  acquire() hands out an arena wrapped in a
// shared_ptr whose reference count *is* the arena's liveness ledger: the
// encoder holds one ref while filling ("builder ref"), each emitted tensor's
// storage deleter holds one, and when the last ref drops the shared_ptr's
// deleter returns the arena to the pool for reuse.  No manual counter and no
// generation token are needed because the encoder observes the in-process
// tensor refcount directly (unlike ShmSegmentPool, whose consumer acks release
// out-of-band over RPC and therefore needs an explicit token).
//
// Abstract so an implementation can back arenas with a ShmSegmentPool segment,
// making the encoder write batch tensors straight into shared memory.
class ArenaPool {
 public:
  virtual ~ArenaPool() = default;

  // Returns an arena with capacity >= requiredBytes, cursor reset. Thread-safe.
  virtual std::shared_ptr<BufferArena> acquire(int64_t requiredBytes) = 0;

  // Non-destructive snapshot of cumulative counters since construction.
  // Thread-safe; counters are always collected (a handful of atomic increments
  // per batch, negligible), so this is queryable at any time.
  virtual ArenaPoolStats getStats() const = 0;
};

} // namespace facebook::a11
