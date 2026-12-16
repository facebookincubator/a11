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

// Backing storage for input streams a producer has to build rather than
// borrow, used alongside SourceView.
//
// Velox-free for the same reason SourceView is: a producer feeding the dense
// kernels from somewhere other than Velox needs somewhere to build streams
// too. Kept out of SourceView.h because kernels consume views and never touch
// this -- only producers do, so only they should pay for the includes.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

namespace facebook::a11::detail {

/// Backing storage for the streams a producer builds rather than borrows.
/// From Velox that is a constant, which has one value and no repetition to
/// point at, and a boolean column, which is bit-packed. Building them keeps
/// both shapes out of the vocabulary, so kernels see only ordinary contiguous
/// streams -- worth the copy, since a storage layout belonging to one producer
/// has no business crossing into reusable kernels.
///
/// Untyped by design: byte slices let one instance serve every element type,
/// which is what would allow the backing to become sliced pages later without
/// reaching callers.
///
/// Buffers are reused rather than freed, and every view built from them is
/// invalidated by the next reset().
class SourceArena {
 public:
  /// Releases every slice handed out since the last reset for reuse.
  void reset() {
    used_ = 0;
  }

  /// Returns uninitialised room for `count` elements of T, valid until the
  /// next reset(). The caller is expected to write all of it.
  template <typename T>
  T* take(int32_t count) {
    // Bytes are read back as T, so this is restricted to types where the
    // caller's write is what establishes the values, at alignments operator
    // new already guarantees.
    static_assert(
        std::is_trivially_copyable_v<T>,
        "SourceArena hands out raw bytes to be written as T");
    static_assert(
        alignof(T) <= alignof(std::max_align_t),
        "SourceArena relies on the default allocator's alignment");

    if (used_ == buffers_.size()) {
      buffers_.emplace_back();
    }
    auto& buffer = buffers_[used_++];
    const auto bytes = static_cast<size_t>(count) * sizeof(T);
    if (buffer.capacity < bytes) {
      buffer.data = std::make_unique<std::byte[]>(bytes);
      buffer.capacity = bytes;
    }
    return reinterpret_cast<T*>(buffer.data.get());
  }

  /// Returns `count` copies of `value`, valid until the next reset().
  template <typename T>
  const T* expand(int32_t count, T value) {
    T* buffer = take<T>(count);
    std::fill_n(buffer, count, value);
    return buffer;
  }

  /// Returns an arena-owned copy of `count` elements read from `source`,
  /// valid until the next reset(). For a producer holding a buffer whose
  /// lifetime it does not control and cannot extend: the copy is the arena's,
  /// so a view built over it outlives whatever produced the original.
  template <typename T>
  const T* copy(const T* source, int32_t count) {
    if (count == 0) {
      // take<T>(0) allocates nothing and hands back nullptr, and memcpy is
      // undefined on a null destination even for zero bytes.
      return nullptr;
    }
    T* buffer = take<T>(count);
    std::memcpy(buffer, source, static_cast<size_t>(count) * sizeof(T));
    return buffer;
  }

 private:
  struct Buffer {
    std::unique_ptr<std::byte[]> data;
    size_t capacity{0};
  };

  /// Growing this moves the Buffers, not the blocks they own, so earlier
  /// slices stay put. Not a deque: it allocates on construction.
  std::vector<Buffer> buffers_;
  size_t used_{0};
};

/// Words of null bitmap needed to cover `positions` stream positions.
///
/// Spelled here rather than borrowed from a bit utility, for the same reason
/// SourceView.h spells its own bit masks: this header pulls in nothing.
///
/// Divide-then-adjust rather than the usual (positions + 63) / 64, which
/// overflows -- undefined, not merely wrong -- above INT32_MAX - 63. A row
/// count that large is not a shape a11 expects, but vector_size_t is int32_t,
/// so the type permits it and this form costs nothing to be total. It is also
/// why this cannot simply assert: the header is in a target with no deps by
/// design, and A11_CHECK lives behind one.
///
/// Must agree with velox::bits::nwords(), which sizes the READ of the bitmap
/// this sizes the copy of -- see sourceViewFromRowChild() in
/// SourceViewAdapter.h.
constexpr int32_t nullWordsFor(int32_t positions) {
  return positions / 64 + (positions % 64 != 0 ? 1 : 0);
}

/// Hands back `buffer` untouched when it outlives the view, and an arena-owned
/// copy of `count` elements when it does not.
///
/// Only the producer can answer which it is, so it says so rather than this
/// working it out. For a Velox producer the answer comes from
/// `DecodedVector::ownsIndices()` / `ownsNulls()`: storage the decoder owns
/// dies with the decoder, and anything else belongs to the input vector, which
/// outlives the encode.
///
/// `count` is in elements of T -- words for a null bitmap, positions for an
/// index array -- so the caller converts, since only it knows which it holds.
template <typename T>
const T* arenaOwned(
    const T* buffer,
    bool isTransient,
    int32_t count,
    SourceArena& arena) {
  if (buffer == nullptr || !isTransient) {
    return buffer;
  }
  return arena.copy(buffer, count);
}

} // namespace facebook::a11::detail
