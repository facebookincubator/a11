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

// A plain-buffer view of one contiguous input stream, used by the dense
// populate kernels.
//
// Deliberately free of Velox: the kernels that consume this only move bytes,
// so they work equally well over Velox vectors or raw buffers from another
// producer. Velox enters only through sourceViewFromDecoded().
//
// "Stream" is neutral about orientation -- a column for a column-major source,
// a row for a row-major one -- so the same type serves both, and a row-major
// source feeding a column-major output is the same transpose reversed.
//
// The null state is encoded in the pointers rather than a separate tag, so an
// inconsistent combination cannot be represented:
//
//   values == nullptr                  entirely null   -> memset
//   values != nullptr, nulls == nullptr no nulls        -> memcpy
//   values != nullptr, nulls != nullptr sparsely null   -> memcpy + patch
//
// Note this forces the producer to resolve "a null buffer exists but no bit is
// set" up front: it must pass nulls == nullptr for such a stream, so the
// flagged-clean shape cannot leak through as sparsely-null.
//
// `values` is always a plain array of T, including T = bool at one byte per
// element: a producer holding bit-packed booleans unpacks on the way in rather
// than handing its storage layout across. A kernel wanting to consume bits
// directly should get a sibling view over a distinct packed element type, NOT
// a special case inside this one, so neither can be handed the other's data.

#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <ostream>
#include <span>
#include <string>

namespace facebook::a11::detail {

/// The part of a SourceView that does not depend on its element type: all of
/// it, since the values are held untyped and only SourceView<T> reads them.
/// Lets a holder keep views of any element type without knowing what they are
/// made of; SourceView<T>(base) restores the typed view.
class SourceViewBase {
 public:
  SourceViewBase() = default;

  /// Velox convention: a SET bit means NOT null. nullptr means no nulls.
  /// Indexed by STREAM POSITION i, never indices[i] -- already resolved
  /// through the indirection, so patching nulls needs no gather.
  const uint64_t* nulls{nullptr};

  /// Indirection for dictionary-encoded sources. nullptr means direct.
  /// int32_t rather than velox::vector_size_t so this header pulls in no
  /// Velox; the adapter static_asserts that the two agree.
  ///
  /// GARBAGE AT NULL POSITIONS. Velox does not constrain a dictionary's index
  /// values where the stream is null -- they can be stale, uninitialised, or
  /// simply out of range for `values`. This is not a quirk of one producer:
  /// the buffer may be BORROWED from the input vector rather than built here,
  /// so nothing normalises it on the way in.
  ///
  /// A consumer must therefore consult `nulls` BEFORE gathering, never after.
  /// Reading values[indices[i]] first and discarding it if null is a
  /// heap-buffer-overflow, not a wasted load.
  const int32_t* indices{nullptr};

  /// True when the whole stream is null, so no element is ever read.
  bool isAllNull() const {
    return values_ == nullptr;
  }

  /// True when a null bitmap is present -- that is, the stream is SPARSELY
  /// null. Deliberately not spelled "hasNulls": an all-null stream carries no
  /// bitmap, so this is FALSE for it, which reads as a contradiction under
  /// the other name.
  bool hasNullBitmap() const {
    return nulls != nullptr;
  }

  /// True when the stream contains at least one null, by either shape. Not
  /// "may": a producer must not attach a bitmap that has no null set (see the
  /// flagged-clean note above), nor one whose bits are all clear -- that is
  /// the all-null shape and belongs in `values`. So a bitmap present means at
  /// least one null and not every one.
  ///
  /// This is what to branch on when deciding whether a null test is needed at
  /// all. Keying off hasNullBitmap() alone skips the test for an all-null
  /// stream and then reads through a values pointer that is not there.
  bool hasNulls() const {
    return isAllNull() || hasNullBitmap();
  }

 protected:
  SourceViewBase(
      const void* values,
      const uint64_t* nulls,
      const int32_t* indices)
      : nulls{nulls}, indices{indices}, values_{values} {}

  /// Element i is values[indices ? indices[i] : i]. nullptr means the whole
  /// stream is null and no element is read. Typed by SourceView<T>::values().
  const void* values_{nullptr};
};

/// One contiguous input stream of source elements. Length is a property of
/// the collection, not the stream, so it is passed alongside rather than
/// stored.
///
/// LIFETIME: this only borrows, from two places, and both must outlive every
/// kernel call that reads it. The producer's own buffers -- for
/// sourceViewFromDecoded, the input Velox vector's values, and where they can
/// be borrowed rather than composed, its null bitmap and its dictionary
/// indices. And the SourceArena the producer built the rest into, which stays
/// valid until its next reset().
///
/// Note what that does NOT include: the DecodedVector. Anything Velox
/// materialises into decoder-owned storage is copied out, so a decoder may be
/// reused or destroyed while views built from it are live. The borrows above
/// are all from the INPUT VECTOR, whose lifetime the producer already
/// guarantees for the duration of an encode.
template <typename T>
struct SourceView : SourceViewBase {
  SourceView() = default;

  /// Restores the typed view of `base`, which must have been built as a
  /// SourceView<T>. SourceView<T> adds no data, so nothing is lost.
  explicit SourceView(const SourceViewBase& base) : SourceViewBase{base} {}

  const T* values() const {
    return static_cast<const T*>(values_);
  }

  /// Named constructors, so the pointer convention above is stated once here
  /// rather than re-derived at each call site.
  static SourceView allNull() {
    return SourceView{};
  }

  static SourceView clean(const T* values, const int32_t* indices = nullptr) {
    return SourceView{values, nullptr, indices};
  }

  static SourceView withNulls(
      const T* values,
      const uint64_t* nulls,
      const int32_t* indices = nullptr) {
    return SourceView{values, nulls, indices};
  }

 private:
  SourceView(const T* values, const uint64_t* nulls, const int32_t* indices)
      : SourceViewBase{values, nulls, indices} {}
};

/// A contiguous range of stream positions: [offset, offset + size).
///
/// A SourceView has no position of its own -- length is a property of the
/// collection, not the stream -- so a kernel is given a view plus one of
/// these. That pair is what the encoder calls a RUN, and it is the unit every
/// copy kernel works in. Multiple ranges over one view express a
/// non-contiguous selection.
///
/// `int32_t` rather than velox::vector_size_t for the reason given on
/// SourceView::indices: this header pulls in no Velox, and the adapter
/// static_asserts that the two agree.
struct VectorRange {
  int32_t offset;
  int32_t size;

  bool operator==(const VectorRange&) const = default;

  /// "[offset, offset + size)".
  std::string toString() const {
    return "[" + std::to_string(offset) + ", " + std::to_string(offset + size) +
        ")";
  }
};

/// Prints toString(), so a test shows a mismatched range rather than its bytes.
inline std::ostream& operator<<(std::ostream& out, const VectorRange& range) {
  return out << range.toString();
}

/// How much a set of ranges covers: `size` is the total of their sizes, which
/// is what a kernel writes, and `end` is the position just past the furthest
/// one, which is how far into the view it reads. Ranges may overlap or come in
/// any order.
struct RangesExtent {
  int64_t size{0};
  int32_t end{0};
};

inline RangesExtent extentOf(std::span<const VectorRange> ranges) {
  RangesExtent extent;
  for (const auto& range : ranges) {
    extent.size += range.size;
    extent.end = std::max(extent.end, range.offset + range.size);
  }
  return extent;
}

// ---- Null bitmap words -----------------------------------------------------
//
// Deliberately not velox::bits::*, however similar: this header pulls in no
// Velox, which is the whole point of it. All of these are constexpr over
// scalars, so each inlines to the shift and mask it spells out.

/// The null positions of the word holding `position`, as SET bits. Velox's
/// convention is the other way round -- a set bit means NOT null -- so the
/// nulls are the complement. Naming that here is what lets the walk below be
/// read without carrying the inversion through every step.
inline uint64_t nullsOfWord(const uint64_t* nulls, int32_t position) {
  return ~nulls[position >> 6];
}

/// Every bit at or after `offset` in a word: drops the positions before the
/// start of a range.
constexpr uint64_t bitsFrom(int32_t offset) {
  return ~0ULL << offset;
}

/// Every bit before `offset` in a word: drops the positions at and after the
/// end of a range. `offset` is 1..63 -- a range ending on a word boundary
/// needs no mask, and the shift is undefined at 0 and 64 anyway.
constexpr uint64_t bitsUpTo(int32_t offset) {
  return ~0ULL >> (64 - offset);
}

/// Clears the lowest set bit, so a walk visits each of them exactly once.
constexpr uint64_t withoutLowestBit(uint64_t bits) {
  return bits & (bits - 1);
}

/// True when position `position` is null, for a stream already known to be
/// SPARSELY null -- both `values` and `nulls` present.
///
/// The shape tests isNullAt() makes are loop-invariant, so a kernel that has
/// resolved the shape once should hoist them and call this per position
/// instead. Reads the bitmap directly rather than borrowing a bit utility, so
/// this header stays dependency-free for a consumer that has no Velox.
inline bool isNullInBitmap(const uint64_t* nulls, int32_t position) {
  return (nullsOfWord(nulls, position) & (1ULL << (position & 63))) != 0;
}

/// True when stream position `position` is null, for a stream of any shape.
template <typename T>
inline bool isNullAt(const SourceView<T>& source, int32_t position) {
  if (source.isAllNull()) {
    return true;
  }
  if (source.nulls == nullptr) {
    return false;
  }
  return isNullInBitmap(source.nulls, position);
}

/// The value at stream position `position`.
///
/// Only meaningful where isNullAt() is false: a dictionary's indices are
/// unspecified at null positions, so calling this first can index out of
/// bounds. Test the null before reading the value, never the other way round.
template <typename T>
inline T valueAt(const SourceView<T>& source, int32_t position) {
  return source.values()[source.indices ? source.indices[position] : position];
}

/// Calls fn(position) for each null stream position in [begin, end), in
/// ascending order. Exactly the positions isNullAt() reports null, so the two
/// are interchangeable and testable against each other.
///
/// Walks the bitmap a word at a time and picks bits off with count-trailing-
/// zeros, so the cost tracks the NULL COUNT plus one load per 64 positions,
/// rather than one test and one data-dependent branch per position. That
/// second property is the one that usually pays: a per-position `if (isNull)`
/// over irregularly placed nulls mispredicts, and a mispredict costs more than
/// the whole word's worth of work here.
template <typename T, typename Fn>
inline void
forEachNull(const SourceView<T>& source, int32_t begin, int32_t end, Fn&& fn) {
  if (source.isAllNull()) {
    for (int32_t position = begin; position < end; ++position) {
      fn(position);
    }
    return;
  }
  if (source.nulls == nullptr || begin >= end) {
    return;
  }

  const auto walk = [&fn](int32_t wordBegin, uint64_t wordNulls) {
    while (wordNulls != 0) {
      fn(wordBegin + std::countr_zero(wordNulls));
      wordNulls = withoutLowestBit(wordNulls);
    }
  };

  int32_t position = begin;

  // Leading partial word. Split out so the interior loop below needs no
  // masking at all -- only the two ends of the range are ever partial. A range
  // ending inside it ends here: in the last word an int32_t holds, the next
  // word's start does not fit one.
  if ((position & 63) != 0) {
    const int32_t wordBegin = position & ~63;
    const auto wordNulls =
        nullsOfWord(source.nulls, wordBegin) & bitsFrom(position - wordBegin);
    if (end - wordBegin < 64) {
      walk(wordBegin, wordNulls & bitsUpTo(end - wordBegin));
      return;
    }
    walk(wordBegin, wordNulls);
    position = wordBegin + 64;
  }

  // Whole words, while one fits before `end`: tested on what is left rather
  // than on position + 64, which need not fit an int32_t.
  for (; end - position >= 64; position += 64) {
    const uint64_t notNull = source.nulls[position >> 6];
    if (notNull == 0) {
      // Not one NOT-null bit, so every position in the word is null. A counted
      // loop has no ctz -> blsr dependency chain and leaves the callback's
      // stores contiguous, so the compiler can vectorise what the bit walk
      // would have emitted one at a time.
      for (int32_t p = position; p < position + 64; ++p) {
        fn(p);
      }
    } else {
      walk(position, ~notNull);
    }
  }

  if (position < end) {
    walk(
        position,
        nullsOfWord(source.nulls, position) & bitsUpTo(end - position));
  }
}

} // namespace facebook::a11::detail
