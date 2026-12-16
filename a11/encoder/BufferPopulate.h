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

// The byte-moving kernels, over raw buffers.
//
// Every function here takes a SourceView plus destination pointers and
// geometry, and nothing else: no Velox, no ATen, no tensor types. That is the
// point of the file rather than an accident of its contents -- the BUCK target
// depends only on :source_view and :tiled_transpose, the other raw-buffer
// kernel, so an include that would couple these loops to an input format or an
// output container fails the build instead of review.
//
// The reason to want that: a producer whose input is not a Velox vector -- the
// row-oriented inference encoder -- reuses these loops unchanged. Only the
// adapter that builds the SourceView and the driver that builds the plan are
// per-input-format.
//
// A RUN is a SourceView plus a VectorRange (see SourceView.h). Each kernel here
// moves one run, since callers lay out several runs differently. Three layouts
// of several runs are shared widely enough to live here: copyRunsContiguous
// (back to back), copyRunsPadded (fixed-width, tail-padded slots, each run in
// the slot a caller-given mapping names) and transposeRuns (run c to column c,
// its elements a row apart).
//
// Naming follows what the CALLER WANTS, and the caller does not get to choose
// anything else:
//
//   copyRunContiguous   with a source, contiguous destination
//   copyRunStrided      with a source, strided destination
//   fillRunContiguous   no source, contiguous destination
//   fillRunStrided      no source, strided destination
//
// The verb says whether there is a source; the suffix says how the destination
// is laid out. Those are the only two axes, so the four names are the grid.
//
// Everything the DATA decides is resolved inside: all-null versus direct versus
// indexed, and whether a mask is being written. Those are not spelled in the
// names and are not parameters the caller reasons about. `kSourceHasNull` is
// the one exception, and it is still a data property -- it comes from
// source.hasNulls() via dispatchSourceNulls(), and is compile-time only so a
// null-free column pays no test per element.
//
// All of these write EVERY position of the run they are given -- a value where
// present, T{0} where null, with the mask set to match -- so no caller needs to
// pre-initialize. That is a contract, not an implementation detail: it is what
// lets the dense path allocate with at::empty.

#pragma once

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <type_traits>

#include "a11/encoder/ScalarConversion.h"
#include "a11/encoder/SourceView.h"
#include "a11/encoder/TiledTranspose.h"

namespace facebook::a11::detail {

/// Converts a source stream's runtime "has nulls" into a compile-time template
/// argument, so a null-free column pays no null test per element.
///
/// SourceView carries any indirection as a pointer, so unlike the child-vector
/// dispatch this replaces, one bool is all that is left.
///
/// The callback receives one std::bool_constant argument:
///   fn(kSourceHasNull)
template <typename Fn>
void dispatchSourceNulls(bool sourceHasNull, Fn&& fn) {
  if (sourceHasNull) {
    fn(std::bool_constant<true>{});
  } else {
    fn(std::bool_constant<false>{});
  }
}

/// Whether a copy kernel may write source elements of type TIn into a
/// destination of type TOut: see kIsAllowedScalarCopy in ScalarConversion.h.
template <typename TIn, typename TOut>
inline constexpr bool kIsLosslessCopy = kIsAllowedScalarCopy<TIn, TOut>;

/// Writes one value, and one mask bit, over a CONTIGUOUS destination run. No
/// source.
///
/// Three call sites that look unrelated are the same operation: the all-null
/// short-circuit inside the copy kernels, a requested feature that no input
/// column sources, and padding a short row's tail. The last is a WIDTH concern
/// rather than a null one, which is why this outlives null handling for a
/// producer that has no nulls.
///
/// The mask bit is a parameter rather than implied by the value, because the
/// two shapes this serves disagree on it: an absent run is (T{0}, false), a
/// run of a CONSTANT is (k, true). Deriving the bit from the value would write
/// "null" over rows that are present.
///
/// Each destination sits next to what is written into it -- `value` after
/// `dst`, `maskValue` after `maskDst` -- so the pairing is visible at the call
/// site, and `value` cannot be transposed with `numRows` when T is an integer.
template <typename T>
void fillRunContiguous(
    T* dst,
    T value,
    bool* maskDst,
    bool maskValue,
    int32_t numRows) {
  std::fill_n(dst, numRows, value);
  if (maskDst != nullptr) {
    std::memset(maskDst, maskValue ? 1 : 0, static_cast<size_t>(numRows));
  }
}

/// Writes one value, and one mask bit, over a STRIDED destination run. See
/// fillRunContiguous for why the mask bit is its own parameter.
///
/// Split from the contiguous form rather than taking a stride parameter: a
/// stride of 1 is not the same loop with S = 1, it is a memset, and the caller
/// always knows statically which it needs.
template <typename T>
void fillRunStrided(
    T* dst,
    T value,
    bool* maskDst,
    bool maskValue,
    int64_t stride,
    int32_t numRows) {
  for (int32_t i = 0; i < numRows; ++i) {
    const auto idx = static_cast<int64_t>(i) * stride;
    dst[idx] = value;
    if (maskDst != nullptr) {
      maskDst[idx] = maskValue;
    }
  }
}

/// The strided write-out itself, with the source shape already resolved:
/// `kIndexed` and `kSourceHasNull` are both compile-time, so each instantiation
/// is a flat loop with no loop-invariant pointer test left in it.
///
/// Requires a sparsely-null source when kSourceHasNull: the all-null shape
/// carries no bitmap and is handled by copyRunStrided.
template <typename T, bool kIndexed, bool kSourceHasNull>
void writeRunStrided(
    SourceView<T> source,
    T* dst,
    bool* maskDst,
    int64_t stride,
    VectorRange range) {
  for (int32_t i = 0; i < range.size; ++i) {
    const auto srcIdx = range.offset + i;
    const auto idx = static_cast<int64_t>(i) * stride;

    bool isNull = false;
    if constexpr (kSourceHasNull) {
      isNull = isNullInBitmap(source.nulls, srcIdx);
    }

    // The null test comes first: a dictionary's indices are unspecified at
    // null positions, so gathering there could index out of bounds.
    if constexpr (kIndexed) {
      dst[idx] = isNull ? T{0} : source.values()[source.indices[srcIdx]];
    } else {
      dst[idx] = isNull ? T{0} : source.values()[srcIdx];
    }
    if (maskDst != nullptr) {
      maskDst[idx] = !isNull;
    }
  }
}

/// Copies one run to a STRIDED destination: element i lands at dst[i * stride].
///
/// There is no bulk write to hoist here the way copyRunContiguous has -- the
/// stores are `stride` apart either way -- so the ctz null patch that
/// kernel uses does not apply. What is worth hoisting is the shape: isNullAt()
/// and valueAt() re-test a SourceView pointer on every call, and the view
/// arrives by value from the driver so none of it folds. Against a single
/// strided store, three loop-invariant tests are most of the loop body.
///
/// @param dst     Element 0 of this run's destination, NOT the buffer base.
/// @param maskDst Element 0 of the run in the mask buffer, or nullptr.
/// @param stride  Distance in elements between consecutive rows.
template <typename T, bool kSourceHasNull>
void copyRunStrided(
    SourceView<T> source,
    T* dst,
    bool* maskDst,
    int64_t stride,
    VectorRange range) {
  // Entirely null: no bitmap and no values pointer to consult, so this is the
  // one shape that reads nothing at all. Only reachable under kSourceHasNull,
  // since hasNulls() is true for an all-null stream.
  if constexpr (kSourceHasNull) {
    if (source.isAllNull()) {
      fillRunStrided<T>(dst, T{0}, maskDst, false, stride, range.size);
      return;
    }
  }

  if (source.indices == nullptr) {
    writeRunStrided<T, /*kIndexed=*/false, kSourceHasNull>(
        source, dst, maskDst, stride, range);
  } else {
    writeRunStrided<T, /*kIndexed=*/true, kSourceHasNull>(
        source, dst, maskDst, stride, range);
  }
}

/// Copies one run to a CONTIGUOUS destination: element i lands at dst[i].
///
/// Contiguity is what makes the bulk path expressible: a direct source run is
/// copied wholesale and then patched, so the null cost tracks the null COUNT
/// rather than the row count. An indexed source has no bulk write to patch and
/// falls to a gather.
///
/// `TOut`, the destination's element type, is T unless the caller names a
/// wider one (kIsLosslessCopy). Then every element converts on its way: the
/// direct path's memcpy becomes a converting copy, and nothing else changes.
/// It is never deduced from `dst`, which may be null for an empty run.
///
/// @param dst     Element 0 of this run's destination, NOT the buffer base.
/// @param maskDst Element 0 of the run in the mask buffer, or nullptr.
template <typename T, bool kSourceHasNull, typename TOut = T>
void copyRunContiguous(
    SourceView<T> source,
    std::type_identity_t<TOut>* dst,
    bool* maskDst,
    VectorRange range) {
  static_assert(
      kIsAllowedScalarCopy<T, TOut>,
      "copyRunContiguous only performs conversions listed in "
      "kAllowedScalarConversions");

  // A zero-row reservation can hand back a null dst, and memcpy is undefined
  // on one even for zero bytes.
  if (range.size == 0) {
    return;
  }

  if (source.isAllNull()) {
    fillRunContiguous<TOut>(dst, TOut{0}, maskDst, false, range.size);
    return;
  }

  // Bulk fast path: a direct source run is contiguous, so copy it wholesale
  // and patch just the nulls. The copy vectorizes, and forEachNull() makes the
  // patch cost track the null count rather than the row count.
  if (source.indices == nullptr) {
    if constexpr (std::is_same_v<T, TOut>) {
      std::memcpy(dst, source.values() + range.offset, range.size * sizeof(T));
    } else {
      std::copy_n(source.values() + range.offset, range.size, dst);
    }
    if (maskDst) {
      std::memset(maskDst, 1, static_cast<size_t>(range.size));
    }
    if constexpr (kSourceHasNull) {
      const auto begin = range.offset;
      const auto end = begin + range.size;
      // Two lambdas rather than one testing `maskDst`: the test is
      // loop-invariant and belongs outside the walk.
      if (maskDst) {
        forEachNull(source, begin, end, [&](int32_t position) {
          dst[position - begin] = TOut{0};
          maskDst[position - begin] = false;
        });
      } else {
        forEachNull(source, begin, end, [&](int32_t position) {
          dst[position - begin] = TOut{0};
        });
      }
    }
    return;
  }

  // Indexed source: every position is a gather, so there is no bulk write to
  // patch and forEachNull() does not apply. The null test also has to come
  // before the value read -- a dictionary's indices are unspecified where the
  // stream is null, so gathering first can index out of bounds.
  if constexpr (!kSourceHasNull) {
    if (maskDst) {
      std::memset(maskDst, 1, static_cast<size_t>(range.size));
    }
    for (int32_t i = 0; i < range.size; ++i) {
      dst[i] = static_cast<TOut>(valueAt(source, range.offset + i));
    }
    return;
  }

  // Split on maskDst rather than testing it per row: it is loop-invariant,
  // the same hoist the bulk path above makes with its two lambdas.
  if (maskDst) {
    for (int32_t i = 0; i < range.size; ++i) {
      const auto srcIdx = range.offset + i;
      const bool isNull = isNullAt(source, srcIdx);
      dst[i] = isNull ? TOut{0} : static_cast<TOut>(valueAt(source, srcIdx));
      maskDst[i] = !isNull;
    }
  } else {
    for (int32_t i = 0; i < range.size; ++i) {
      const auto srcIdx = range.offset + i;
      dst[i] = isNullAt(source, srcIdx)
          ? TOut{0}
          : static_cast<TOut>(valueAt(source, srcIdx));
    }
  }
}

/// The run loop of copyRunsContiguous. Its own function so `source`, `dst` and
/// `maskDst` arrive as values: captured by reference they stay in memory, and
/// each run's memcpy forces them to be reloaded and re-tested.
template <typename T, bool kSourceHasNull>
void copyRunsContiguousImpl(
    SourceView<T> source,
    T* dst,
    bool* maskDst,
    std::span<const VectorRange> ranges) {
  int64_t written = 0;
  for (const auto& range : ranges) {
    copyRunContiguous<T, kSourceHasNull>(
        source,
        dst + written,
        maskDst != nullptr ? maskDst + written : nullptr,
        range);
    written += range.size;
  }
}

/// Copies `ranges` of `source` back to back into `dst`, positionally: range i
/// starts where range i - 1 ended. Writes every position, like
/// copyRunContiguous, and resolves `kSourceHasNull` once for all of them.
template <typename T>
void copyRunsContiguous(
    SourceView<T> source,
    T* dst,
    bool* maskDst,
    std::span<const VectorRange> ranges) {
  dispatchSourceNulls(source.hasNulls(), [&](auto kSourceHasNull) {
    copyRunsContiguousImpl<T, decltype(kSourceHasNull)::value>(
        source, dst, maskDst, ranges);
  });
}

/// transposeRuns() source by source, each strided across the rows: for few
/// sources, or an element type the tile does not fit.
template <typename T>
void transposeRunsStrided(
    std::span<const SourceView<T>> sources,
    T* data,
    bool* mask,
    int64_t stride,
    VectorRange rows) {
  for (size_t c = 0; c < sources.size(); ++c) {
    dispatchSourceNulls(sources[c].hasNulls(), [&](auto kSourceHasNull) {
      copyRunStrided<T, decltype(kSourceHasNull)::value>(
          sources[c],
          data + c,
          mask != nullptr ? mask + c : nullptr,
          stride,
          rows);
    });
  }
}

/// Transposes the same rows of several sources, one source per column:
/// position rows.offset + r of sources[c] lands at data[r * stride + c], and
/// the mask to match. Writes every position, like the other copies.
///
/// How it transposes is the data's to decide, not the caller's. Many sources,
/// direct or indexed, go a tile at a time through transposeRunsTiled(), whose
/// contiguous bursts beat strided stores once a row spans a few cache lines;
/// few sources, or an element type without a SIMD block, go one at a time
/// through transposeRunsStrided(). kMinTileCols is where tiling starts to pay.
///
/// Requires: row r of the output to read position rows.offset + r of every
/// source, with no row skipped -- the caller's to check, since only it knows
/// how its sources were built.
template <typename T>
void transposeRuns(
    std::span<const SourceView<T>> sources,
    T* data,
    bool* mask,
    int64_t stride,
    VectorRange rows) {
  // Many sources, of a type the tile fits: tiled, one pass over every column.
  if constexpr (tileableType<T>()) {
    if (std::ssize(sources) >= kMinTileCols) {
      transposeRunsTiled<T>(
          sources, data, mask, stride, rows.offset, rows.size);
      return;
    }
  }

  // Otherwise source by source, each strided across the rows.
  transposeRunsStrided<T>(sources, data, mask, stride, rows);
}

/// Copies the non-null elements of `range` of `source` back to back into `dst`
/// and returns how many it wrote: the run with its nulls dropped rather than
/// written as T{0}, for an output that skips nulls. The one copy here that
/// does not write every position of its run, since the run's output length is
/// known only once its nulls are.
template <typename T>
int64_t copyRunSkippingNulls(SourceView<T> source, T* dst, VectorRange range) {
  // Nothing to write without rows or without values.
  if (range.size == 0 || source.isAllNull()) {
    return 0;
  }

  // No nulls: the whole run.
  if (!source.hasNullBitmap()) {
    copyRunContiguous<T, false>(source, dst, nullptr, range);
    return range.size;
  }

  // Direct values: copy the stretches between nulls wholesale, so the cost
  // tracks the null count rather than the row count.
  const int32_t end = range.offset + range.size;
  int64_t written = 0;
  if (source.indices == nullptr) {
    int32_t stretch = range.offset;
    const auto copyStretch = [&](int32_t stretchEnd) {
      if (stretchEnd > stretch) {
        std::memcpy(
            dst + written,
            source.values() + stretch,
            (stretchEnd - stretch) * sizeof(T));
        written += stretchEnd - stretch;
      }
    };
    forEachNull(source, range.offset, end, [&](int32_t position) {
      copyStretch(position);
      stretch = position + 1;
    });
    copyStretch(end);
    return written;
  }

  // Indexed values: test each position before gathering it, since a
  // dictionary's indices are unspecified where the stream is null.
  for (int32_t position = range.offset; position < end; ++position) {
    if (!isNullInBitmap(source.nulls, position)) {
      dst[written++] = valueAt(source, position);
    }
  }
  return written;
}

/// Copies ranges[k] into slot slotOf(k) of `dst` -- the `width` elements at
/// dst + slot * width -- and pads every other position of the `numSlots`
/// slots with (T{0}, false). Ranges are in `source`'s positions. A slot no
/// range fills, or one filled by an empty range, is all padding, which is how
/// an absent row is written: the output cannot tell it from an empty array.
///
/// With std::identity as `slotOf`, range i fills slot i; the overload without a
/// mapping passes it. `slotOf` is called once per range, in order.
///
/// Writes every position of numSlots * width, and resolves `kSourceHasNull`
/// once for all of them. Writes are coalesced inside, so the caller hands over
/// one range per filled slot and nothing else: elements that continue the
/// previous slot's in the source join its copy, and padding joins the padding
/// before it.
///
/// Requires every range's size <= width, and slotOf to be strictly increasing
/// and below numSlots.
///
/// `TOut`, the destination's element type, is T unless the caller names a
/// wider one, as for copyRunContiguous.
template <typename T, typename TOut = T, typename TSlotOf>
void copyRunsPadded(
    SourceView<T> source,
    std::type_identity_t<TOut>* dst,
    bool* maskDst,
    int32_t width,
    int64_t numSlots,
    std::span<const VectorRange> ranges,
    TSlotOf slotOf) {
  // Nothing to write, and a zero-size buffer may come with a null dst.
  if (width == 0 || numSlots == 0) {
    return;
  }

  dispatchSourceNulls(source.hasNulls(), [&](auto kSourceHasNull) {
    // Slots are written front to back, so the next write always starts at
    // dst + written. The last copy or fill is held back while the next one
    // can extend it; at most one of the two is pending.
    int64_t written = 0;
    VectorRange pendingCopy{0, 0};
    int64_t pendingFill = 0;
    const auto maskAt = [&](int64_t position) {
      return maskDst != nullptr ? maskDst + position : nullptr;
    };

    // Writes the held-back copy, if any.
    const auto flushCopy = [&] {
      if (pendingCopy.size == 0) {
        return;
      }
      copyRunContiguous<T, decltype(kSourceHasNull)::value, TOut>(
          source, dst + written, maskAt(written), pendingCopy);
      written += pendingCopy.size;
      pendingCopy.size = 0;
    };

    // Writes the held-back fill, if any.
    const auto flushFill = [&] {
      if (pendingFill == 0) {
        return;
      }
      fillRunContiguous<TOut>(
          dst + written,
          TOut{0},
          maskAt(written),
          false,
          static_cast<int32_t>(pendingFill));
      written += pendingFill;
      pendingFill = 0;
    };

    // Pads `count` whole slots, one at a time so each step stays within the
    // int32_t check. Callers test for skipped slots first, so with
    // std::identity the test folds away and so does the call. Inlined, so the
    // writer's state it touches can stay in registers.
    const auto padSlots = [&](int64_t count) __attribute__((always_inline)) {
      for (; count > 0; --count) {
        flushCopy();
        if (pendingFill + width > std::numeric_limits<int32_t>::max()) {
          flushFill();
        }
        pendingFill += width;
      }
    };

    int64_t lastSlot = -1;
    int64_t rangeIndex = 0;
    for (const auto& range : ranges) {
      // Pad the slots the mapping skips between the previous range's slot and
      // this one's.
      const int64_t slot = slotOf(rangeIndex++);
      if (slot > lastSlot + 1) {
        padSlots(slot - lastSlot - 1);
      }
      lastSlot = slot;

      // The slot's elements extend the held-back copy when they follow it in
      // the source. A copy is one stretch of the source, so its size always
      // fits int32_t.
      if (range.size > 0) {
        flushFill();
        if (range.offset != pendingCopy.offset + pendingCopy.size) {
          flushCopy();
          pendingCopy.offset = range.offset;
        }
        pendingCopy.size += range.size;
      }

      // Its padding extends the held-back fill, as far as int32_t allows.
      const int32_t padding = width - range.size;
      if (padding > 0) {
        flushCopy();
        if (pendingFill + padding > std::numeric_limits<int32_t>::max()) {
          flushFill();
        }
        pendingFill += padding;
      }
    }

    // Pad the slots after the last range, then write whatever is still held
    // back.
    if (numSlots > lastSlot + 1) {
      padSlots(numSlots - lastSlot - 1);
    }
    flushCopy();
    flushFill();
  });
}

/// Same, with range i filling slot i: one slot per range.
template <typename T, typename TOut = T>
void copyRunsPadded(
    SourceView<T> source,
    std::type_identity_t<TOut>* dst,
    bool* maskDst,
    int32_t width,
    std::span<const VectorRange> ranges) {
  copyRunsPadded<T, TOut>(
      source,
      dst,
      maskDst,
      width,
      static_cast<int64_t>(ranges.size()),
      ranges,
      std::identity{});
}

} // namespace facebook::a11::detail
