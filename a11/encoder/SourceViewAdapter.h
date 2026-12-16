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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "a11/Exceptions.h"
#include "a11/encoder/SourceArena.h"
#include "a11/encoder/SourceView.h"
#include "velox/common/base/BitUtil.h"
#include "velox/type/CppToType.h"
#include "velox/vector/DecodedVector.h"

// The one Velox-aware step between a DecodedVector and the plain-buffer
// SourceView the kernels consume: the views of decoded vectors, and of a ROW's
// children read through the ROW's wrap.

namespace facebook::a11::detail {

using velox::vector_size_t;

/// A wrap, as a dictionary vector carries it but without its base: which
/// entry of a stream each row reads, and which rows are null. Row i
/// reads entry `indices[i]`, or entry i when `indices` is null; `nulls`
/// follows Velox, a set bit for a present row, and is null when no row is
/// null. A null row's index is still one of the stream's entries -- 0 will do
/// -- so a reader may gather before it tests. Both default to null: every row
/// reads its own entry, and none is null.
struct WrapView {
  const int32_t* indices{nullptr};
  const uint64_t* nulls{nullptr};
};

/// The view for a CONSTANT base, expanded into `arena` rather than given a
/// broadcast state of its own so it reaches kernels as an ordinary contiguous
/// stream.
///
/// The two shapes a constant's single element can take as a stream. Returned
/// together because they are one decision: a real run has no indirection, and
/// an indirected one has no run. Leaving the caller to set both invites the
/// combination where they disagree.
template <typename T>
struct ConstantStream {
  const T* values{nullptr};
  /// nullptr when `values` is a genuine run, one entry per position.
  const int32_t* indices{nullptr};
};

/// Presents a constant's single element as `size` positions.
///
/// A trivially-copyable element is repeated into the arena, which leaves the
/// stream contiguous for the byte-moving kernels. Anything else cannot be: the
/// arena hands out raw bytes and never constructs, so N copies of a
/// std::shared_ptr are not expressible. Such a constant is presented as what it
/// already is -- a degenerate dictionary, every position resolving to the one
/// element -- which costs an int32_t run instead and reads identically through
/// valueAt().
template <typename T>
ConstantStream<T>
constantStream(const T* value, vector_size_t size, SourceArena& arena) {
  if constexpr (std::is_trivially_copyable_v<T>) {
    return {.values = arena.expand<T>(size, *value), .indices = nullptr};
  } else {
    if (size == 0) {
      // take<T>(0) hands back nullptr, and memset is undefined on a null
      // destination even for zero bytes -- the same guard copy() carries.
      return {.values = value, .indices = nullptr};
    }
    auto* toOne = arena.take<int32_t>(size);
    std::memset(toOne, 0, static_cast<size_t>(size) * sizeof(int32_t));
    return {.values = value, .indices = toOne};
  }
}

/// There is no index to apply here, though the call site looks like it assumes
/// one: a scalar ConstantVector resolves it at construction. setInternalState()
/// copies valueAt(index_) into its single `value_`, takes isNull_ from that
/// same position, and drops valueVector_ -- so valuesAsVoid() IS the value and
/// isNullAt() is uniform across positions. Velox reads it the same way
/// (DecodedVector::setBaseDataForConstant), and only keeps constantIndex_ for
/// the complex kinds this adapter rejects on type. See
/// sourceViewConstantWrappedAtNonZeroIndex for the test that pins this.
template <typename T>
SourceView<T> constantSourceView(
    velox::DecodedVector& decoded,
    vector_size_t size,
    SourceArena& arena) {
  const auto* base = decoded.base();
  if (base->isNullAt(0)) {
    // Every position resolves to the one null element, answered without
    // touching a bitmap. That matters beyond speed: Velox backs a null
    // constant with a single shared word (DecodedVector::constantNullMask_),
    // so probing `size` bits of it would run off the end for any size over 64.
    return SourceView<T>::allNull();
  }

  // ConstantVector::valuesAsVoid() is its single value, for bool as much as
  // for anything else, so this needs no separate bit handling.
  const auto* value = static_cast<const T*>(base->valuesAsVoid());
  A11_CHECK(value != nullptr, "Non-null constant has no value to read");
  const auto [expanded, indices] = constantStream<T>(value, size, arena);

  // A wrapper can add nulls on top of a non-null constant; decoded.nulls() is
  // where those are combined into stream-position space.
  if (!decoded.hasNulls()) {
    return SourceView<T>::clean(expanded, indices);
  }
  // Nulls over a NON-null constant can only have come from the extra-nulls arm
  // of setBaseDataForConstant(), which composes a bitmap `size` bits wide. A
  // constant mapping here would instead mean nulls_ is constantNullMask_, one
  // shared static word, and the scan below would read past it for any size
  // over 64. Asserted rather than branched on because it is Velox's invariant,
  // not ours: nothing here would notice if it stopped holding.
  A11_CHECK(
      !decoded.isConstantMapping(),
      "Constant mapping carries nulls over a non-null constant");
  const auto* wrapperNulls = decoded.nulls();
  if (velox::bits::isAllSet(wrapperNulls, 0, size, /*value=*/false)) {
    return SourceView<T>::allNull();
  }
  // A ConstantVector keeps its nullness in a scalar flag rather than a bitmap,
  // so a bitmap here came from a wrapper over the constant. Whether that is
  // the wrapper's own buffer or storage the decoder composed is the decoder's
  // question to answer, not something to infer from the encoding.
  return SourceView<T>::withNulls(
      expanded,
      arenaOwned(wrapperNulls, decoded.ownsNulls(), nullWordsFor(size), arena),
      indices);
}

/// Builds a SourceView over a decoded Velox vector.
///
/// TOTAL: every input a dense column can legitimately hold maps to a view, so
/// this returns one rather than an optional. SourceView is meant to be the
/// only layout kernels accept, and an escape hatch here would keep a second,
/// Velox-shaped input path alive beside it. Flat and dictionary sources are
/// borrowed (the latter via `indices`); lazy is already loaded by decode();
/// anything entirely null becomes the all-null view; constants and booleans
/// are built into `arena`.
///
/// What each input yields, and what it costs. "Borrowed" points into the input
/// vector and allocates nothing. "Built" is new content in `arena` -- a change
/// of representation, not of lifetime. "Copied" is a verbatim duplicate, taken
/// only because the decoder owns the original and overwrites it on its next
/// decode().
///
///   input                             values    nulls     indices
///   --------------------------------- --------- --------- ---------
///   flat, no nulls                    borrowed  --        --
///   flat, some nulls                  borrowed  borrowed  --
///   flat, entirely null               --        --        --
///   dictionary, no nulls              borrowed  --        borrowed
///   dictionary, null-bearing base     borrowed  copied    borrowed
///   dictionary, nulls on the wrapper  borrowed  copied    borrowed
///   dictionary over dictionary        borrowed  copied    copied
///   constant, non-null                built*    --        --*
///   constant, null                    --        --        --
///   dictionary over constant          built*    copied    --*
///   any of the above, T = bool        built     as above  --
///
/// `values` is never copied: for a flat base it is the input's own buffer
/// whatever the wrapping. Only constants and booleans build one, and both are
/// forced by representation rather than by ownership -- a constant holds one
/// element where a kernel wants `size` of them, and Velox packs booleans as
/// bits where SourceView wants bytes. A bool view carries no indices either,
/// since the indirection is resolved as it unpacks.
///
/// (*) The two constant rows hold for a trivially-copyable element. Anything
/// else cannot be repeated -- the arena writes raw bytes and never constructs
/// -- so its `values` is borrowed and an `indices` run is built instead, every
/// position resolving to the one element. See constantStream().
///
/// Both copies are of content the DECODER composed: stream-space nulls it
/// gathered, or indices it merged across two wrappings. They are the price of
/// not holding decoder storage, not redundant work. Everything the input
/// vector owns is borrowed, which is why the common shapes allocate nothing.
///
/// THROWS for malformed input rather than declining it: a child whose type
/// disagrees with the column, or a base encoding with no readable values
/// buffer (BIASED, which Velox does not produce).
///
/// Being total is not the same as every kernel accepting every view -- one
/// needing contiguous sources still cannot consume a view carrying `indices`.
/// That is a question about the view, which callers can ask directly.
///
/// `decoded` is non-const because hasNulls() normalises the flagged-clean
/// case, and nulls() may materialise.
///
/// LIFETIME: the view does NOT borrow from `decoded`. Velox materialises
/// combined wrappings into storage the decoder owns and overwrites on its next
/// decode(), so anything from there is copied into `arena`. A caller may
/// therefore reuse or destroy the decoder while views built from it are live.
///
/// What the view does borrow is the input vector's buffers -- its values, and
/// its null bitmap where an identity mapping let that be borrowed rather than
/// copied -- and `arena`, until its next reset(). Both must outlive every
/// kernel call that reads the view.
static_assert(
    std::is_same_v<velox::vector_size_t, int32_t>,
    "SourceView declares its indices as int32_t to avoid depending on Velox; "
    "if vector_size_t changes width, SourceView must change with it.");

template <typename T>
SourceView<T> sourceViewFromDecoded(
    velox::DecodedVector& decoded,
    vector_size_t size,
    SourceArena& arena) {
  const auto* base = decoded.base();
  // The guard that makes reading the values buffer as T safe: without it a
  // mismatched child would be reinterpreted rather than rejected.
  A11_CHECK(
      base->typeKind() == velox::CppToType<T>::typeKind,
      "Dense child of type {} does not match the element type the column was "
      "resolved to",
      base->type()->toString());

  // A constant base, however it was reached. Directly it is a constant
  // mapping; under a dictionary the indices all resolve to the same element,
  // so it expands identically -- and that wrapper is where a non-identity
  // mapping over a CONSTANT base comes from, which would otherwise fall
  // through to the FLAT check below and be refused.
  if (base->encoding() == velox::VectorEncoding::Simple::CONSTANT) {
    return constantSourceView<T>(decoded, size, arena);
  }

  // Not redundant with isIdentityMapping(): that flag means the INDEX mapping
  // is identity, not that a values buffer exists, and DecodedVector sets it
  // for BIASED, ROW, ARRAY, MAP, FLAT_MAP and LAZY too. typeKind above already
  // excludes the complex kinds, leaving BIASED, whose buffer holds deltas.
  //
  // A member read rather than a dynamic_cast to FlatVector<T>: this runs once
  // per column, and the RTTI lookup measured ~22% of the tiled kernel.
  A11_CHECK(
      base->encoding() == velox::VectorEncoding::Simple::FLAT,
      "Dense child of type {} has an encoding with no readable values buffer",
      base->type()->toString());

  // Velox allocates no values buffer for an entirely-null flat vector (see the
  // FLAT case in DecodedVector::setBaseData), so a missing buffer IS all-null.
  // True under an indirection too: a dictionary only selects from its base.
  const auto* rawValues = base->valuesAsVoid();
  if (rawValues == nullptr) {
    return SourceView<T>::allNull();
  }

  // Not base->rawNulls(): that is base-index space, so under an indirection it
  // would be read at the wrong positions. decoded.nulls() combines wrapper and
  // base nulls into the stream-position space SourceView documents.
  const auto* decodedNulls = decoded.hasNulls() ? decoded.nulls() : nullptr;
  // Velox sets a bit for NOT-null, so "entirely null" is all bits clear.
  // Screened before taking ownership: an all-null stream keeps no bitmap, so
  // copying one first would be work thrown away.
  if (decodedNulls != nullptr &&
      velox::bits::isAllSet(decodedNulls, 0, size, /*value=*/false)) {
    return SourceView<T>::allNull();
  }
  const auto* nulls =
      arenaOwned(decodedNulls, decoded.ownsNulls(), nullWordsFor(size), arena);

  if constexpr (std::is_same_v<T, bool>) {
    // No `const bool*` to borrow, so the bits are unpacked into caller
    // storage, keeping Velox's packing out of SourceView entirely.
    const auto* bits = static_cast<const uint64_t*>(rawValues);
    auto* unpacked = arena.take<bool>(size);
    if (decoded.isIdentityMapping()) {
      // Clear then set, so whole zero words are skipped rather than tested bit
      // by bit -- the same shape as the null patching in the tiled kernel.
      // take<bool>(0) can hand back nullptr, and memset is undefined on a null
      // destination even for zero bytes.
      if (size > 0) {
        std::memset(unpacked, 0, static_cast<size_t>(size));
      }
      velox::bits::forEachSetBit(
          bits, 0, size, [unpacked](int32_t bit) { unpacked[bit] = true; });
    } else {
      // Per element through an indirection. The null test comes first: Velox
      // leaves a dictionary's indices undefined at null positions, so reading
      // one could index outside the base.
      for (vector_size_t row = 0; row < size; ++row) {
        unpacked[row] = !decoded.isNullAt(row) && decoded.valueAt<bool>(row);
      }
    }
    return nulls == nullptr ? SourceView<bool>::clean(unpacked)
                            : SourceView<bool>::withNulls(unpacked, nulls);
  } else {
    // Carried as an indirection rather than resolved. indices() comes before
    // ownsIndices(): ownership is only settled once the decoder has
    // materialised whatever it is going to materialise.
    const int32_t* indices = nullptr;
    if (!decoded.isIdentityMapping()) {
      const auto* decodedIndices = decoded.indices();
      indices = arenaOwned(decodedIndices, decoded.ownsIndices(), size, arena);
    }
    const auto* values = static_cast<const T*>(rawValues);
    return nulls == nullptr ? SourceView<T>::clean(values, indices)
                            : SourceView<T>::withNulls(values, nulls, indices);
  }
}

/// Turns a merged null bitmap into whichever of SourceView's three shapes it
/// actually is, re-screening BOTH ends just as sourceViewFromDecoded does.
///
/// Every position null: the parent's and child's nulls need only cover the
/// stream between them. SourceView spells that `values == nullptr`, not a
/// bitmap with no bit set.
///
/// No position null: equally reachable, and easier to miss. A null-free parent
/// over a null-free child sets every bit, and so does a parent whose nulls all
/// fall outside [0, rowsEnd) -- `parentHasNull` says the ROW has a null
/// somewhere, not one inside the window being encoded. Handing that bitmap
/// back would re-create the flagged-clean shape the adapter just normalised
/// away, and every kernel downstream would take its null path over a column
/// that has none.
///
/// Both scans stop at the first bit that disagrees, so the common
/// sparsely-null case pays almost nothing.
template <typename T>
SourceView<T> viewFromMergedNulls(
    const SourceView<T>& child,
    const uint64_t* merged,
    const int32_t* indices,
    vector_size_t rowsEnd) {
  if (velox::bits::isAllSet(merged, 0, rowsEnd, /*value=*/false)) {
    return SourceView<T>::allNull();
  }
  if (velox::bits::isAllSet(merged, 0, rowsEnd, /*value=*/true)) {
    return SourceView<T>::clean(child.values(), indices);
  }
  return SourceView<T>::withNulls(child.values(), merged, indices);
}

/// `inner`, a wrap over a stream `innerSize` rows long, read through `outer`,
/// a wrap over inner's rows, for rows [0, numRows): row i reads inner's row
/// `outer.indices[i]` (or i), and through it inner's entry; null where outer
/// has row i null or inner has the row it reads null. An identity `outer`
/// needs `inner` at least `numRows` long.
///
/// Borrows what it does not compose -- one side's indices when the other's
/// are identity, one side's nulls when the other has none -- so the result
/// lives as long as both. What it composes is allocated from `arena`. Its
/// nulls may be set without any row in [0, numRows) being null: a borrowed
/// bitmap is not rescanned.
inline WrapView composeWraps(
    WrapView outer,
    vector_size_t numRows,
    WrapView inner,
    vector_size_t innerSize,
    SourceArena& arena) {
  // An identity, null-free outer adds nothing.
  if (outer.indices == nullptr && outer.nulls == nullptr) {
    return inner;
  }

  // Only null rows can read a stream with no rows, and they read entry 0 of
  // whatever is below it.
  if (innerSize == 0) {
    return outer;
  }

  // The indices: one side's when the other's are identity, else inner's
  // gathered at outer's.
  const int32_t* indices =
      outer.indices == nullptr ? inner.indices : outer.indices;
  if (outer.indices != nullptr && inner.indices != nullptr) {
    auto* gathered = arena.take<int32_t>(numRows);
    for (vector_size_t row = 0; row < numRows; ++row) {
      gathered[row] = inner.indices[outer.indices[row]];
    }
    indices = gathered;
  }

  // The nulls: outer's when inner has none. Outer has nulls or indices here,
  // so inner's never pass through as they are.
  if (inner.nulls == nullptr) {
    return {indices, outer.nulls};
  }

  // Identity outer: the same rows, so the bitmaps AND a word at a time.
  const auto words = static_cast<vector_size_t>(velox::bits::nwords(numRows));
  auto* merged = arena.take<uint64_t>(words);
  if (outer.indices == nullptr) {
    for (vector_size_t word = 0; word < words; ++word) {
      merged[word] = outer.nulls[word] & inner.nulls[word];
    }
    return {indices, merged};
  }

  // Else the bit of each row's inner row, gathered a word of rows at a time,
  // ANDed with outer's nulls.
  for (vector_size_t word = 0; word < words; ++word) {
    const vector_size_t begin = word * 64;
    const vector_size_t end = std::min<vector_size_t>(begin + 64, numRows);
    uint64_t present = 0;
    for (vector_size_t row = begin; row < end; ++row) {
      const auto innerRow = outer.indices[row];
      present |= ((inner.nulls[innerRow >> 6] >> (innerRow & 63)) & 1ULL)
          << (row - begin);
    }
    merged[word] =
        outer.nulls != nullptr ? present & outer.nulls[word] : present;
  }
  return {indices, merged};
}

/// `child`, `childSize` entries long, read through `wrap`: entry i of the
/// result is `child`'s entry `wrap.indices[i]`, or entry i for an identity
/// wrap, null where `wrap` has row i null or the child's entry is null, for i
/// in [0, numRows). An identity wrap needs a child at least `numRows` long.
///
/// The child comes back unchanged for an identity, null-free wrap. Otherwise
/// its own indices and nulls are a wrap over its values, composed with `wrap`
/// by composeWraps(), whose borrowing rules the result follows.
template <typename T>
SourceView<T> sourceViewThroughWrap(
    const SourceView<T>& child,
    vector_size_t childSize,
    WrapView wrap,
    vector_size_t numRows,
    SourceArena& arena) {
  // An identity, null-free wrap adds nothing.
  if (wrap.indices == nullptr && wrap.nulls == nullptr) {
    return child;
  }

  // A null row cannot un-null a value, so an all-null child stays all-null;
  // and a child with no entries has none for a row to read.
  if (child.isAllNull() || childSize == 0) {
    return SourceView<T>::allNull();
  }

  // The child's values read through both wraps, its own inside `wrap`.
  const auto composed = composeWraps(
      wrap, numRows, {child.indices, child.nulls}, childSize, arena);
  if (composed.nulls == nullptr) {
    return SourceView<T>::clean(child.values(), composed.indices);
  }
  return viewFromMergedNulls<T>(
      child, composed.nulls, composed.indices, numRows);
}

/// The wrap of one ROW level, `decoded`, over its rows [0, numRows): its
/// indices, 0 at a null row since Velox leaves a dictionary's indices
/// undefined there, and its nulls. None at all for an identity, null-free ROW.
///
/// Borrows the decode's indices and nulls, so the wrap is valid until
/// `decoded`'s next decode(); only indices zeroed at null rows are copied,
/// into `arena`.
///
/// `direct`/`hasNull` are passed in, for the reason given on
/// sourceViewFromRowChild(). `hasNull` says the ROW may have nulls: a decode
/// with no bitmap has none.
inline WrapView wrapOf(
    velox::DecodedVector& decoded,
    vector_size_t numRows,
    bool direct,
    bool hasNull,
    SourceArena& arena) {
  // An identity mapping has no indices.
  const uint64_t* nulls = hasNull ? decoded.nulls() : nullptr;
  if (direct) {
    return {nullptr, nulls};
  }

  // A null-free ROW's indices are its decode's as they are.
  const auto* decodedIndices = decoded.indices();
  if (nulls == nullptr) {
    return {decodedIndices, nullptr};
  }

  // Else 0 at each null row.
  auto* indices = arena.take<int32_t>(numRows);
  for (vector_size_t row = 0; row < numRows; ++row) {
    indices[row] = velox::bits::isBitSet(nulls, row) ? decodedIndices[row] : 0;
  }
  return {indices, nulls};
}

/// Folds the ROW levels above a child, as `wrap`, into the child's view, so a
/// kernel sees a single stream instead of the levels' decoders plus a child
/// view: entry i is the child's value for row i, for i in [0, rowsEnd).
///
/// The levels contribute two things and both have to be absorbed: their nulls
/// (a null row makes every column null at that position) and their index
/// mapping (a dictionary-wrapped ROW resolves output position i to some other
/// base row). This is the same composition DecodedVector performs when it
/// combines wrappers -- indices composed, nulls merged -- applied to ROW
/// wrappers rather than to dictionary ones.
///
/// Note the null merge is an AND, not an OR. Velox sets a bit for NOT-null,
/// so "null if either is null" is "not-null only where both are not-null".
///
/// Returns the child's view UNCHANGED for an identity, null-free wrap, which is
/// the common case; nothing is allocated or copied there.
template <typename T>
SourceView<T> sourceViewFromRowChild(
    velox::DecodedVector& childDecoded,
    WrapView wrap,
    vector_size_t rowsEnd,
    SourceArena& arena) {
  // The child is indexed by base row, so its view has to span every row the
  // mapping can resolve to -- which is not the same span in both cases.
  // An identity wrap resolves row i to base row i, so nothing past rowsEnd is
  // reachable and the window is enough. Mapped ones can land anywhere, so they
  // need the whole child. Sizing the identity case by the window is what stops
  // a caller encoding a sub-range from paying for the entire vector.
  //
  // The check is load-bearing for an identity wrap, and has to precede the
  // build: the view and the word-wise merge read nwords(rowsEnd) words of the
  // child's bitmap, an arena slice sized from this span. A mapping wrap has no
  // such relation -- the child may legitimately be shorter than the stream.
  const bool identity = wrap.indices == nullptr;
  if (identity) {
    A11_CHECK_LE(
        rowsEnd,
        childDecoded.size(),
        "Identity-mapped row range reaches past the child it reads from");
  }
  const auto childSize = identity ? rowsEnd : childDecoded.size();
  return sourceViewThroughWrap<T>(
      sourceViewFromDecoded<T>(childDecoded, childSize, arena),
      childSize,
      wrap,
      rowsEnd,
      arena);
}

/// The same, for a child of one ROW, `rowDecoded`.
///
/// `parentDirect`/`parentHasNull` are PASSED IN, never derived here. Deriving
/// them would call rowDecoded.hasNulls() once per column, and that scans and
/// normalises the ROW's null bitmap -- it measured +14% on the column-major
/// benchmark. The caller resolved both once for the whole encode. They are
/// ordinary arguments rather than template parameters because the branch
/// itself is free: a caller holding them as constants folds it away, and one
/// holding them at runtime pays a predictable branch per column against
/// O(rows) work.
template <typename T>
SourceView<T> sourceViewFromRowChild(
    velox::DecodedVector& rowDecoded,
    velox::DecodedVector& childDecoded,
    vector_size_t rowsEnd,
    SourceArena& arena,
    bool parentDirect,
    bool parentHasNull) {
  return sourceViewFromRowChild<T>(
      childDecoded,
      wrapOf(rowDecoded, rowsEnd, parentDirect, parentHasNull, arena),
      rowsEnd,
      arena);
}

} // namespace facebook::a11::detail
