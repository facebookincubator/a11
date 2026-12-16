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

// Shared types and utility functions used across all encoder modules
// (DenseEncoder, JaggedEncoder, EmbeddingEncoder, FeatureGroupEncoder).
//
// This header defines:
//   - VectorRange / RowRanges / RowRangesView: lightweight structs for
//     addressing contiguous slices within Velox vectors.
//   - Type-mapping helpers (toScalarType, denseScalarType, denseNumFeatures).
//   - Range resolution helpers used by encoders to translate caller-provided
//     input ranges into the forms needed internally.
//   - collectPerFeatureRangesInto: the core iteration over MapVector entries
//     that partitions map elements by feature ID for multi-feature
//     (DICT / COMBINED) encodings.

#pragma once

#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>

#include <ATen/core/TensorBody.h>
#include <folly/container/F14Map.h>

#include "a11/Exceptions.h"
#include "a11/TensorBase.h"
#include "a11/encoder/Dispatch.h"
#include "a11/encoder/FeatureKeyIndex.h"
#include "a11/encoder/MetadataToString.h"
#include "a11/encoder/SourceView.h"
#include "a11/encoder/ValueTypePolicy.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/common/base/BitUtil.h"
#include "velox/type/CppToType.h"
#include "velox/type/Type.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::a11 {

/// The features a column emits, in output order, for COMBINED output, whose
/// tensor has one column per feature. Every entry is present: a missing
/// feature would leave a hole, so resolveFeatures() throws instead. DICT and
/// LIST tolerate a miss and use ResolvedFeatureIds.
struct ResolvedFeatures {
  std::vector<velox::column_index_t> childIndices;
};

/// The same, plus the int64 key of each feature, for DictTensor<int64_t>.
/// A nullopt entry is a declared id with no matching child: a dict just omits
/// it, so this is the one resolve that tolerates a miss.
struct ResolvedFeatureIds {
  std::vector<std::optional<velox::column_index_t>> childIndices;
  std::vector<int64_t> featureIds;
};

/// The same, plus each feature's name, for KeyedJaggedTensor. Names come from
/// the children, so a missing feature has no key and cannot be represented.
struct ResolvedFeatureNames {
  std::vector<velox::column_index_t> childIndices;
  std::vector<std::string> names;
};

/// Which features a column emits, in output order, plus how to recognise them
/// on the input. Built once per encode() call and threaded to every encoder,
/// so any path that can select features can also resolve them against the
/// input it was handed.
class FeatureSelection {
 public:
  /// True when the column projects an explicit ordered id list. False means
  /// "no projection": a ROW input then derives its features positionally from
  /// its children. An input with no children cannot, so resolveFeatures()
  /// requires the list there. A present-but-empty list means "emit nothing",
  /// which is not the same as absent, so callers must test hasIds() rather
  /// than ids().empty().
  bool hasIds() const {
    return ids_ != nullptr;
  }

  /// The projection. Only valid when hasIds().
  const std::vector<int64_t>& ids() const {
    return *ids_;
  }

  /// True when the column provides at least one descriptor-to-id mapping.
  /// An explicitly present empty map is equivalent to no mapping.
  bool hasNameMappings() const {
    return nameToId_ != nullptr && !nameToId_->empty();
  }

  /// Builds the selection for a column from its metadata. Takes the whole
  /// ColumnMetadata so callers cannot pair the ids of one column with the
  /// descriptor map of another.
  template <typename TColumn>
  static FeatureSelection fromColumn(const TColumn& column) {
    FeatureSelection selection;
    if (column.featureIds().has_value()) {
      selection.ids_ = &*column.featureIds();
    }
    if (column.featureNameToId().has_value()) {
      selection.nameToId_ = &*column.featureNameToId();
    }
    return selection;
  }

  /// Selects `ids`, with no descriptor map, for features listed outside a
  /// column's featureIds, such as a feature group's elements. Borrows `ids`,
  /// which must outlive the selection.
  static FeatureSelection fromIds(const std::vector<int64_t>& ids) {
    FeatureSelection selection;
    selection.ids_ = &ids;
    return selection;
  }

  /// Looks up `name` in the descriptor->id map, returning nullopt when the map
  /// is empty or lacks the name so the caller can apply its own fallback
  /// (positional index for dense, integer parse for jagged).
  std::optional<int64_t> lookupChildId(const std::string& name) const {
    if (nameToId_ == nullptr) {
      return std::nullopt;
    }
    if (auto it = nameToId_->find(name); it != nameToId_->end()) {
      return it->second;
    }
    return std::nullopt;
  }

  /// Resolves a ROW child name to its feature id, preferring the descriptor->id
  /// map and falling back to parsing the name as an integer. Returns nullopt
  /// when the name is neither, which means the child cannot be addressed by id
  /// -- not that the input is malformed, since a column may carry children no
  /// projection asks for.
  std::optional<int64_t> tryResolveChildId(const std::string& name) const;

  /// The same, for callers that require every child to be addressable by id
  /// and so treat an unresolvable name as malformed input. Throws, naming the
  /// offending child.
  int64_t resolveChildId(
      const std::string& name,
      velox::column_index_t childIdx) const;

  /// The same, for callers that number a child by its position `childIdx`
  /// when its name is neither, as the legacy converter numbers
  /// descriptor-named children.
  int64_t resolveChildIdOrPosition(
      const std::string& name,
      velox::column_index_t childIdx) const;

  /// Resolves this column's features, in output order. A ROW input resolves
  /// against its children: positionally without `ids`, else matching each id
  /// against the ids its children resolve to. Any other input has no children,
  /// so the declared ids are the features and childIndices is the output
  /// ordinal, which requires hasIds(). The two differ only in what the output
  /// is keyed by, which also decides whether a miss is tolerated -- see each
  /// result type.
  ResolvedFeatures resolveFeatures(const velox::Type& type) const;
  /// `rejectNonFeatureChildren`: with a non-empty `ids`, a ROW child whose
  /// name resolves to no feature id throws rather than being unselectable.
  ResolvedFeatureIds resolveFeatureIds(
      const velox::Type& type,
      bool rejectNonFeatureChildren = false) const;

  /// Names come from the children, so a name-keyed output cannot be built
  /// without a ROW; taking a RowType makes that a compile-time fact.
  ResolvedFeatureNames resolveFeatureNames(const velox::RowType& rowType) const;

 private:
  /// Both borrowed from the ColumnMetadata this selection was built from,
  /// which must outlive it -- the same contract as a string_view. Copying
  /// them cost an allocation (ids) and up to several hundred string-keyed
  /// inserts (nameToId) on every encode() call.
  const std::vector<int64_t>* ids_ = nullptr;
  const folly::F14FastMap<std::string, int64_t>* nameToId_ = nullptr;
};

} // namespace facebook::a11

namespace facebook::a11::detail {

using velox::column_index_t;
using velox::vector_size_t;

/// Maps a Velox primitive TypeKind to the corresponding PyTorch ScalarType, or
/// nullopt for a kind no tensor holds (VARCHAR, VARBINARY, TIMESTAMP, complex
/// types, etc.).
///
/// Supported mappings:
///   BOOLEAN  -> at::kBool
///   TINYINT  -> at::kChar
///   SMALLINT -> at::kShort
///   INTEGER  -> at::kInt
///   BIGINT   -> at::kLong
///   REAL     -> at::kFloat
///   DOUBLE   -> at::kDouble
inline std::optional<at::ScalarType> tryToScalarType(velox::TypeKind kind) {
  switch (kind) {
    case velox::TypeKind::BOOLEAN:
      return at::kBool;
    case velox::TypeKind::TINYINT:
      return at::kChar;
    case velox::TypeKind::SMALLINT:
      return at::kShort;
    case velox::TypeKind::INTEGER:
      return at::kInt;
    case velox::TypeKind::BIGINT:
      return at::kLong;
    case velox::TypeKind::REAL:
      return at::kFloat;
    case velox::TypeKind::DOUBLE:
      return at::kDouble;
    default:
      return std::nullopt;
  }
}

/// tryToScalarType(), failing with A11_FAIL for a kind no tensor holds.
inline at::ScalarType toScalarType(velox::TypeKind kind) {
  const auto scalarType = tryToScalarType(kind);
  if (!scalarType.has_value()) {
    A11_FAIL(
        "Unsupported Velox TypeKind for tensor conversion: {}",
        static_cast<int>(kind));
  }
  return *scalarType;
}

/// The PyTorch ScalarType of a declared value type.
inline at::ScalarType toScalarType(encoder::TensorDtype dtype) {
  const auto scalarType = tryToScalarType(encoder::toVeloxTypeKind(dtype));
  if (!scalarType.has_value()) {
    A11_FAIL("Unsupported TensorDtype {}", static_cast<int>(dtype));
  }
  return *scalarType;
}

/// The dtype a dense leaf writes input values of `input` in: its declared
/// `valueType` (DenseFeatureMetadata.valueType) when the conversion is listed
/// in `kAllowedScalarConversions`, nullopt when disallowed, else `input`.
inline std::optional<at::ScalarType> tryLeafValueType(
    std::optional<encoder::TensorDtype> valueType,
    at::ScalarType input) {
  if (!valueType.has_value()) {
    return input;
  }
  const auto target = toScalarType(*valueType);
  return detail::isAllowedScalarConversion(input, target)
      ? std::optional{target}
      : std::nullopt;
}

/// The dtype of a dense leaf's empty placeholder for a feature missing from
/// its input: its declared `valueType` (DenseFeatureMetadata.valueType), which
/// converts no values, else `inferred`, the type its siblings give it.
inline at::ScalarType missingLeafValueType(
    std::optional<encoder::TensorDtype> valueType,
    at::ScalarType inferred) {
  return valueType.has_value() ? toScalarType(*valueType) : inferred;
}

/// The dtype a dense leaf writes input values of `input` in: its declared
/// `valueType` (DenseFeatureMetadata.valueType), checking that the conversion
/// is allowed, else `input`.
inline at::ScalarType leafValueType(
    std::optional<encoder::TensorDtype> valueType,
    at::ScalarType input) {
  if (!valueType.has_value()) {
    return input;
  }
  const auto target = toScalarType(*valueType);
  detail::checkAllowedScalarConversion(input, target, "valueType");
  return target;
}

/// Overload taking a Velox TypeKind for the input elements.
inline at::ScalarType leafValueType(
    std::optional<encoder::TensorDtype> valueType,
    velox::TypeKind input) {
  return leafValueType(valueType, toScalarType(input));
}

/// Rejects a declared `valueType` on a dense leaf whose encoder does not
/// convert values, so declarations are never silently ignored.
inline void checkNoValueType(
    const encoder::DenseFeatureMetadata& dense,
    std::string_view context) {
  A11_CHECK(
      !dense.valueType().has_value(),
      "valueType={} is not supported on {}",
      ::facebook::a11::toString(*dense.valueType()),
      context);
}

/// Whether `kind` can hold feature ids: INTEGER or BIGINT, the kinds of a MAP
/// of features' keys, a weighted feature's keys and a bitmask's values.
inline bool isIdKind(velox::TypeKind kind) {
  return kind == velox::TypeKind::INTEGER || kind == velox::TypeKind::BIGINT;
}

/// Non-owning view addressing which source positions belong to each output
/// batch row, in one of two forms selected by whether `outputRowIds` is
/// present. The owning counterpart is `RowRanges` (below), which converts to
/// this view implicitly. `numRows` is the output-row count in both forms.
///
/// EXPLICIT-ROW form (`outputRowIds` has a value): each range's output row is
/// given explicitly by `outputRowIds`, parallel to `ranges` — `outputRowIds[i]`
/// is the output batch row that `ranges[i]` belongs to. `outputRowIds` is
/// sorted ascending (entries are produced in output-row order); an output row
/// with no entry is simply absent from `outputRowIds` (a gap), and a grouped
/// row (e.g. duplicate map keys) has several consecutive entries sharing the
/// same `outputRowIds` value. An entirely empty feature has a present-but-empty
/// `outputRowIds` and a non-zero `numRows` (all rows empty). This is O(entries)
/// to build and carry — one row id per range, not one slot per output row. In
/// this form each range is a single container position: its `.size` is 1 and is
/// not read (only `.offset` is used).
///
/// IMPLICIT-ROW form (`outputRowIds` is nullopt): each range's output row is
/// implied by position rather than stored — the ranges are scanned in order and
/// every container position they cover takes the next output row (output row i
/// is container position i), with no gaps and no grouping; `numRows` equals the
/// total position count across `ranges`. This is the dense fast path (arrays,
/// feature group inner) and carries zero per-row overhead — the coalesced
/// `ranges` the outer build already produced are consumed directly (a range may
/// span several positions), without exploding them into one entry per output
/// row.
///
/// The presence of `outputRowIds` (not `outputRowIds->empty()`) discriminates
/// the two forms, so an empty explicit-row feature — present-but-empty
/// `outputRowIds` — is not mistaken for the implicit-row form. Construct via
/// the `implicitOutputRows()` / `explicitOutputRows()` factories rather than
/// the aggregate initializer, so the intended form is explicit and `numRows`
/// stays consistent with `ranges` in the implicit-row form.
struct RowRangesView {
  std::span<const VectorRange> ranges;
  std::optional<std::span<const vector_size_t>> outputRowIds;
  vector_size_t numRows{0};

  /// Implicit-row form: every covered container position takes the next output
  /// row (output row i is container position i), `outputRowIds` is absent, and
  /// `numRows` is the total position count across `ranges`.
  static RowRangesView implicitOutputRows(std::span<const VectorRange> ranges) {
    vector_size_t numRows = 0;
    for (const auto& range : ranges) {
      numRows += range.size;
    }
    return RowRangesView{ranges, std::nullopt, numRows};
  }

  /// Explicit-row form: `outputRowIds` (parallel to `ranges`) gives each
  /// range's output row, across `numRows` output rows.
  static RowRangesView explicitOutputRows(
      std::span<const VectorRange> ranges,
      std::span<const vector_size_t> outputRowIds,
      vector_size_t numRows) {
    A11_CHECK_EQ(outputRowIds.size(), ranges.size());
    A11_CHECK(
        ranges.empty() || numRows > 0,
        "explicit-row RowRangesView with entries must have numRows > 0");
    return RowRangesView{ranges, outputRowIds, numRows};
  }

  /// Returns the `outputRowIds` span, checking this really is the explicit-row
  /// form. For consumers that only accept explicit-row input (e.g. the dedup
  /// paths); the offset builder instead discriminates on the form and reads
  /// `outputRowIds` directly under that guard.
  std::span<const vector_size_t> explicitOutputRowIds() const {
    A11_CHECK(
        outputRowIds.has_value(),
        "RowRangesView must be the explicit-row form (outputRowIds present) here");
    return *outputRowIds;
  }

  /// Checks that each output row holds at most one entry: explicit-row entries
  /// are single positions whose row ids ascend strictly and stay below
  /// `numRows`. Implicit rows always do. For consumers that write one value per
  /// row, where grouped rows have no meaning.
  void checkOneEntryPerRow() const {
    if (!outputRowIds.has_value()) {
      return;
    }
    for (size_t entry = 0; entry < outputRowIds->size(); ++entry) {
      A11_CHECK_EQ(
          ranges[entry].size, 1, "An explicit-row entry is a single position");
      if (entry > 0) {
        A11_CHECK_LT(
            (*outputRowIds)[entry - 1],
            (*outputRowIds)[entry],
            "Each output row holds at most one entry");
      }
    }
    if (!outputRowIds->empty()) {
      A11_CHECK_LT(
          outputRowIds->back(), numRows, "Row ids reach past the output");
    }
  }
};

/// Owning row-addressing storage — the owner half of the view/owner pair.
/// Producers (e.g. collectPerFeatureRangesInto) fill `ranges`, the parallel
/// `outputRowIds`, and the output-row count `numRows` in place (reusing the
/// storage across batches), then pass it wherever a `RowRangesView` is
/// expected; the implicit conversion below hands over a non-owning view. Always
/// the explicit-row form (the implicit-row form is a view built inline via
/// `RowRangesView::implicitOutputRows`).
struct RowRanges {
  std::vector<VectorRange> ranges;
  std::vector<vector_size_t> outputRowIds;
  vector_size_t numRows{0};

  /// Empties both parallel buffers, retaining capacity so a reused owner
  /// refills without reallocating. Leaves `numRows` untouched.
  void clear() {
    ranges.clear();
    outputRowIds.clear();
  }

  /// Reserves capacity for `n` entries in both parallel buffers.
  void reserve(vector_size_t n) {
    ranges.reserve(n);
    outputRowIds.reserve(n);
  }

  /// Resets to an empty explicit-row owner spanning `numRows` output rows,
  /// ready to be refilled with up to `numRows` entries. Retains buffer
  /// capacity, so a reused owner (e.g. thread-local scratch) refills without
  /// reallocating.
  void reset(vector_size_t numOutputRows) {
    clear();
    numRows = numOutputRows;
    reserve(numOutputRows);
  }

  /// Appends one entry: `range` (a single container position) mapped to output
  /// row `rowId`. Keeps `ranges` and `outputRowIds` parallel.
  void push_back(vector_size_t rowId, VectorRange range) {
    ranges.push_back(range);
    outputRowIds.push_back(rowId);
  }

  // NOLINTNEXTLINE(google-explicit-constructor): an explicit-row view of this
  // owner is a natural, cheap widening (like vector -> span); callers pass an
  // owning RowRanges directly where a RowRangesView is expected.
  /* implicit */ operator RowRangesView() const {
    return RowRangesView::explicitOutputRows(ranges, outputRowIds, numRows);
  }
};

/// Invokes fn(outputRow, srcIdx) for every present output row addressed by
/// `rows`, skipping rows whose entry is null. `srcIdx` is the decode-resolved
/// base index, not the raw container position, so callers must not resolve it
/// again.
///
/// This is the single traversal over RowRangesView: the embedding populate
/// kernels, the embedding sizing pass, and the jagged KJT paths all use it.
/// Nothing here assumes the vector is a ROW child or holds arrays -- it needs
/// only the vector whose positions `rows` addresses.
///
/// Note nulls can be dropped in two places. Callers that build their ranges
/// with collectRowRangesInto have already excluded null rows as gaps, so for
/// them kHasNulls only covers a second, inner level of nullness; callers that
/// pass raw ranges rely on the check below. Both are supported, but the
/// distinction matters when reading a call site: a `false` here does not always
/// mean the data is null-free.
///
/// @param rows     Which source positions map to which output rows.
/// @param decoded  DecodedVector whose positions `rows` addresses.
/// @param fn       Callable invoked as fn(int64_t outputRow,
///                 vector_size_t srcIdx).
template <bool kIdentityMapping, bool kHasNulls, typename Fn>
void forEachPresentRow(
    const RowRangesView& rows,
    const velox::DecodedVector& decoded,
    Fn&& fn) {
  if (rows.outputRowIds.has_value()) {
    // Explicit-row form: outputRowIds[k] names the output row that ranges[k]
    // belongs to, so the two are walked in lockstep. Each range is a single
    // container position -- its .size is 1 and is never read. Output rows
    // missing from outputRowIds are empty rows, and are simply never visited.
    const auto& outputRowIds = *rows.outputRowIds;
    for (size_t k = 0; k < rows.ranges.size(); ++k) {
      const auto pos = rows.ranges[k].offset;
      if constexpr (kHasNulls) {
        if (decoded.isNullAt(pos)) {
          continue;
        }
      }
      if constexpr (kIdentityMapping) {
        fn(static_cast<int64_t>(outputRowIds[k]), pos);
      } else {
        fn(static_cast<int64_t>(outputRowIds[k]), decoded.index(pos));
      }
    }
  } else {
    // Implicit-row form: there are no outputRowIds, so the output row is
    // implied by position -- every container position the ranges cover takes
    // the next output row, in order, with no gaps and no grouping. Unlike
    // above, a range may span several positions, so this walks within each one.
    int64_t outputRow = 0;
    for (const auto& range : rows.ranges) {
      const auto end = range.offset + range.size;
      for (vector_size_t pos = range.offset; pos < end; ++pos, ++outputRow) {
        if constexpr (kHasNulls) {
          if (decoded.isNullAt(pos)) {
            continue;
          }
        }
        if constexpr (kIdentityMapping) {
          fn(outputRow, pos);
        } else {
          fn(outputRow, decoded.index(pos));
        }
      }
    }
  }
}

/// Fills `out` (explicit-row) with the identity per-row mapping over `ranges`,
/// laid end to end: the input rows they cover take consecutive output rows,
/// each owning its decoded base position, with null input rows left as gaps
/// (absent from outputRowIds, i.e. empty rows). Reuses `out`'s capacity across
/// calls, so hoisted/per-feature scratch refills without reallocating. Used
/// wherever input rows map 1:1 to output rows; prefer collectOutputRows, which
/// skips the per-row entries when the mapping is trivial, unless the consumer
/// needs the explicit form.
inline void collectRowRangesInto(
    RowRanges& out,
    const velox::DecodedVector& decoded,
    std::span<const VectorRange> ranges) {
  vector_size_t numRows = 0;
  for (const auto& range : ranges) {
    numRows += range.size;
  }
  out.reset(numRows);

  vector_size_t outputRow = 0;
  for (const auto& range : ranges) {
    for (vector_size_t i = 0; i < range.size; ++i, ++outputRow) {
      const auto inputRow = range.offset + i;
      if (decoded.isNullAt(inputRow)) {
        continue;
      }
      out.push_back(outputRow, {decoded.index(inputRow), 1});
    }
  }
}

inline void collectRowRangesInto(
    RowRanges& out,
    const velox::DecodedVector& decoded,
    VectorRange range) {
  collectRowRangesInto(out, decoded, std::span<const VectorRange>{&range, 1});
}

/// The rows `ranges` covers, one output row per input row, addressed as cheaply
/// as `decoded` allows. Identity-mapped and null-free, its positions already
/// are base positions, so the result is an implicit view over `ranges` itself,
/// with no per-row entries. Otherwise the explicit rows collectRowRangesInto
/// fills into `storage`, with null rows as gaps. The view borrows `ranges` or
/// `storage`, whichever it addresses, so both must outlive it.
inline RowRangesView collectOutputRows(
    RowRanges& storage,
    velox::DecodedVector& decoded,
    std::span<const VectorRange> ranges) {
  if (decoded.isIdentityMapping() && !decoded.hasNulls()) {
    return RowRangesView::implicitOutputRows(ranges);
  }
  collectRowRangesInto(storage, decoded, ranges);
  return storage;
}

/// Resolves an optional span of ranges into a concrete span.
///
/// When `ranges` is nullopt (meaning "encode the whole vector"),
/// `defaultRange` is populated with {0, size} and a span pointing to it is
/// returned. When `ranges` has a value it is returned as-is, including when
/// empty (which means "no rows to encode").
///
/// @param ranges       Caller-provided ranges, or nullopt for "all rows".
/// @param defaultRange Scratch storage; must outlive the returned span.
/// @param size         Total vector size (used only when ranges is nullopt).
/// @return             A non-owning span of VectorRange entries.
inline std::span<const VectorRange> resolveRanges(
    std::optional<std::span<const VectorRange>> ranges,
    VectorRange& defaultRange,
    vector_size_t size) {
  if (ranges.has_value()) {
    return *ranges;
  }
  defaultRange = {0, size};
  return {&defaultRange, 1};
}

/// Returns the total number of batch rows covered by the given input ranges.
///
/// When `inputRanges` is nullopt (meaning "all rows"), returns `vectorSize`.
/// Otherwise sums up the size of each VectorRange entry.
inline vector_size_t totalBatchRows(
    std::optional<std::span<const VectorRange>> inputRanges,
    vector_size_t vectorSize) {
  if (!inputRanges.has_value()) {
    return vectorSize;
  }
  vector_size_t total = 0;
  for (const auto& r : *inputRanges) {
    total += r.size;
  }
  return total;
}

/// The number of entries the non-null maps of `ranges` hold.
template <bool kIdentityMapping>
int64_t countMapEntries(
    const velox::DecodedVector& decoded,
    std::span<const VectorRange> ranges) {
  const auto* rawSizes =
      decoded.base()->asChecked<velox::MapVector>()->rawSizes();
  int64_t entries = 0;
  for (const auto& range : ranges) {
    decoded.forEachNotNull(
        range.offset, range.offset + range.size, [&](vector_size_t row) {
          entries += rawSizes[kIdentityMapping ? row : decoded.index(row)];
        });
  }
  return entries;
}

/// Iterates a MapVector and partitions its entries by feature ID, filling the
/// caller-provided `perFeatureRanges` buffer.
///
/// This is the core building block for multi-feature MAP-based encoders
/// (DICT dense, DICT jagged, DICT weighted-jagged, feature group). It scans
/// the map's key/value pairs across all batch rows and partitions them into
/// per-feature explicit-row RowRanges (owning).
///
/// `perFeatureRanges` is an out-parameter so callers can reuse its storage
/// across batches: it is grown to `numFeatures` if needed and each feature's
/// `ranges`/`outputRowIds` are cleared (retaining capacity) then refilled.
/// Callers in a hot loop should hold it in thread-local storage so the
/// per-feature buffers are allocated once and reused, not reallocated per
/// batch. Reused buffers are retained at the batch high-water mark and never
/// shrink — acceptable for a batch encoder, but worth knowing for long-lived
/// threads. Only the first `numFeatures` elements are meaningful on return.
///
/// @tparam TKey             Map key C++ type (int32_t or int64_t).
/// @tparam kIdentityMapping Compile-time flag: true when the DecodedVector
///                          is identity-mapped (no dictionary/constant
///                          wrapping), enabling direct index access.
///
/// @param decoded          DecodedVector wrapping the input MapVector.
/// @param featureIdToIdx   Maps each known feature ID to its position in the
///                         output vector.
/// @param numFeatures      Number of features (== featureIdToIdx.size()).
/// @param inputRanges      Optional row ranges to encode. nullopt encodes all.
/// @param perFeatureRanges Out-param; element [i] is filled with the
///                         RowRanges for the i-th feature: its `ranges`
///                         point into the MapVector's value vector and its
///                         parallel `outputRowIds` give each range's output
///                         batch row. Unknown feature IDs and null keys/values
///                         are silently skipped; output rows with no entry are
///                         absent from outputRowIds, and duplicate keys for one
///                         feature/row produce consecutive entries with the
///                         same rowId.
/// @param rejectRepeatedKeys Throws on a key repeated within one map instead,
///                         for callers that allow one entry per feature and
///                         row (dense EMBEDDING).
///
/// Single-pass and O(entries): each matching entry appends one range + one
/// rowId, in output-row order (so outputRowIds is sorted).
///
/// This form reads the keys and values through decodes the caller holds, with
/// their hasNulls() answers, so a caller reading several slices of one input
/// decodes and scans them once; the form below does both on every call. The
/// answers are definitive rather than mayHaveNulls(): the per-entry loop runs
/// once per map entry, and a flagged-but-clean buffer would make it test a bit
/// for every one.
template <typename TKey, bool kIdentityMapping>
void collectPerFeatureRangesInto(
    const velox::DecodedVector& decoded,
    const velox::DecodedVector& decodedKeys,
    bool keysHaveNulls,
    const velox::DecodedVector& decodedValues,
    bool valuesHaveNulls,
    const FeatureKeyIndex& featureIdToIdx,
    int64_t numFeatures,
    std::optional<std::span<const VectorRange>> inputRanges,
    std::vector<RowRanges>& perFeatureRanges,
    bool rejectRepeatedKeys = false) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();

  const auto* mapOff = mapVector->rawOffsets();
  const auto* mapSz = mapVector->rawSizes();

  VectorRange defaultRange{};
  auto effectiveRanges =
      resolveRanges(inputRanges, defaultRange, decoded.size());

  vector_size_t totalRows = 0;
  for (const auto& range : effectiveRanges) {
    totalRows += range.size;
  }

  // Reset the caller's per-feature buffers for this batch. When the caller
  // reuses the same storage across batches, reset() retains capacity, so the
  // per-feature range/rowId vectors are never reallocated after warmup.
  if (static_cast<int64_t>(perFeatureRanges.size()) < numFeatures) {
    perFeatureRanges.resize(numFeatures);
  }
  for (int64_t f = 0; f < numFeatures; ++f) {
    perFeatureRanges[f].reset(totalRows);
  }

  // Whether find() tests the filter, from how many keys the maps carry.
  featureIdToIdx.chooseLookup(
      countMapEntries<kIdentityMapping>(decoded, effectiveRanges), totalRows);

  // outRow is 0-based so downstream builders index output rows 0..totalRows-1
  // even when the input range has a non-zero offset. Entries are appended in
  // outRow order, so each feature's outputRowIds is naturally sorted ascending.
  vector_size_t outRow = 0;
  for (const auto& range : effectiveRanges) {
    for (vector_size_t row = range.offset; row < range.offset + range.size;
         ++row, ++outRow) {
      if (decoded.isNullAt(row)) {
        continue;
      }
      vector_size_t baseRow;
      if constexpr (kIdentityMapping) {
        baseRow = row;
      } else {
        baseRow = decoded.index(row);
      }
      auto start = mapOff[baseRow];
      auto end = start + mapSz[baseRow];
      for (auto j = start; j < end; ++j) {
        if (keysHaveNulls && decodedKeys.isNullAt(j)) {
          continue;
        }
        if (valuesHaveNulls && decodedValues.isNullAt(j)) {
          continue;
        }
        auto featureId = static_cast<int64_t>(decodedKeys.valueAt<TKey>(j));
        const auto* featureIdx = featureIdToIdx.find(featureId);
        if (featureIdx == nullptr) {
          continue;
        }
        auto& rows = perFeatureRanges[*featureIdx];
        if (rejectRepeatedKeys) {
          A11_CHECK(
              rows.outputRowIds.empty() || rows.outputRowIds.back() != outRow,
              "MAP column has key {} more than once in row {}",
              featureId,
              outRow);
        }
        rows.push_back(outRow, {static_cast<vector_size_t>(j), 1});
      }
    }
  }
}

/// The same, decoding the map's keys and values for this call.
template <typename TKey, bool kIdentityMapping>
void collectPerFeatureRangesInto(
    const velox::DecodedVector& decoded,
    const FeatureKeyIndex& featureIdToIdx,
    int64_t numFeatures,
    std::optional<std::span<const VectorRange>> inputRanges,
    std::vector<RowRanges>& perFeatureRanges,
    bool rejectRepeatedKeys = false) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  velox::DecodedVector decodedKeys(*mapVector->mapKeys());
  velox::DecodedVector decodedValues(*mapVector->mapValues());
  collectPerFeatureRangesInto<TKey, kIdentityMapping>(
      decoded,
      decodedKeys,
      decodedKeys.hasNulls(),
      decodedValues,
      decodedValues.hasNulls(),
      featureIdToIdx,
      numFeatures,
      inputRanges,
      perFeatureRanges,
      rejectRepeatedKeys);
}

/// Convenience overload that dispatches kIdentityMapping at runtime, reading
/// the keys and values through the caller's decodes.
template <typename TKey>
void collectPerFeatureRangesInto(
    const velox::DecodedVector& decoded,
    const velox::DecodedVector& decodedKeys,
    bool keysHaveNulls,
    const velox::DecodedVector& decodedValues,
    bool valuesHaveNulls,
    const FeatureKeyIndex& featureIdToIdx,
    int64_t numFeatures,
    std::optional<std::span<const VectorRange>> inputRanges,
    std::vector<RowRanges>& perFeatureRanges,
    bool rejectRepeatedKeys = false) {
  if (decoded.isIdentityMapping()) {
    collectPerFeatureRangesInto<TKey, true>(
        decoded,
        decodedKeys,
        keysHaveNulls,
        decodedValues,
        valuesHaveNulls,
        featureIdToIdx,
        numFeatures,
        inputRanges,
        perFeatureRanges,
        rejectRepeatedKeys);
  } else {
    collectPerFeatureRangesInto<TKey, false>(
        decoded,
        decodedKeys,
        keysHaveNulls,
        decodedValues,
        valuesHaveNulls,
        featureIdToIdx,
        numFeatures,
        inputRanges,
        perFeatureRanges,
        rejectRepeatedKeys);
  }
}

/// Convenience overload that dispatches kIdentityMapping at runtime.
template <typename TKey>
void collectPerFeatureRangesInto(
    const velox::DecodedVector& decoded,
    const FeatureKeyIndex& featureIdToIdx,
    int64_t numFeatures,
    std::optional<std::span<const VectorRange>> inputRanges,
    std::vector<RowRanges>& perFeatureRanges,
    bool rejectRepeatedKeys = false) {
  if (decoded.isIdentityMapping()) {
    collectPerFeatureRangesInto<TKey, true>(
        decoded,
        featureIdToIdx,
        numFeatures,
        inputRanges,
        perFeatureRanges,
        rejectRepeatedKeys);
  } else {
    collectPerFeatureRangesInto<TKey, false>(
        decoded,
        featureIdToIdx,
        numFeatures,
        inputRanges,
        perFeatureRanges,
        rejectRepeatedKeys);
  }
}

/// Parses a ROW child name as an integer feature ID. Used only when
/// explicit featureIds are set in metadata and the encoder needs to map
/// requested IDs to ROW children by name.
///
/// Fails with A11_CHECK if the name is empty or not a valid integer.
/// When featureIds is absent, resolveFeatures uses positional indices
/// instead and this function is not called.
///
/// @param name     The ROW child name to parse.
/// @param childIdx The child's positional index (used in error messages).
/// @return         The parsed feature ID.
int64_t parseChildNameAsFeatureId(
    const std::string& name,
    column_index_t childIdx);

/// Resolves the PyTorch ScalarType for a Velox type in dense encoding context.
///
/// - ROW: returns toScalarType(firstChild->kind()). All ROW children are
///   expected to have the same primitive type.
/// - MAP: returns toScalarType(valueType->kind()).
/// - Primitive: returns toScalarType(type->kind()) directly.
///
/// Fails if the ROW has no children.
inline at::ScalarType denseScalarType(const velox::TypePtr& type) {
  switch (type->kind()) {
    case velox::TypeKind::ROW: {
      const auto& rowType = type->asRow();
      A11_CHECK(rowType.size() > 0, "ROW type has no children");
      return toScalarType(rowType.childAt(0)->kind());
    }
    case velox::TypeKind::MAP:
      return toScalarType(type->childAt(1)->kind());
    default:
      return toScalarType(type->kind());
  }
}

/// Returns the number of output features (non-batch dimension size) for
/// dense encoding of the given Velox type and metadata.
///
/// - Primitive types: always 1.
/// - ROW without featureIds: number of ROW children.
/// - ROW with featureIds: featureIds.size().
/// - MAP: featureIds.size() (featureIds required for MAP).
///
/// This determines the F dimension in [N, F] or [F, N] output tensors.
int64_t denseNumFeatures(
    const velox::TypePtr& type,
    const FeatureSelection& featureIds);

/// Unwraps the single entry from a DictTensor, validating that it contains
/// exactly one feature.
///
/// Used by SINGLE-format encoders that delegate to DICT internally and then
/// extract the sole result. Fails with A11_CHECK if the dict does not
/// contain exactly one entry.
///
/// @param dict    A DictTensor<int64_t> with exactly one entry.
/// @param context Human-readable label for error messages (e.g. "Dense SINGLE
/// MAP").
/// @return        The TensorPtr value from the single dict entry.
TensorPtr unwrapSingleFeature(const TensorPtr& dict, const char* context);

// ---- Primitive vector → tensor copy helpers ---------------------------------
//
// These helpers copy primitive values from a DecodedVector into tensors.
// They are the shared building blocks used by encodeDensePrimitive,
// encodeDensePrimitiveInto, and jagged value encoding.
//
// Three layers:
//   1. flattenDecodedVectorInto: writes into a caller-provided buffer.
//   2. flattenDecodedVector: allocates a tensor and calls (1).
//   3. patchNulls: zeros data and optionally sets mask=false at null positions.
//
// A null predicate (IsNullAt) controls which elements are copied. The
// NeverNull tag type means "copy everything" and enables bulk-memcpy fast
// paths at compile time. Any other callable skips elements where the
// predicate returns true, producing a tightly-packed output.

/// Tag type for flattenDecodedVector: indicates no elements are null,
/// enabling bulk memcpy fast paths via `if constexpr`.
struct NeverNull {
  constexpr bool operator()(vector_size_t) const {
    return false;
  }
};

// Out-of-line remainder of flattenDecodedVectorInto (defined further below):
// bit-packed bools, dictionary gathers, and non-identity mappings. Declared
// here so the inlinable wrapper can tail-call it.
template <typename IsNullAt>
int64_t flattenDecodedVectorIntoSlow(
    char* dst,
    int64_t elemSize,
    std::span<const VectorRange> ranges,
    const IsNullAt& isNullAt,
    velox::DecodedVector& decoded);

/// Copies elements from a decoded primitive vector into a destination buffer,
/// skipping elements where isNullAt(index) returns true.
///
/// This is the core copy routine. It handles:
///   - Boolean unpacking (Velox stores bools as bit-packed).
///   - Identity-mapping bulk memcpy fast path (when IsNullAt is NeverNull).
///   - Dictionary-encoded per-element copy through index mapping.
///
/// When IsNullAt is NeverNull, all elements are copied (including null
/// positions, which will contain whatever value the underlying vector has).
/// The caller should follow up with patchNulls() to zero null positions.
///
/// When a real null predicate is provided, null elements are omitted and
/// the output is tightly packed.
///
/// Only the bulk-memcpy shape lives here; every other shape tail-calls
/// flattenDecodedVectorIntoSlow. The split is deliberate: this path is a few
/// instructions, so force-inlining it lets a caller's per-row loop hoist the
/// source pointer and the mapping checks out of the loop, while keeping the
/// bulky remainder out of the caller's instruction footprint.
///
/// Note it does NOT consult hasNulls() here. Identity mapping means
/// index(i) == i, so there are no out-of-range dictionary indices to clamp,
/// and hasNulls() both scans and MUTATES the decoded view -- calling it would
/// defeat the hoisting this split exists to enable.
///
/// @tparam IsNullAt  Callable with signature bool(vector_size_t), or
///                   NeverNull for the no-nulls fast path.
/// @param dst        Destination buffer (must have enough space).
/// @param elemSize   Size of each element in bytes.
/// @param ranges     Ranges within the decoded vector to copy.
/// @param isNullAt   Null predicate for each element index.
/// @param decoded    The decoded input vector (any primitive TypeKind).
/// @return The number of elements written to the destination buffer.
template <typename IsNullAt>
__attribute__((always_inline)) inline int64_t flattenDecodedVectorInto(
    char* dst,
    int64_t elemSize,
    std::span<const VectorRange> ranges,
    const IsNullAt& isNullAt,
    velox::DecodedVector& decoded) {
  if constexpr (std::is_same_v<IsNullAt, NeverNull>) {
    if (decoded.isIdentityMapping() &&
        decoded.base()->typeKind() != velox::TypeKind::BOOLEAN) {
      const auto* src = decoded.data<char>();
      int64_t out = 0;
      for (const auto& range : ranges) {
        // A zero-row reservation hands us a null dst, and memcpy is declared
        // nonnull even for a zero byte count -- so copying nothing is UB
        // rather than a no-op. Skip instead of widening the guard to a null
        // check, which would also mask a null dst with rows to write.
        if (range.size == 0) {
          continue;
        }
        std::memcpy(
            dst + out * elemSize,
            src + static_cast<int64_t>(range.offset) * elemSize,
            static_cast<size_t>(range.size) * elemSize);
        out += range.size;
      }
      return out;
    }
  }
  return flattenDecodedVectorIntoSlow(dst, elemSize, ranges, isNullAt, decoded);
}

/// Single-run form: copies ONE range, which is what most callers want and what
/// the byte-moving kernels are defined in terms of (see BufferPopulate.h --
/// "each kernel moves one run; multi-run wrappers belong with the callers").
///
/// The span form below is kept for callers holding coalesced ranges, because
/// it hoists the decode-shape lookups -- base size, hasNulls(), identity
/// mapping -- across every range in the span. Calling this per range instead
/// repeats them per range, and hasNulls() both scans and mutates. That
/// hoisting stops mattering once the source arrives as a resolved SourceView,
/// at which point the span form has no reason to exist.
template <typename IsNullAt>
__attribute__((always_inline)) inline int64_t flattenDecodedVectorInto(
    char* dst,
    int64_t elemSize,
    VectorRange range,
    const IsNullAt& isNullAt,
    velox::DecodedVector& decoded) {
  return flattenDecodedVectorInto(
      dst, elemSize, {&range, 1}, isNullAt, decoded);
}

// See the declaration above. Kept noinline on purpose: this body is what makes
// the full routine too big to inline, and the whole point of the split is that
// callers inline only the memcpy shape.
template <typename IsNullAt>
__attribute__((noinline)) int64_t flattenDecodedVectorIntoSlow(
    char* dst,
    int64_t elemSize,
    std::span<const VectorRange> ranges,
    const IsNullAt& isNullAt,
    velox::DecodedVector& decoded) {
  constexpr bool kNeverNull = std::is_same_v<IsNullAt, NeverNull>;

  // Velox leaves a dictionary's indices at null positions undefined, so null
  // rows may carry out-of-range indices that the NeverNull path still gathers
  // (patchNulls discards the values afterward). Clamp looked-up indices to stay
  // in bounds.
  const auto baseSize = decoded.base()->size();
  const bool clampIndices = decoded.hasNulls();

  // Booleans are bit-packed in Velox and need special unpacking.
  if (decoded.base()->typeKind() == velox::TypeKind::BOOLEAN) {
    auto* boolDst = reinterpret_cast<bool*>(dst);
    auto unpackBools = [&]<bool kClamp>() -> vector_size_t {
      vector_size_t out = 0;
      for (const auto& range : ranges) {
        const auto end = range.offset + range.size;
        for (vector_size_t i = range.offset; i < end; ++i) {
          if (!isNullAt(i)) {
            if constexpr (kClamp) {
              boolDst[out++] = decoded.index(i) < baseSize
                  ? decoded.valueAt<bool>(i)
                  : false;
            } else {
              boolDst[out++] = decoded.valueAt<bool>(i);
            }
          }
        }
      }
      return out;
    };
    return clampIndices ? unpackBools.template operator()<true>()
                        : unpackBools.template operator()<false>();
  }

  auto* src = static_cast<const char*>(decoded.base()->valuesAsVoid());

  // No bulk-memcpy path here: kNeverNull + identity mapping is exactly what the
  // inlined wrapper already handled, and bools returned above, so that shape
  // cannot reach this point.

  // General path: gather elements, skipping nulls. Type-dispatch on element
  // width so each element is a typed load/store instead of a per-element
  // std::memcpy call (the dominant cost on dictionary-encoded / null-handled
  // jagged data, where the bulk-memcpy fast path above does not apply). The
  // identity-vs-dictionary index lookup is hoisted out of the inner loop.
  const bool identity = decoded.isIdentityMapping();
  // kClamp is dispatched at runtime from clampIndices so the no-null case
  // compiles to a plain typedSrc[index] load with no per-element bounds check.
  auto gather = [&]<typename T, bool kClamp>() -> vector_size_t {
    const auto* typedSrc = reinterpret_cast<const T*>(src);
    auto* typedDst = reinterpret_cast<T*>(dst);
    vector_size_t out = 0;
    if (identity) {
      for (const auto& range : ranges) {
        const auto end = range.offset + range.size;
        for (vector_size_t i = range.offset; i < end; ++i) {
          if constexpr (!kNeverNull) {
            if (isNullAt(i)) {
              continue;
            }
          }
          typedDst[out++] = typedSrc[i];
        }
      }
    } else {
      for (const auto& range : ranges) {
        const auto end = range.offset + range.size;
        for (vector_size_t i = range.offset; i < end; ++i) {
          if constexpr (!kNeverNull) {
            if (isNullAt(i)) {
              continue;
            }
          }
          const auto index = decoded.index(i);
          if constexpr (kClamp) {
            typedDst[out++] = typedSrc[index < baseSize ? index : 0];
          } else {
            typedDst[out++] = typedSrc[index];
          }
        }
      }
    }
    return out;
  };

  // Dispatch on element byte width: the copy is type-agnostic, so keying on the
  // four fixed widths (rather than each scalar TypeKind) yields the same typed
  // load/store with fewer template instantiations / smaller binary. The
  // identity-vs-dictionary index lookup is hoisted out of the inner loop above.
  // The clampIndices branch fixes kClamp at compile time so the no-null gather
  // carries no per-element bounds check; nullopt = uncommon width, which falls
  // through to the per-element memcpy below.
  auto gatherByWidth = [&]<bool kClamp>() -> std::optional<vector_size_t> {
    switch (elemSize) {
      case 1:
        return gather.template operator()<uint8_t, kClamp>();
      case 2:
        return gather.template operator()<uint16_t, kClamp>();
      case 4:
        return gather.template operator()<uint32_t, kClamp>();
      case 8:
        return gather.template operator()<uint64_t, kClamp>();
      default:
        return std::nullopt;
    }
  };
  if (auto out = clampIndices ? gatherByWidth.template operator()<true>()
                              : gatherByWidth.template operator()<false>()) {
    return *out;
  }

  // Fallback for uncommon element widths: per-element memcpy.
  vector_size_t outIdx = 0;
  for (const auto& range : ranges) {
    for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
      if (!isNullAt(i)) {
        const auto srcIndex = decoded.index(i);
        const auto safeIndex =
            (!clampIndices || srcIndex < baseSize) ? srcIndex : 0;
        std::memcpy(
            dst + outIdx * elemSize, src + safeIndex * elemSize, elemSize);
        ++outIdx;
      }
    }
  }
  return outIdx;
}

/// Allocates a tensor and copies elements from a decoded primitive vector,
/// skipping elements where isNullAt(index) returns true.
///
/// This is a thin wrapper around flattenDecodedVectorInto that handles
/// tensor allocation. See flattenDecodedVectorInto for copy semantics.
///
/// @tparam IsNullAt  Callable with signature bool(vector_size_t), or
///                   NeverNull for the no-nulls fast path.
/// @param shape      Output tensor shape.
/// @param ranges     Ranges within the decoded vector to copy.
/// @param isNullAt   Null predicate for each element index.
/// @param decoded    The decoded input vector (any primitive TypeKind).
/// @return           A newly allocated tensor with the copied values.
template <typename IsNullAt>
at::Tensor flattenDecodedVector(
    const std::vector<int64_t>& shape,
    std::span<const VectorRange> ranges,
    IsNullAt isNullAt,
    velox::DecodedVector& decoded) {
  auto scalarType = toScalarType(decoded.base()->typeKind());
  auto tensor = at::empty(shape, at::TensorOptions().dtype(scalarType));

  if (tensor.numel() == 0) {
    return tensor;
  }

  flattenDecodedVectorInto(
      static_cast<char*>(tensor.data_ptr()),
      tensor.element_size(),
      ranges,
      isNullAt,
      decoded);

  return tensor;
}

/// Convenience overload: copies all elements (no null skipping).
inline at::Tensor flattenDecodedVector(
    const std::vector<int64_t>& shape,
    std::span<const VectorRange> ranges,
    velox::DecodedVector& decoded) {
  return flattenDecodedVector(shape, ranges, NeverNull{}, decoded);
}

/// Zeros data and optionally clears mask at null positions.
///
/// Initializes the mask to all-true (if provided), then iterates the ranges
/// and for each null position: zeros the data element and sets mask to false.
///
/// This is the shared null-patching logic used by both encodeDensePrimitive
/// (self-allocating path) and encodeDensePrimitiveInto (write-into path).
///
/// @param data      Pointer to the data buffer.
/// @param elemSize  Size of each element in bytes.
/// @param mask      Optional mask buffer, or nullptr if no mask is needed.
/// @param count     Total number of elements (used only for mask init).
/// @param decoded   The decoded vector (used for null checks).
/// @param ranges    Ranges within the decoded vector.
inline void patchNulls(
    char* data,
    int64_t elemSize,
    bool* mask,
    int64_t count,
    const velox::DecodedVector& decoded,
    std::span<const VectorRange> ranges) {
  if (mask) {
    std::memset(mask, 1, count);
  }
  if (!decoded.mayHaveNulls()) {
    return;
  }
  // Visit only the null positions (word-granular for flat/identity, so the
  // flagged-but-clean production shape costs a bitmap scan with no per-element
  // work). Values are already correct from the flatten and the mask starts
  // all-ones, so each null just zeros its element and clears its mask bit.
  vector_size_t outBase = 0;
  for (const auto& range : ranges) {
    decoded.forEachNull(
        range.offset, range.offset + range.size, [&](vector_size_t i) {
          const auto outIdx = outBase + (i - range.offset);
          std::memset(data + outIdx * elemSize, 0, elemSize);
          if (mask) {
            mask[outIdx] = false;
          }
        });
    outBase += range.size;
  }
}

/// Checks that `tensor` holds one feature's values in the shape `config`
/// declares: the jagged nesting depth, and at the leaf whether the values carry
/// weights or a validity mask. Throws describing the first disagreement.
///
/// This is the check for an encoder that builds its own output -- an OPAQUE
/// payload driving the sinks directly. The framework's own paths produce the
/// declared shape by construction.
///
/// Scope is one feature, not a column. A column's outputFormat container (DICT
/// / LIST), its COMBINED fusion and its dedup wrappers all sit above this and
/// are built by the framework from the metadata, so they cannot disagree with
/// it. Pass one feature's tensor, not a whole column's output.
void validateFeatureFormat(
    const TensorPtr& tensor,
    const encoder::FeatureValueEncoding& config);

/// Whether `jagged` deduplicates the ids of any feature.
inline bool deduplicatesIds(const encoder::JaggedFeatureMetadata& jagged) {
  const auto& ids = jagged.deduplicateFeatureIds();
  return ids.has_value() && !ids->empty();
}

} // namespace facebook::a11::detail
