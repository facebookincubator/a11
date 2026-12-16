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

// Jagged encoding: converts ARRAY and MAP Velox vectors into JaggedTensor,
// DenseWeightedTensor, and DictTensor outputs.
//
// Jagged encoding produces JaggedTensor(values, offsets) where:
//   - `offsets` is an int64 [N] tensor of cumulative start positions.
//   - `values` is a DenseMaskedTensor, DenseTensor, or
//   DenseWeightedTensor
//     containing the flattened elements from all batch rows.
//
// Three jagged feature types are supported:
//   - FLAT: variable-length arrays of primitives.
//   - FLAT_WEIGHTED: key-weight pairs from MAP<K, V>.
//   - EVENT: nested arrays (ARRAY<ARRAY<T>>) producing nested JaggedTensors.
//
// For multi-feature inputs (MAP<int, ARRAY<T>>, ROW<ARRAY<T>...>), the
// output is a DictTensor<int64_t> with one JaggedTensor per feature.

#pragma once

#include <span>
#include <utility>

#include <folly/Function.h>

#include "a11/JaggedTensor.h"
#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/SourceArena.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11 {
struct JaggedFeatureSink;
} // namespace facebook::a11

namespace facebook::a11::detail {

class ArrayInputStream;
class MapFeatureBinding;
class RowFeatureBinding;

/// Intermediate result from encodeJaggedOffsetsInto: the offset tensor, the
/// element ranges within the array's elements vector, and the total
/// element count across all batch rows.
struct JaggedArrayInfo {
  /// Cumulative offsets tensor, shape [totalBatchRows], dtype int64.
  /// offsets[i] is the starting position in the flattened values tensor
  /// for batch row i. The total number of elements is stored separately
  /// in `totalElements`.
  at::Tensor offsets;

  /// Ranges into the ArrayVector's elements vector, one per non-empty
  /// array entry encountered during offset computation. These are passed
  /// to encodeDensePrimitive to extract the actual element values.
  std::vector<VectorRange> ranges;

  /// Total number of elements across all batch rows (sum of array sizes).
  /// Determines the length of the values tensor that will be allocated.
  int64_t totalElements;
};

/// Reusable per-column scratch for the streaming jagged encode path, held by
/// the accumulator and threaded through encodeJaggedInto so the
/// coalesced-ranges vectors (and the feature group row-ranges) keep their heap
/// capacity across slices instead of reallocating each slice.  Each build
/// clear()s and refills its scratch, so results are byte-identical -- only the
/// storage is reused.
///
/// `outer` serves the leaf / weighted / map / row builds and, for a nested
/// (EVENT / jagged-inner feature group) column, the OUTER offsets; `inner`
/// serves the nested inner jagged array -- both are live simultaneously in the
/// nested path, so they must be distinct.  `rows` is the feature group ROW
/// per-feature row ranges.
struct JaggedEncodeScratch {
  JaggedArrayInfo outer;
  JaggedArrayInfo inner;
  RowRanges rows;
  /// Backing for the input streams the opaque path composes rather than
  /// borrows -- a ROW parent's mapping merged into a child, a constant, a
  /// bit-packed bool. Held here so a rebatching caller reuses the buffers
  /// across slices, the way `outer`/`inner` are, rather than reallocating per
  /// call. Rewound immediately before each composition rather than once per
  /// encode -- SourceArena grows until told otherwise -- so every SourceView
  /// built from it dies at the next composition, not at the end of the slice.
  SourceArena arena;
};

/// What the column declared its boundary buffers hold.  Read at every point
/// that builds a boundary buffer, so the buffer is written in the requested
/// representation once rather than converted afterwards.
inline JaggedRepr boundaryRepr(const encoder::JaggedFeatureMetadata& jagged) {
  return *jagged.boundaryRepr() == encoder::BoundaryRepr::LENGTHS
      ? JaggedRepr::Lengths
      : JaggedRepr::Offsets;
}

/// Wraps per-feature tensors, keyed by feature id, in `outputFormat` over
/// `batchSize` rows: a DictTensor, a ListTensor of the tensors in order, or the
/// one feature's tensor for SINGLE.
TensorPtr wrapEntries(
    std::vector<std::pair<int64_t, TensorPtr>> entries,
    encoder::FeatureOutputFormat outputFormat,
    int64_t batchSize);

/// Same, for a whole column: only a jagged encoding has boundaries to describe,
/// so any other encoding reports offsets.  Lets a feature group column read
/// each element's choice straight off the element's own ColumnMetadata.
inline JaggedRepr boundaryRepr(const encoder::ColumnMetadata& column) {
  const encoder::MetadataView view{column};
  return view.isJagged() ? boundaryRepr(view.asJagged()) : JaggedRepr::Offsets;
}

/// The type a flat KeyedJaggedTensor column writes its lengths, and WEIGHTED
/// ids, in, over the `childIndices` features of `rowType` -- see
/// JaggedFeatureMetadata.indexType. Decided from the column's type and never
/// its data, so every batch and rebatch fragment agrees. Throws when
/// indexType=SCHEMA and the features' ids differ in type.
at::ScalarType resolveKjtIndexType(
    const encoder::JaggedFeatureMetadata& jagged,
    const velox::RowType& rowType,
    const std::vector<velox::column_index_t>& childIndices);

/// Builds jagged boundary information from an array-like (ArrayVector or MAP)
/// DecodedVector, writing `out.offsets` in the representation `repr` names
/// (cumulative offsets or per-row lengths), plus the coalesced element ranges
/// and total element count, into `out` (reusing its `.ranges` buffer across
/// calls to avoid a per-feature allocation).  The caller tags the JaggedTensor
/// it builds with the same `repr`.
///
/// Counts every element (NO_MASK/ADD_MASK semantics). The output batch-row
/// count comes from `rows.numRows` (the total position count for the
/// implicit-row form, or the stored row count for the explicit-row form), so no
/// separate totalBatchRows is needed.
///
/// Explicit instantiations for true/false are provided in JaggedEncoder.cpp.
template <bool kIdentityMapping>
void encodeJaggedOffsetsInto(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    JaggedArrayInfo& out,
    JaggedRepr repr);

/// Builds count-all boundaries directly into the caller-owned `offsetsDst`
/// buffer (`rows.numRows` int64 slots) instead of allocating `out.offsets`:
/// cumulative offsets REBASED by `base` (offset[row] = cumulative + base), or
/// per-row lengths, which are position-independent and ignore `base`.  Fills
/// `out.ranges` + `out.totalElements` for the value gather. Identity-dispatched
/// internally.  Exported entry for the nested outer-offsets streaming path
/// (the feature group ROW column) that writes outer boundaries straight into a
/// sink.
void encodeJaggedOffsetsIntoBuffer(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    int64_t* offsetsDst,
    int64_t base,
    JaggedArrayInfo& out,
    JaggedRepr repr);

/// Encodes an ARRAY<T> vector as a JaggedTensor.
///
/// Combines offset computation (via encodeJaggedOffsetsInto) with element
/// extraction (via encodeDensePrimitive) into a JaggedTensor(values, offsets).
///
/// Null handling (from metadata.valueEncoding()->dense()->nullHandling()):
///   - ADD_MASK: values = DenseMaskedTensor(data, mask). Null array elements
///   get
///     data=0, mask=false. Array-level nulls contribute 0 elements.
///   - NO_MASK: values = DenseTensor(data). Null elements get data=0.
///   - SKIP: values = DenseTensor(data). Null elements are omitted
///     entirely (offsets account for the reduced count).
///
/// Output rows are addressed via `rows` (RowRangesView): the implicit-row form
/// (`outputRowIds` absent) consumes coalesced ranges directly, while the
/// explicit-row form (`outputRowIds` present, parallel to ranges) expresses
/// empty and grouped output rows. `decodedElems` is passed by non-const ref
/// because hasNulls() may drop its internal nulls buffer if no nulls are found.
/// Caller provides a `JaggedArrayInfo& scratch` whose `.ranges` buffer is
/// reused across per-feature calls.
///
/// The boundary representation comes from `metadata`: the builder stamps the
/// column's choice onto every level of a nested chain, so each level answers
/// for itself.
///
/// Explicit instantiations for true/false are provided in JaggedEncoder.cpp.
template <bool kIdentityMapping>
TensorPtr encodeJaggedArray(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const RowRangesView& rows,
    velox::DecodedVector& decodedElems,
    JaggedArrayInfo& scratch);

/// Runs `emit` against a one-shot sink holding `repr` and returns the
/// JaggedTensor it builds.  Lets encode() paths outside JaggedEncoder.cpp (the
/// feature group ROW path) build their per-feature output through the same
/// one-shot sink encode()'s jagged path uses, instead of duplicating the
/// tensor-assembly logic.  `emit` drives the sink through the same
/// reserveOffsets/commit sequence the streaming path uses (plus
/// commitNestedRows + nestedInner for a nested column).
TensorPtr encodeThroughOneShotSink(
    folly::FunctionRef<void(JaggedFeatureSink&)> emit,
    JaggedRepr repr);

/// Multi-feature counterpart of encodeThroughOneShotSink. It creates one
/// one-shot sink per feature ID, lets the caller drive all sinks while sharing
/// feature-group-row selection state, and returns the completed tensors in
/// feature order.
std::vector<std::pair<int64_t, TensorPtr>> encodeThroughOneShotSinks(
    std::span<const int64_t> featureIds,
    std::span<const JaggedRepr> representations,
    folly::FunctionRef<void(std::span<JaggedFeatureSink*>)> emit);

/// Streams one ARRAY<T> jagged feature into `sink` (the shared offset+flatten
/// core), dispatching the identity-mapping template internally.  Exported entry
/// point for callers outside JaggedEncoder.cpp (the feature group streaming
/// path) that flatten a nested column's inner jagged array straight into a
/// sink, skipping the intermediate values tensor encodeJaggedArray would
/// allocate. Produces byte-for-byte the same values, weights, mask, and offsets
/// as encodeJaggedArray.
void encodeJaggedArrayInto(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const RowRangesView& rows,
    velox::DecodedVector& decodedElems,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink);

/// Streams `range` of a nested ARRAY<ARRAY<T>> EVENT SINGLE column into `sink`
/// as a nested JaggedTensor(JaggedTensor), through `outer`, the column's input
/// stream: the outer arrays' offsets, then the inner arrays (its elements read
/// as arrays) through the nested inner sink.
void encodeJaggedEventArrayInto(
    ArrayInputStream& outer,
    const encoder::JaggedFeatureMetadata& jagged,
    VectorRange range,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch);

/// The same at `outerRows` of the outer arrays, such as a feature group
/// child's rows through its ROW's mapping and nulls.
void encodeJaggedEventArrayInto(
    ArrayInputStream& outer,
    const encoder::JaggedFeatureMetadata& jagged,
    const RowRangesView& outerRows,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch);

/// Streams one weighted jagged feature into `sink`: the arrays `arrays` reads
/// at `rows`, a MAP's keys as values and its values as their weights, skipping
/// an entry whose key or weight is null. Only for a stream with weights
/// (ArrayInputStream::hasWeights()).
void encodeJaggedWeightedInto(
    ArrayInputStream& arrays,
    const RowRangesView& rows,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink);

/// Top-level jagged encoding entry point. Dispatches by valueEncoding type:
///
///   Dense valueEncoding (flat — single level of offsets):
///     SCALAR:   ArrayVector<T> or MAP<int, ARRAY<T>> → JaggedTensor(Dense*)
///     WEIGHTED: MAP<K, V> or MAP<int, MAP<K, V>> →
///     JaggedTensor(DenseWeightedTensor)
///
///   Jagged valueEncoding (nested — two levels of offsets):
///     ArrayVector<ARRAY<T>> → JaggedTensor(JaggedTensor(Dense*))
///     ROW<ARRAY<ARRAY<T>>...> → KeyedJaggedTensor (COMBINED)
///
/// `FeatureSelection`'s borrowed name map (ColumnMetadata.featureNameToId) maps
/// descriptor-named ROW children to feature ids; an empty map means "no map"
/// (integer-named children), where child names are parsed as integers as
/// before.
TensorPtr encodeJagged(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range);

/// Encodes the values one jagged level holds: the `elements` positions `rows`
/// addresses, per `valueEncoding` (dense or jagged), one output row per row of
/// `rows`. Rows with no entry come out empty: zero, and masked out when the
/// encoding adds a mask.
TensorPtr encodeInnerValues(
    const velox::VectorPtr& elements,
    const encoder::FeatureValueEncoding& valueEncoding,
    const RowRangesView& rows);

/// An EVENT feature of EMBEDDING items over `events`, an ARRAY<ARRAY<T>>: the
/// `rows` it addresses, each row's events, and each event's inner array one
/// embedding row of `leaf`, as JaggedTensor(Dense[events, D]) of `repr`
/// boundaries. The EMBEDDING leaf absorbs the events' level, as
/// validateFeatureFormat() and the multi-feature EVENT path have it.
TensorPtr encodeEventEmbeddings(
    const velox::VectorPtr& events,
    const encoder::DenseFeatureMetadata& leaf,
    JaggedRepr repr,
    const RowRangesView& rows);

/// Checks that `jagged`, a column encoding to a KeyedJaggedTensor, declares
/// LENGTHS: a KeyedJaggedTensor holds lengths only, so it cannot give a column
/// the OFFSETS it asks for.
void checkKeyedJaggedLengths(const encoder::JaggedFeatureMetadata& jagged);

/// True when a jagged column can stream feature by feature: it has a value
/// encoding, no deduplicated features, and is not COMBINED.
bool streamsPerFeature(
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat);

/// Streaming counterpart of encodeJagged for the FLAT / FLAT_WEIGHTED paths:
/// writes each feature's values, weights, mask, and offsets directly into
/// `sinks` (one per output feature) instead of allocating tensors.  See
/// TensorEncoder.h's encodeJaggedInto() for the supported-shape contract and
/// the false-return fallback semantics.
bool encodeJaggedInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch);

/// Streams `range` of a FLAT column's current input into `sinks` through its
/// `binding`, one sink per bound feature, in the order the binding lists them
/// (the DictTensor/ListTensor key order): a ROW of ARRAY features, or a
/// MAP<int, ARRAY<T>>.
void encodeJaggedFlatInto(
    RowFeatureBinding& binding,
    const encoder::JaggedFeatureMetadata& metadata,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch);
void encodeJaggedFlatInto(
    MapFeatureBinding& binding,
    const encoder::JaggedFeatureMetadata& metadata,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch);

/// Streams feature `f` of `range` into `sink`, as encodeJaggedFlatInto() does
/// for each feature in turn. The caller has begun the slice on `binding`
/// (beginSlice(range)). Exported for the rebatcher's KeyedJaggedTensor column,
/// which writes a batch's features one at a time.
void encodeJaggedFlatFeatureInto(
    RowFeatureBinding& binding,
    const encoder::JaggedFeatureMetadata& metadata,
    VectorRange range,
    size_t f,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch);

/// Streams feature `f` of an EVENT COMBINED slice, whose events `binding`'s
/// features read, into `sink`, as a jagged level of lengths over the slice's
/// `numCandidates` slots, its rows' candidate `counts`
/// (countEventCandidates()): an event's items in its slot, none in a slot past
/// the feature's own events. `inner` is the column's inner jagged level under
/// SKIP null handling, as encode() writes the items. The caller has begun the
/// slice on `binding`.
void encodeJaggedEventCandidatesInto(
    RowFeatureBinding& binding,
    const encoder::JaggedFeatureMetadata& inner,
    std::span<const int64_t> counts,
    int64_t numCandidates,
    size_t f,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch);

/// Streams an OPAQUE column's payloads into `sinks`, one per feature of
/// `featureIds`, running the encoder registered for `columnType`. `payloads`
/// is the whole column, unsliced; the batch's rows are `range`. Exported for
/// the rebatcher's OPAQUE column, which builds the payloads' view once per
/// input.
void emitOpaqueInto(
    const velox::Type& columnType,
    const SourceView<std::shared_ptr<void>>& payloads,
    const encoder::JaggedFeatureMetadata& metadata,
    std::span<const int64_t> featureIds,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks);

/// Streams one ROW child holding a single feature as an OPAQUE payload into
/// `sink`, running the encoder registered for the child's custom type.
///
/// The child is named after its feature like any other, so the caller resolves
/// it the same way and hands the payload just that one feature. The ROW's own
/// mapping and nulls are composed into the stream the payload reads, so it
/// addresses rows positionally without knowing a parent exists. `arena` backs
/// that composition and is rewound on entry.
///
/// Exported for the feature group path, whose ROW children may be OPAQUE.
void emitOpaqueFeatureInto(
    velox::DecodedVector& decodedRow,
    velox::DecodedVector& decodedChild,
    const encoder::JaggedFeatureMetadata& metadata,
    int64_t featureId,
    VectorRange range,
    SourceArena& arena,
    JaggedFeatureSink& sink);

} // namespace facebook::a11::detail
