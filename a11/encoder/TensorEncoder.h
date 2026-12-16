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
#include <optional>
#include <span>

#include <ATen/core/TensorBody.h>

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"

namespace facebook::a11::detail {
struct JaggedEncodeScratch;
} // namespace facebook::a11::detail

namespace facebook::a11 {
// Only the representation is named here, so declare it rather than pulling in
// JaggedTensor.h; see its definition there.
enum class JaggedRepr : uint8_t;
} // namespace facebook::a11

namespace facebook::a11 {

/// Encodes a Velox vector into the a11 tensor representation.
///
/// Dispatches on Velox vector type and ColumnMetadata. If metadata
/// is null, defaults are applied based on the input vector type.
/// See TensorEncoderMetadata.thrift for configuration options.
///
/// N = batch size, F = len(featureIds), C = num RowVector children.
/// Row-major shapes shown; isColumnMajor transposes (e.g. [F, N]).
///
/// DENSE
///   Output: DenseMaskedTensor() if nullHandling=ADD_MASK, else
///           DenseTensor(). Nulls always zeroed in data.
///           Missing featureIds get data=0, mask=false.
///
///   outputFormat controls output grouping:
///
///   SINGLE (one feature -> flat tensor):
///     FlatVector<T>        -> [N]
///     RowVector (1 child)  -> [N]  (delegates to COMBINED + squeeze)
///     MapVector (1 key)    -> [N]  (delegates to DICT + unwrap)
///
///   COMBINED (multiple features -> packed tensor):
///     FlatVector<T>        -> [N]
///     RowVector            -> [N, F] or [N, C]
///     MapVector<int, T>    -> [N, F]  (featureIds required)
///       With featureIds: child names parsed as integers and
///       matched by key (like MAP). Without: all children
///       included positionally ([N, C]).
///
///   DICT (multiple features -> per-feature dict):
///     RowVector            -> DictTensor<int64_t> of [N] tensors
///       (featureIds optional; without: positional keying)
///     MapVector<int, T>    -> DictTensor<int64_t> of [N] tensors
///       (featureIds required)
///
/// DENSE (featureType=EMBEDDING)
///   Input: ROW<ARRAY<T>...> — each child is a variable-length array.
///   Output: DictTensor<int64_t> of [N, D] DenseTensors (DICT format),
///           or a single [N, D] DenseTensor (SINGLE format).
///   D = max array length per child. Short arrays are zero-padded.
///   Null rows produce all-zero rows.
///   Input: ARRAY<T> (outputFormat=SINGLE) — the column is one feature.
///   Output: a single [N, D] DenseTensor, padded as above.
///
/// JAGGED / FLAT
///   ArrayVector<T>:
///     ADD_MASK -> JaggedTensor(DenseMaskedTensor)
///     NO_MASK  -> JaggedTensor(DenseTensor)
///     SKIP     -> JaggedTensor(DenseTensor), dropped
///   MapVector<int, Array<T>>  (outputFormat=DICT):
///     DictTensor -> JaggedTensor(...) per feature.
///     featureIds required. Null handling as above.
///   ROW<ARRAY<T>...>  (outputFormat=DICT or LIST):
///     DictTensor/ListTensor -> JaggedTensor(...) per feature. With featureIds,
///     child names are parsed as integers and selected/reordered by ID;
///     requested IDs missing from the ROW produce empty JaggedTensors.
///   MapVector<int, Array<T>>  (outputFormat=SINGLE):
///     Encodes via DICT path, unwraps single feature entry.
///     Exactly 1 featureId required. Output: JaggedTensor(...).
///   ROW<ARRAY<T>...>  (outputFormat=SINGLE):
///     Encodes via DICT path, unwraps single feature entry.
///     Exactly 1 featureId or 1 ROW child required. Output: JaggedTensor(...).
///   ROW<ARRAY<T>...>  (outputFormat=COMBINED):
///     nullHandling decides the shape, since only one of the two can express
///     a ragged row without padding it:
///       ADD_MASK -> JaggedTensor(DenseMaskedTensor([N, F]))
///       NO_MASK  -> JaggedTensor(DenseTensor([N, F]))
///       SKIP     -> KeyedJaggedTensor, keyed by child name
///     For the padded (non-SKIP) forms, N = total elements across all rows,
///     F = number of ROW children. Per row, elements = max array length
///     across children (shorter arrays zero-padded). Null rows contribute 0
///     elements. Offsets encode element boundaries per row.
///     A ROW without children under SKIP gives a KeyedJaggedTensor without
///     keys whose lengths, of shape [0, N], keep the N rows.
///   OPAQUE:
///     A first-class input type whose payload is itself a container: the
///     registered a11 opaque encoder (see OpaqueEncoderRegistry) expands one
///     column into per-feature tensors, wrapped into the requested format
///     (DICT -> DictTensor, LIST -> ListTensor, SINGLE -> the lone feature).
///     featureIds is required: it is the output order the encoder writes into,
///     like the MAP path. COMBINED is rejected -- a KeyedJaggedTensor's
///     feature-major values buffer cannot be laid out without every feature's
///     total up front, which a fused streaming encoder never has.
///     Nested-jagged encodings are supported for DICT, LIST, and SINGLE
///     output; nested-jagged COMBINED remains unsupported.
///
/// JAGGED / FLAT_WEIGHTED  (SKIP required)
///   MapVector<K, V>  (outputFormat=SINGLE):
///     JaggedTensor(DenseWeightedTensor)
///   MapVector<int, Map<K, V>>  (outputFormat=SINGLE):
///     Encodes via DICT path, unwraps single feature entry.
///     Exactly 1 featureId required.
///     Output: JaggedTensor(DenseWeightedTensor).
///   MapVector<int, Map<K, V>>  (outputFormat=DICT):
///     DictTensor -> JaggedTensor(DenseWeightedTensor)
///     featureIds required.
///   ROW<Map<K, V>...>  (outputFormat=DICT or LIST):
///     DictTensor/ListTensor -> JaggedTensor(DenseWeightedTensor) per feature.
///     With featureIds, child names are parsed as integers and
///     selected/reordered by ID; requested IDs missing from the ROW produce
///     empty JaggedTensors.
///   ROW<Map<K, V>...>  (outputFormat=SINGLE):
///     Encodes via DICT path, unwraps single feature entry.
///     Exactly 1 featureId or 1 ROW child required.
///     Output: JaggedTensor(DenseWeightedTensor).
///
///   If JaggedFeatureMetadata.deduplicateFeatureIds is set, matching
///   multi-feature entries are wrapped as DedupTensor(JaggedTensor(...));
///   indices map original batch rows to compacted unique jagged rows.
///
/// JAGGED / BITMASK  (valueEncoding=bitmask)
///   ROW<ARRAY<INTEGER|BIGINT>...>  (outputFormat=COMBINED, at most 31
///   children sharing feature 0's per-row lengths):
///     KeyedJaggedTensor keyed "presence_bitmask" -> DenseTensor(int32 [N]).
///     Bit f of each mask is set when child f's value there exceeds zero.
///
/// JAGGED / WEIGHTED_STRING  (valueEncoding = WeightedStringFeature())
///   MapVector<VARCHAR, V>  (outputFormat=SINGLE, no featureIds):
///     JaggedTensor(ListTensor({GenericNonTensor(string keys),
///     DenseTensor(V)}))
///   MapVector<INTEGER|BIGINT, Map<VARCHAR, V>>  (outputFormat=DICT, LIST, or
///   SINGLE):
///     DictTensor/ListTensor/single JaggedTensor of the above. featureIds
///     required. Repeated outer keys in a row concatenate entries in order.
///   ROW<Map<VARCHAR, V>...>  (outputFormat=DICT, LIST, or SINGLE):
///     DictTensor/ListTensor/single JaggedTensor of the above. Missing
///     featureIds produce empty JaggedTensors using the ROW's first weighted
///     string map child's weight type.
///   Null keys or null weights are skipped. COMBINED and deduplicateFeatureIds
///   are rejected.
///
/// JAGGED / EVENT
///   Array<Array<T>>:
///     ADD_MASK -> Jagged(Jagged(DenseMaskedTensor))
///     NO_MASK  -> Jagged(Jagged(DenseTensor))
///     SKIP     -> Jagged(Jagged(DenseTensor)), dropped
///   ROW<ARRAY<ARRAY<T>>...>  (outputFormat=COMBINED):
///     Jagged(KeyedJaggedTensor) -- the outer level is the event list, and the
///     features are fused beneath it. Unlike FLAT COMBINED, nullHandling does
///     not change this shape; it only decides the leaf inside the KJT.
///   ROW<ARRAY<MAP<K, V>>...> or ROW<ARRAY<ARRAY<ROW<K, V>>>...>
///   (outputFormat=COMBINED, featureType=WEIGHTED):
///     Jagged(KeyedJaggedTensor(DenseWeightedTensor)) -- each event's ids,
///     weighted by its values.
///
///   An inner dense encoding with featureType=EMBEDDING consumes the innermost
///   level rather than adding a tensor under it: its variable-length arrays
///   become the [N, D] second dimension. So jagged(jagged(EMBEDDING)) encodes
///   to Jagged(Dense) -- one level, not two -- while jagged(EMBEDDING) also
///   encodes to Jagged(Dense). A walk that counts declared levels will look
///   one level too deep here.
///
///   Any EMBEDDING leaf (top-level dense, flat or nested jagged, or feature
///   group element) may declare a valueType (DenseFeatureMetadata.valueType):
///   its [N, D] values are converted from the input type according to
///   kAllowedScalarConversions (e.g. REAL to FLOAT64). Non-converting leaves
///   (SCALAR, WEIGHTED, OPAQUE) reject valueType at leaf resolution.
///
/// JAGGED / GROUP
///   valueEncoding is a feature group: one level of offsets over the elements,
///   which the group encodes as its rows (for ROO, the candidates of each row).
///   ArrayVector<Row<...>>  (outputFormat=SINGLE):
///     JaggedTensor(DictTensor) -> one boundaries tensor [N] shared by every
///     feature, and a dict of per-element tensors whose batch size is the total
///     element count: Dense[E], Dense[E, D], Jagged(Dense), ... per element
///     metadata, as the ROW group encodes them. A null array contributes no
///     elements; a null element reads as absent in every feature.
///   Other output formats are not supported yet.
///
/// GROUP
///   Each element's metadata is its whole output value, outer level included:
///   Jagged(Jagged(...)) for an EVENT element, Jagged(Dense) for dense values
///   per event.
///   MapVector<int, Array<Array<T>>>:
///     DictTensor -> Jagged(Jagged(...)) per EVENT feature.
///   MapVector<int, Array<Map<int, T>>>:
///     DictTensor -> Jagged(Dense[events, F]) per dense feature.
///   RowVector<...>:
///     Child names parsed as integer feature IDs. Array<Array<T>> and
///     Array<Map<int, T>> children give the same output as the MAP path. Any
///     other child is encoded as its element's metadata describes, one row per
///     input row:
///       T with Dense -> Dense[N].
///       Array<T> with Dense EMBEDDING -> Dense[N, D].
///       Array<T> with Jagged(Dense) -> Jagged(Dense).
///     Only jagged elements are supported for MAP input, OPAQUE children and
///     features absent from the input.
///
/// GENERIC_NON_TENSOR
///   SINGLE format without featureIds:
///     FlatVector<VARCHAR> -> GenericNonTensor with one string IValue per row.
///     Null strings are preserved as None IValues.
///   SINGLE format with exactly one featureId:
///     A MAP or ROW input of the DICT format below -> that one feature's
///     GenericNonTensor values [N], unwrapped.
///   DICT and LIST formats (featureIds required):
///     MapVector<BIGINT|INTEGER, V> or RowVector<V...>, V a VARCHAR or an
///     ARRAY<VARCHAR> -> DictTensor<int64_t> (DICT) or ListTensor (LIST) of
///     per-feature GenericNonTensor values [N]. A VARCHAR value is a string
///     IValue; an ARRAY<VARCHAR> value is a List[Optional[str]], empty for an
///     empty array, with None for null strings. Missing map entries, null map
///     rows/keys/values, null ROW parents/children, and selected ROW children
///     absent from the input stay None. MAP duplicates use the last non-null
///     value (a later null is skipped). Feature order is metadata order; an
///     explicitly empty featureIds list emits an empty container whose root
///     batch size remains N.
///
/// PASSTHROUGH
///   SINGLE format with no selectors:
///     Boolean, integer, floating, VARCHAR, VARBINARY, ARRAY, primitive-key
///     MAP, and homogeneous integer-ID ROW schemas preserve one
///     legacy-compatible IValue per row in a schema-typed GenericNonTensor.
///     Top-level VARBINARY rows are typed Optional[Tensor], as the legacy
///     converter batches them, so a null row stays None.
///     Production metadata synthesis may retain an established concrete
///     encoder for selected shapes instead of choosing this explicit marker.
///
/// Encodes rows [inputOffset, inputOffset + inputLength) from the vector.
/// When inputOffset is 0 and inputLength equals vector->size(), the entire
/// vector is encoded (default).
/// When inputOffset and inputLength are provided, only that range of the
/// vector is encoded.  If inputLength is omitted, the entire vector from
/// inputOffset to the end is encoded.
TensorPtr encode(
    const velox::VectorPtr& vector,
    const encoder::ColumnMetadata* metadata = nullptr,
    velox::vector_size_t inputOffset = 0,
    std::optional<velox::vector_size_t> inputLength = std::nullopt);

/// Streaming sink for a single jagged feature (one output JaggedTensor slot).
///
/// encodeJaggedInto() writes a feature's flattened values, weights, mask, and
/// offsets directly into the sink's caller-owned buffers, skipping the
/// intermediate per-slice values tensor that encode() would allocate.  This
/// lets a rebatching caller flatten many input slices straight into the growing
/// buffers of the batch it is assembling.
///
/// Per feature, encodeJaggedInto() drives one sink in this exact order:
///   1. reserveOffsets(numRows, base) -> the offset builder writes numRows
///      REBASED cumulative offsets (0-based cumulative + base) straight into
///      the returned buffer,
///   2. reserveValues() (and reserveWeights()/reserveMask() when applicable),
///   3. the encoder writes the values/weights/mask into the returned pointers,
///   4. commit() with the number of values written, then
///   commitOffsets(numRows).
/// reserveOffsets() returns `base` = the running count each 0-based cumulative
/// offset is shifted by (matching JaggedTensor::cat's 1D semantics): a
/// streaming sink's running value count (leaf) or running inner-row count
/// (nested outer), captured before commit(); a one-shot sink returns base = 0.
/// Fusing the rebase into the offset pass avoids a scratch offsets tensor and a
/// second copy+rebase pass.
///
/// Contract: a later reserveWeights()/reserveMask() in the same feature must
/// not invalidate the pointer an earlier reserveValues() returned (the emit
/// cores write values before reserving the mask).  Sinks must therefore back
/// values, weights, and mask with independent storage.
struct JaggedFeatureSink {
  JaggedFeatureSink() = default;
  virtual ~JaggedFeatureSink() = default;
  JaggedFeatureSink(const JaggedFeatureSink&) = default;
  JaggedFeatureSink& operator=(const JaggedFeatureSink&) = default;
  JaggedFeatureSink(JaggedFeatureSink&&) = default;
  JaggedFeatureSink& operator=(JaggedFeatureSink&&) = default;

  /// Reserves space for `count` values of `dtype`, returning a writable pointer
  /// to the start of the reserved region.  Valid until the next commit().
  virtual char* reserveValues(int64_t count, at::ScalarType dtype) = 0;

  /// Reserves space for `count` weights of `dtype` (FLAT_WEIGHTED only).
  virtual char* reserveWeights(int64_t count, at::ScalarType dtype) = 0;

  /// The type a WEIGHTED encoding writes ids of `inputType` as: their own, or
  /// int64 for a sink that holds them wider, as a KeyedJaggedTensor does under
  /// indexType=INT64.
  [[nodiscard]] virtual at::ScalarType idType(at::ScalarType inputType) const {
    return inputType;
  }

  /// Reserves space for `count` mask entries (ADD_MASK only).
  virtual bool* reserveMask(int64_t count) = 0;

  /// Reserves `numRows` int64 offset slots and returns a writable pointer to
  /// them (valid until commitOffsets()).  Sets `outBase` to the running count
  /// the offset builder adds to each 0-based cumulative offset (the rebase): a
  /// streaming sink's running value count (leaf) / inner-row count (nested), a
  /// one-shot sink's 0.  The builder writes the rebased offsets directly here,
  /// fusing the rebase into the offset pass (no scratch offsets tensor + copy).
  virtual int64_t* reserveOffsets(int64_t numRows, int64_t& outBase) = 0;

  /// Commits `numValues` values (and matching weights/mask) written since the
  /// last commit, advancing the running value count.
  virtual void commit(int64_t numValues) = 0;

  /// Commits `numRows` offset rows reserved by reserveOffsets(), advancing the
  /// offset buffer.  Separate from commit(numValues); called after commit().
  virtual void commitOffsets(int64_t numRows) = 0;

  /// Commits boundaries whose producer has already verified that they are
  /// well-formed and cover `childCount` children. The default preserves the
  /// regular commit behavior; validating wrappers can consume the summary to
  /// avoid rescanning the boundary buffer.
  virtual void commitValidatedOffsets(int64_t numRows, int64_t /*childCount*/) {
    commitOffsets(numRows);
  }

  /// For a nested (jagged-of-jagged) column (EVENT / jagged-inner feature
  /// group): returns the sink for the inner jagged, or nullptr for a leaf sink.
  /// The caller writes the OUTER offsets via reserveOffsets()/commitOffsets()
  /// (rebased by the running inner-row count like any offsets), advances that
  /// count via commitNestedRows(numInnerRows), and drives the inner jagged's
  /// values/offsets through the returned inner sink.
  virtual JaggedFeatureSink* nestedInner() {
    return nullptr;
  }

  /// Advances a nested sink's running inner-row count by `numInnerRows` (the
  /// count that subsequent outer offsets are rebased onto).
  virtual void commitNestedRows(int64_t /*numInnerRows*/) {}

  /// The boundary representation this sink's column declared
  /// (JaggedFeatureMetadata::boundaryRepr): OFFSETS = cumulative starts,
  /// LENGTHS = per-row sizes.  A sink is built from its column's metadata and
  /// holds the value because it must also tag the JaggedTensor it produces with
  /// it; the offset builder reads it from here rather than re-deriving it.
  /// Lengths are position-independent, so no rebase applies when this is
  /// LENGTHS: the builder ignores `outBase`, and reserveOffsets() reports 0
  /// rather than a running count that nothing would consume.
  [[nodiscard]] virtual JaggedRepr boundaryRepr() const = 0;
};

/// Encodes a jagged or feature group Velox vector directly into caller-owned
/// sinks, one per output feature, instead of allocating a fresh tensor. `sinks`
/// must contain exactly one sink per output feature, in the same order encode()
/// would emit them (feature-id order for DICT/LIST, a single sink for
/// ARRAY/SINGLE).
///
/// Returns true when the input shape is supported and the sinks were written.
/// Returns false before writing any sink for shapes this fast path does not
/// handle — COMBINED output, deduplicated features, inner-dispatch ARRAY
/// values, MAP feature group input, and dense-inner or missing feature group
/// elements — so the caller can fall back to encode(). Once writing begins, the
/// operation either succeeds or throws. The supported shapes — ARRAY, MAP<int,
/// ARRAY>, MAP<K, V>, and MAP<int, MAP<K, V>> in DICT/LIST/SINGLE;
/// multi-feature ROW<ARRAY<T>> (FLAT) / ROW<MAP<K, V>> (WEIGHTED); the nested
/// EVENT SINGLE ARRAY<ARRAY<T>>; and the ROW EVENT (jagged-inner) GROUP
/// column, all streamed into nested sinks — produce byte-for-byte the same
/// values, weights, mask, and offsets as encode().
///
/// encode()'s own jagged path is implemented on top of this same core (via an
/// internal one-shot sink), so the two cannot diverge; see
/// encodeJaggedInto.
bool encodeJaggedInto(
    const velox::VectorPtr& vector,
    const encoder::ColumnMetadata* metadata,
    velox::vector_size_t inputOffset,
    velox::vector_size_t inputLength,
    std::span<JaggedFeatureSink*> sinks,
    detail::JaggedEncodeScratch& scratch);

} // namespace facebook::a11
