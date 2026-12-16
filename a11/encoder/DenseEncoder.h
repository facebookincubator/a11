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

// Dense encoding: converts primitive, ROW, and MAP Velox vectors into
// DenseMaskedTensor / DenseTensor / DictTensor outputs.
//
// This module handles all SCALAR dense encoding paths (COMBINED, SINGLE,
// DICT output formats). EMBEDDING dense encoding is in EmbeddingEncoder.h.
//
// There are two families of functions:
//   1. "encode" functions: allocate and return new tensors.
//   2. "Into" functions: write into caller-pre-allocated tensors, enabling
//      callers to batch multiple encode operations into a single output
//      tensor (used by encodeDenseInto()).

#pragma once

#include <optional>
#include <span>

#include <c10/util/SmallVector.h>

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/vector/BaseVector.h"

namespace facebook::a11::detail {

class MapFeatureBinding;
class RowFeatureBinding;

/// Encodes a decoded primitive (non-ROW, non-MAP) Velox vector into a
/// [rows.numRows] tensor.
///
/// Input: A DecodedVector wrapping any flat primitive vector (BOOLEAN through
/// DOUBLE). The vector may be dictionary/constant-encoded; DecodedVector
/// handles unwrapping transparently.
///
/// Rows: `rows` addresses one value per output row. In the explicit-row form
/// each value is written straight to its output row, and rows with no entry
/// come out zero, masked out under ADD_MASK. A row holds at most one value.
/// SKIP drops null values rather than leaving their rows empty, so it needs
/// every row present.
///
/// Null handling (controlled by `nullHandling`):
///   - ADD_MASK: returns DenseMaskedTensor(data, mask, 0).
///     Null positions are zeroed in data; mask is false at null positions.
///   - NO_MASK: returns DenseTensor(data, 0).
///     Null positions are zeroed in data.
///   - SKIP: rejected. Every value keeps its slot; compacting nulls away
///     changes jagged boundaries too, so it belongs to the jagged encoder.
///
/// @param nullHandling How to handle null elements.
/// @param decoded      The decoded input vector.
/// @param rows         Which positions of `decoded` to encode, and the output
///                     row each takes.
/// @param inputStream  Optional view reuse for a caller encoding several
///                     ranges of ONE decoded vector: the view is built over
///                     the whole vector on the first call and reused after.
///                     nullptr builds a view reaching only as far as the
///                     ranges.
/// @return             A DenseMaskedTensor or DenseTensor.
TensorPtr encodeDensePrimitive(
    encoder::NullHandling nullHandling,
    velox::DecodedVector& decoded,
    const RowRangesView& rows,
    InputStream* inputStream = nullptr);

/// Encodes a Velox vector using full DenseFeatureMetadata.
///
/// This is the "self-allocating" dense encoder: it calls
/// getDenseTensorLayout() to determine output shape and dtype, allocates
/// the output tensor(s), then delegates to encodeDenseInto() to populate
/// them.
///
/// Input: Any Velox vector supported by dense encoding:
///   - Primitive (FlatVector<T>) -> 1D [N] tensor
///   - RowVector<T, T, ...>     -> 2D [N, F] or [F, N] tensor
///   - MapVector<int, T>        -> 2D [N, F] or [F, N] tensor
///
/// Output: DenseMaskedTensor (if nullHandling=ADD_MASK) or DenseTensor.
/// Primitive and ROW inputs are populated at every position, so their
/// tensors are allocated uninitialized. MAP inputs skip missing keys and
/// null positions, so theirs are zero-initialized.
///
/// @param vector     Input Velox vector.
/// @param metadata   Dense feature metadata controlling format/layout.
/// @param inputRange Optional sub-range to encode. nullopt encodes all rows.
TensorPtr encodeDenseWithMetadata(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    std::optional<VectorRange> inputRange);

/// Top-level dense encoding entry point. Dispatches by featureType:
///   - SCALAR -> encodeDenseScalar (handles SINGLE/COMBINED/DICT formats)
///   - EMBEDDING -> encodeDenseEmbedding (in EmbeddingEncoder.h)
///
/// This is called by the public encode() function in TensorEncoder.h
/// when metadata indicates a dense column.
///
/// Input: Any Velox vector appropriate for the configured featureType.
/// Output: Depends on featureType and outputFormat; see TensorEncoder.h
///         doc comment for the full matrix.
TensorPtr encodeDense(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range);

/// Writes rows from a primitive vector into a pre-allocated 1D tensor.
///
/// Input: a primitive-typed vector (any TypeKind from BOOLEAN through DOUBLE),
/// possibly dictionary- or constant-wrapped.
///
/// The caller must pre-allocate `data` with the correct dtype and size.
/// Output row i of `rows` is written at position outOffset + i, so positions
/// [outOffset, outOffset + rows.numRows) are written, the same way
/// encodeDensePrimitive places them. Null positions are zeroed in `data`. If
/// `mask` is non-null, it is set to true for non-null positions and false for
/// null positions.
///
/// @param inputStream The input primitive vector's stream: its view is built
///                   on the first slice and reused by the input's later ones.
/// @param data       Pre-allocated output tensor (1D, correct dtype,
///                   contiguous; checked).
/// @param mask       Optional pre-allocated boolean mask tensor, or nullptr.
/// @param rows       Which input positions to write, and the output row each
///                   takes; see encodeDensePrimitive.
/// @param outOffset  Starting position in the output tensor.
void encodeDensePrimitiveInto(
    InputStream& inputStream,
    at::Tensor& data,
    at::Tensor* mask,
    const RowRangesView& rows,
    int64_t outOffset);

/// Writes `range` of the scalar ROW child `childIdx`, read through `row`,
/// whose view merges the ROW's nulls and mapping, into `data` (and `mask`) from
/// `outOffset`, as encodeDensePrimitiveInto() writes a column of its own. The
/// caller has begun the slice on `row`.
void encodeDenseRowChildInto(
    RowInputStream& row,
    velox::column_index_t childIdx,
    VectorRange range,
    at::Tensor& data,
    at::Tensor* mask,
    int64_t outOffset);

/// Writes rows from a ROW vector into a pre-allocated 2D tensor.
///
/// Input: Velox RowVector whose children are all primitive-typed flat vectors
/// of the same ScalarType. The ROW may be dictionary/constant-wrapped.
///
/// Handles two layout modes:
///   - Row-major (isColumnMajor=false): output shape [N, F], data laid out
///     with features as the inner (contiguous) dimension.
///   - Column-major (isColumnMajor=true): output shape [F, N], data laid out
///     with batch rows as the inner dimension. Exploits Velox's columnar
///     storage for efficient bulk memcpy when both the ROW and its children
///     are identity-mapped.
///
/// Output column f is the binding's feature f: a column without featureIds
/// writes every child positionally, and one with them writes each requested
/// feature's child, zeros where the ROW lacks it.
///
/// @param binding        The column's features over its input (the vector may
///                       be wrapped), from bindDenseFeatures(): the ROW is
///                       decoded and each feature's view built once per input
///                       rather than per slice.
/// @param metadata       Its isColumnMajor sets the layout.
/// @param data           Pre-allocated output tensor (2D, contiguous;
///                       checked). Need not be initialized: every position
///                       of inputRange is written, zero where the row, the
///                       child, or the whole requested feature is absent.
/// @param mask           Optional pre-allocated boolean mask, or nullptr.
///                       Also written at every position of inputRange.
/// @param inputRange     Rows to read from the input vector.
/// @param outputOffset   Starting position along batchDimension in output.
/// @param batchDimension Which tensor dimension is the batch dim (0 or 1).
void encodeDenseRowInto(
    RowFeatureBinding& binding,
    const encoder::DenseFeatureMetadata& metadata,
    at::Tensor& data,
    at::Tensor* mask,
    VectorRange inputRange,
    int64_t outputOffset,
    uint32_t batchDimension);

/// Writes rows from a MAP vector into a pre-allocated 2D tensor.
///
/// Input: Velox MapVector<K, V> where K is INTEGER or BIGINT (the feature
/// ID type) and V is any primitive type. The MAP may be dictionary-wrapped.
///
/// Pivots the map's key-value pairs into a dense 2D tensor using the
/// featureIds from metadata as the column layout. Each map entry whose key
/// matches a known feature ID is written to the corresponding column
/// position. Entries with unknown keys or null values are skipped. Velox MAP
/// keys are expected to be non-null. Unmatched columns stay at their
/// initialized value (zero).
///
/// Supports both row-major [N, F] and column-major [F, N] layouts via
/// metadata.isColumnMajor.
///
/// Output column f is the binding's feature f, which an entry's key selects
/// through featureIndexByKey(), resolved once rather than per slice.
///
/// @param binding        The column's features over its input (the map may be
///                       wrapped), from bindDenseFeatures(), which requires
///                       featureIds.
/// @param metadata       Controls isColumnMajor.
/// @param data           Pre-allocated output tensor (2D, zero-initialized,
///                       contiguous; checked).
/// @param mask           Optional pre-allocated boolean mask, or nullptr.
/// @param inputRange     Rows to read from the input vector.
/// @param outputOffset   Starting position along batchDimension in output.
/// @param batchDimension Which tensor dimension is the batch dim (0 or 1).
void encodeDenseMapInto(
    MapFeatureBinding& binding,
    const encoder::DenseFeatureMetadata& metadata,
    at::Tensor& data,
    at::Tensor* mask,
    VectorRange inputRange,
    int64_t outputOffset,
    uint32_t batchDimension);

/// Multi-range overload: processes multiple non-contiguous ranges in one call,
/// building the feature ID lookup and dispatching scalar types once.
void encodeDenseMapInto(
    const MapInputStream& mapInputStream,
    const encoder::DenseFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    at::Tensor& data,
    at::Tensor* mask,
    std::span<const VectorRange> inputRanges,
    uint32_t batchDimension);

/// Describes the output layout of a dense encoding so callers can pre-allocate
/// tensors before calling encodeDenseInto().
struct DenseTensorLayout {
  at::ScalarType scalarType;
  uint32_t batchDimension;
  /// Size of the non-batch dimension (number of features/columns).
  int64_t numFeatures;
  bool hasMask;
  /// True when the input is a primitive type (not ROW/MAP).
  bool isPrimitive;

  /// Returns the tensor shape.  For primitives this is 1D [batchSize].
  /// For ROW/MAP it is 2D [batchSize, numFeatures] (row-major) or
  /// [numFeatures, batchSize] (column-major).
  c10::SmallVector<int64_t, 2> shape(int64_t batchSize) const {
    if (isPrimitive) {
      return {batchSize};
    }
    if (batchDimension == 0) {
      return {batchSize, numFeatures};
    }
    return {numFeatures, batchSize};
  }
};

/// Returns the layout that encodeDenseInto() will produce for the given type
/// and metadata. Only type information is needed, not data.
DenseTensorLayout getDenseTensorLayout(
    const velox::TypePtr& type,
    const encoder::DenseFeatureMetadata& dense,
    const FeatureSelection& featureIds);

/// Encodes a dense Velox vector directly into pre-allocated output tensors.
/// Reads `inputLength` rows starting at `inputOffset` in the input vector, and
/// writes them starting at `outputOffset` along `batchDimension` in the output
/// tensors.
///
/// `data` and `mask` must be pre-allocated with the correct dtype, number of
/// dimensions, and non-batch dimension sizes matching getDenseTensorLayout().
/// Both must be contiguous — the encoder writes through raw pointers and
/// narrowed views that assume standard strides — and this is checked. `mask`
/// may be nullptr when DenseFeatureMetadata::nullHandling is not ADD_MASK.
///
/// Initialization requirements depend on the input. Primitive and ROW inputs
/// are written at every position of the range -- value where present, zero
/// where absent -- so the caller need not initialize. MAP inputs still skip
/// missing keys and null positions, so their data and mask must be zeroed by
/// the caller.
///
/// Note the contract covers the RANGE, not the whole tensor: a caller filling
/// a larger buffer across several calls still owns the rows it has not
/// written.
void encodeDenseInto(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& dense,
    const FeatureSelection& featureIds,
    at::Tensor& data,
    at::Tensor* mask,
    velox::vector_size_t inputOffset,
    velox::vector_size_t inputLength,
    int64_t outputOffset,
    uint32_t batchDimension);

} // namespace facebook::a11::detail
