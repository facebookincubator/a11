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

// Embedding encoding: converts ARRAY<T> inputs into [N, D] zero-padded dense
// tensors.
//
// The core function encodeEmbeddingChild converts a single ARRAY<T> vector
// into a [N, D] tensor using element ranges to support both flat and
// multi-level access patterns. Higher-level functions compose this for
// multi-feature ROW inputs.

#pragma once

#include <limits>
#include <optional>
#include <span>

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/SourceView.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/vector/BaseVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {

/// The widths of the non-null arrays `rows` addresses in an ARRAY<T> vector.
struct EmbeddingChildWidth {
  /// The widest array: an embedding tensor's D.
  int64_t maxLen{0};
  /// The narrowest array, or int64 max when none is present.
  int64_t minLen{std::numeric_limits<int64_t>::max()};
  /// Rows with a non-null array.
  int64_t present{0};
};

/// Measures the arrays `rows` addresses in `array`, a decoded ARRAY<T>.
/// `arrayHasNulls` is the decode's hasNulls(), which rescans on every call
/// when there are nulls, so callers compute it once.
EmbeddingChildWidth measureEmbeddingChild(
    const velox::DecodedVector& array,
    bool arrayHasNulls,
    const RowRangesView& rows);

/// Writes the arrays `rows` addresses in `array` into the rows of `data` (and
/// `mask`), a [*, width] buffer, from row `outputOffset`. Writes every position
/// of those rows: each array's elements, (0, false) padding after them, and
/// (0, false) across absent rows, so the buffer needs no zero-fill. `width`
/// must be at least the widest array. `elements` views the arrays' elements,
/// built as a SourceView of `elementsType`: the buffer's element type, or a
/// type it holds exactly (float into a double buffer).
void encodeEmbeddingChildInto(
    const velox::DecodedVector& array,
    bool arrayHasNulls,
    const SourceViewBase& elements,
    at::ScalarType elementsType,
    const RowRangesView& rows,
    int64_t width,
    at::Tensor& data,
    at::Tensor* mask,
    int64_t outputOffset);

/// Encodes a single ARRAY<T> vector as a [N, D] zero-padded dense tensor.
///
/// `rows` addresses, per output row, the source array position in `child` (see
/// RowRangesView): the implicit form maps output row i to container position i
/// (dense fan-out); the explicit form maps each position to a given output row,
/// with absent rows and null source arrays becoming zero-filled rows. The copy
/// coalesces maximal source-contiguous, full-width runs into single copies.
///
/// D = max array length across all non-null source arrays.
///
/// For flat ROW encoding, pass `RowRangesView::implicitOutputRows({range})`.
/// For dictionary/null ROWs or MAP features, pass an explicit RowRanges built
/// by collectRowRangesInto / the map partitioner. For multi-level encoding
/// (e.g. EVENT), pass `RowRangesView::implicitOutputRows(ranges)` over the
/// outer ranges.
///
/// @param child        ARRAY<T> vector to encode.
/// @param rows         Per-output-row addressing into `child`.
/// @param nullHandling ADD_MASK returns a DenseMaskedTensor with an element
///                     mask; other modes return a DenseTensor.
/// @param valueType    The leaf's declared value type
///                     (DenseFeatureMetadata.valueType); unset keeps T.
/// @return             Dense tensor with shape [N, D].
TensorPtr encodeEmbeddingChild(
    const velox::VectorPtr& child,
    const RowRangesView& rows,
    encoder::NullHandling nullHandling = encoder::NullHandling::NO_MASK,
    std::optional<encoder::TensorDtype> valueType = std::nullopt);

/// Encodes a ROW<ARRAY<T>...> vector with featureType=EMBEDDING, or an
/// ARRAY<T> vector as one feature.
///
/// Output depends on outputFormat:
///   - DICT: DictTensor<int64_t> where each entry is a DenseTensor
///     with shape [N, D].
///   - SINGLE: Same as DICT but unwraps the single entry. An ARRAY<T> vector
///     takes only SINGLE: its [N, D] tensor.
///
/// @see encodeEmbeddingChild for per-tensor encoding details.
TensorPtr encodeDenseEmbedding(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range);

} // namespace facebook::a11::detail
