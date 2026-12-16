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

// Feature group encoding: converts a group of features into per-feature
// nested JaggedTensor outputs.
//
// Each feature in the group holds time-ordered event data where each batch row
// contains a sequence of events, and each event contains a variable-length
// array of values. The output is a DictTensor<int64_t> with one entry per
// feature, where each entry is a doubly-nested JaggedTensor:
//
//   JaggedTensor(               <-- outer: events per batch row
//     JaggedTensor(             <-- inner: values per event
//       DenseMaskedTensor/DenseTensor  <-- flattened values
//     ),
//     outerOffsets               <-- [N] int32 cumulative event counts
//   )
//
// Two input shapes are supported:
//
//   MAP<int, ARRAY<ARRAY<T>>>:
//     Map keys are feature IDs. For each batch row, the map associates
//     feature IDs with their event sequences. Uses collectPerFeatureRanges
//     to partition map entries by feature ID.
//
//   ROW<ARRAY<ARRAY<T>>, ...>:
//     ROW child names are parsed as integer feature IDs. Each child is
//     an ARRAY<ARRAY<T>> representing the event sequence for one feature.
//     Missing children (requested in metadata but absent in the ROW)
//     produce empty JaggedTensors with zero-filled offsets.
//
//   ROW<OPAQUE<T> | ARRAY<ARRAY<T>>, ...>:
//     Every child name is a feature ID. ARRAY children emit materialized
//     values, while each OPAQUE child invokes its registered encoder for the
//     corresponding feature. The same hybrid dispatch serves allocating
//     encode() and RebatchEncoder streaming.
//
//   ROW<T | ARRAY<T>, ...>:
//     A child that is neither of the above is encoded as its element's
//     metadata describes, one output row per input row: Dense over a scalar,
//     a Dense EMBEDDING or Jagged(Dense) over ARRAY<T>. These shapes are not
//     streamed.

#pragma once

#include <span>

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/vector/BaseVector.h"

namespace facebook::a11 {
struct JaggedFeatureSink;
} // namespace facebook::a11

namespace facebook::a11::detail {

struct JaggedEncodeScratch;

/// Encodes a feature group from a MAP or ROW vector.
///
/// Input:
///   - MAP<int, ARRAY<ARRAY<T>>>: map keys are feature IDs (INTEGER or
///     BIGINT). Each map value is a sequence of events (ARRAY), where each
///     event is a variable-length array of primitive values.
///   - ROW<ARRAY<ARRAY<T>>, ...>: child names are integer feature IDs.
///     Each child is an ARRAY<ARRAY<T>> event sequence.
///   - Hybrid ROW<OPAQUE<T> | ARRAY<ARRAY<T>>, ...>: child names are feature
///     IDs. Each OPAQUE child writes its corresponding feature sink, while
///     ARRAY children use the ordinary materialized path.
///
/// Output: DictTensor<int64_t> with one entry per feature from
/// metadata.features. Each entry is a nested JaggedTensor:
///   JaggedTensor(innerJagged, outerOffsets)
/// where innerJagged is itself a JaggedTensor wrapping the flattened
/// primitive values with inner offsets.
///
/// The inner jagged encoding follows EVENT semantics from the per-element
/// JaggedFeatureMetadata in metadata.features[i].metadata.jagged.
///
/// Feature resolution: For MAP inputs, map keys are matched against
/// features[i].featureId via collectPerFeatureRanges. For ROW inputs,
/// child names are parsed as integers and matched against features
/// featureIds. Missing ROW children produce empty tensors with zero offsets.
///
/// Null handling: Null outer rows are skipped (contribute 0 events).
/// Inner null handling follows the JaggedFeatureMetadata of each element.
///
/// Fails if:
///   - The input is not MAP or ROW.
///   - MAP key type is not INTEGER or BIGINT.
///   - A non-jagged element reads MAP input, an OPAQUE child or a feature
///     absent from the input.
///   - A ROW child does not match its element's metadata.
///
/// @param vector   Input MAP or ROW vector (may be dictionary-wrapped).
/// @param metadata Feature group metadata defining the feature list
///                 and per-tensor encoding configuration.
/// @param range    Which rows of the input to encode.
/// @return         DictTensor<int64_t> of nested JaggedTensors.
TensorPtr encodeFeatureGroup(
    const velox::VectorPtr& vector,
    const encoder::FeatureGroupMetadata& metadata,
    VectorRange range);

/// Same over the rows `rows` addresses, in implicit-row form: the rows its
/// ranges cover take consecutive output rows.
TensorPtr encodeFeatureGroup(
    const velox::VectorPtr& vector,
    const encoder::FeatureGroupMetadata& metadata,
    const RowRangesView& rows);

/// Streaming counterpart of encodeFeatureGroup for the ROW EVENT (jagged-inner)
/// shape: writes each feature's nested JaggedTensor(JaggedTensor(...)) directly
/// into `sinks` (one per feature, in metadata.features order — matching the
/// DictTensor entry order encodeFeatureGroup produces) instead of allocating a
/// per-slice fragment.
///
/// Returns true when the shape is streamed. Returns false before writing any
/// sink for shapes this fast path does not handle — MAP input, missing ROW
/// children, dense-inner elements, non-ARRAY children, or a sink-count
/// mismatch — so the caller can fall back to encode(). Once writing begins,
/// the operation either succeeds or throws. The streamed output is
/// byte-for-byte the same as encodeFeatureGroup.
bool encodeFeatureGroupInto(
    const velox::VectorPtr& vector,
    const encoder::FeatureGroupMetadata& metadata,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch);

} // namespace facebook::a11::detail
