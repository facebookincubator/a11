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

// Template functions for populating pre-allocated dense tensors from RowVector
// and MapVector inputs. These are the performance-critical inner loops of
// dense encoding, with compile-time branch elimination via boolean template
// parameters.
//
// This is a header-only module (all functions are templates) included only by
// DenseEncoder.cpp. It is intentionally separated to isolate the most
// compile-time-expensive code and keep DenseEncoder.cpp readable.
//
// Template parameter conventions used throughout:
//
//   T                    - The C++ scalar type matching the tensor dtype
//                          (bool, int8_t, int16_t, int32_t, int64_t, float,
//                          double).
//
//   kIdentityMapping     - When true, the outer DecodedVector is
//                          identity-mapped: vector indices equal base-vector
//                          indices, so decoded.index(i) == i. When false, each
//                          access goes through the index mapping. Used by the
//                          MAP path; the ROW drivers read their features
//                          through RowFeatureBinding, whose views resolve the
//                          ROW's mapping and nulls.
//
// All populate functions expect:
//   - The output tensor to be pre-allocated with the correct dtype and shape.
//
// Initialization requirements differ by family:
//   - The ROW families (populateDenseFromRow and
//     populateDenseFromRowColumnMajor) write EVERY position of the range they
//     are given -- a value where present, zero where the row, the child, or
//     the whole requested feature is absent -- so they need no
//     pre-initialization. Both write the mask in the same pass.
//   - populateDenseFromMap still skips missing keys and null positions, so its
//     data and mask tensors must be zero-initialized by the caller.
//
// Whether an allocation may therefore use at::empty depends on the *range*
// being covered, not the tensor: a caller that populates only part of a larger
// buffer (RebatchEncoder accumulates slices into a target-batch-sized tensor)
// must still account for the rows it has not written yet.

#pragma once

#include <ATen/core/TensorBody.h>

#include "a11/encoder/BufferPopulate.h"
#include "a11/encoder/Dispatch.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/FeatureKeyIndex.h"
#include "a11/encoder/InputStream.h"
#include "velox/common/base/Exceptions.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::a11::detail {

// ---- Row-major populate (data) ---------------------------------------------

/// Populates a row-major [batchSize, numFeatures] tensor from a ROW's
/// features, read through `binding`.
///
/// Feature f feeds output column f, delegated to copyRunStrided, whose
/// destination is strided because consecutive rows of one feature column are
/// stride(0) apart.
///
/// Requires: every present feature's child to be of type T. The output tensor
/// must be pre-allocated as [inputRange.size, numFeatures] with dtype matching
/// T.
///
/// Null handling: null rows and null child values are both written as
/// T{0} (or false for bool), with the mask written false at the same
/// positions in the same pass. A feature the ROW lacks reads all null, so it
/// is written the same way.
///
/// @param binding The column's features over its input; see RowFeatureBinding.
template <typename T>
void populateDenseFromRow(
    RowFeatureBinding& binding,
    at::Tensor& dataTensor,
    at::Tensor* maskTensor,
    VectorRange inputRange) {
  // The output's buffers and its row stride, which a narrow() view keeps.
  const auto numFeatures = binding.numFeatures();
  auto* data = dataTensor.data_ptr<T>();
  bool* mask = maskTensor ? maskTensor->data_ptr<bool>() : nullptr;
  const auto stride = dataTensor.stride(0);

  // Each feature's view into its column; a missing feature's view is all null,
  // so it is written as zeros, masked off.
  for (size_t f = 0; f < numFeatures; ++f) {
    const auto source = binding.getView<T>(f, inputRange);
    dispatchSourceNulls(source.hasNulls(), [&](auto kSourceNull) {
      copyRunStrided<T, kSourceNull()>(
          source, data + f, mask ? mask + f : nullptr, stride, inputRange);
    });
  }
}

// ---- Column-major populate (data) ------------------------------------------

/// Populates a column-major [numFeatures, batchSize] tensor from a ROW's
/// features, read through `binding`.
///
/// Like populateDenseFromRow but for column-major (isColumnMajor=true)
/// layout. Uses the tensor's stride(0) to compute column offsets, so it
/// works correctly with narrow() views whose stride may differ from
/// inputRange.size.
///
/// Each column is delegated to copyRunContiguous.
///
/// @param binding The column's features over its input; see RowFeatureBinding.
template <typename T>
void populateDenseFromRowColumnMajor(
    RowFeatureBinding& binding,
    at::Tensor& dataTensor,
    at::Tensor* maskTensor,
    VectorRange inputRange) {
  // The output's buffers and its column stride, which a narrow() view keeps.
  const auto numFeatures = binding.numFeatures();
  auto* data = dataTensor.data_ptr<T>();
  bool* mask = maskTensor ? maskTensor->data_ptr<bool>() : nullptr;
  const auto colStride = dataTensor.stride(0);

  // Each feature's view into its column; a missing feature's view is all null,
  // so it is written as zeros, masked off.
  for (size_t f = 0; f < numFeatures; ++f) {
    const auto source = binding.getView<T>(f, inputRange);
    const auto offset = static_cast<int64_t>(f) * colStride;
    dispatchSourceNulls(source.hasNulls(), [&](auto kSourceNull) {
      copyRunContiguous<T, kSourceNull()>(
          source, data + offset, mask ? mask + offset : nullptr, inputRange);
    });
  }
}

// ---- Populate from MAP -----------------------------------------------------

/// Inner loop for populateDenseFromMap. Writes entries from a MapVector into a
/// zero-initialized dense 2D tensor and optional mask tensor.
///
/// Input: DecodedVector wrapping a MapVector<TKey, TValue> where TKey is
/// int32_t or int64_t (feature ID) and TValue is any primitive type.
///
/// For each batch row, iterates the map's entries. If a key matches a
/// feature ID in featureIdToIdx, the corresponding value is written to the
/// output tensor at the mapped column position. Entries with null values or
/// unknown keys are skipped. Velox MAP keys are expected to be non-null; the
/// public wrapper checks this invariant in debug builds.
///
/// Supports both row-major [N, F] and column-major [F, N] layouts via
/// the `columnMajor` parameter. Uses tensor.stride(0) for indexing, so it works
/// with narrow() views.
///
/// @tparam TKey             Map key type (int32_t or int64_t).
/// @tparam TValue           Map value type (matches output tensor dtype).
/// @tparam kIdentityMapping Whether the outer DecodedVector is identity-mapped.
/// @tparam kValueHasNulls   Whether map values have actual nulls.
///
/// @param decoded        DecodedVector wrapping the MapVector.
/// @param decodedKeys    DecodedVector for map keys.
/// @param decodedValues  DecodedVector for map values.
/// @param featureIdToIdx Maps feature IDs to output column indices.
/// @param dataTensor     Pre-allocated, zero-initialized output tensor.
/// @param maskTensor     Optional mask tensor (zero-initialized), or nullptr.
/// @param columnMajor    If true, layout is [F, N]; if false, [N, F].
/// @param inputRange     Rows to read from the input vector.
template <
    typename TKey,
    typename TValue,
    bool kIdentityMapping,
    bool kValueHasNulls>
void populateDenseFromMapImpl(
    const velox::DecodedVector& decoded,
    const velox::DecodedVector& decodedKeys,
    const velox::DecodedVector& decodedValues,
    const FeatureKeyIndex& featureIdToIdx,
    at::Tensor& dataTensor,
    at::Tensor* maskTensor,
    bool columnMajor,
    VectorRange inputRange) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();

  auto* dataPtr = dataTensor.data_ptr<TValue>();
  bool* maskPtr = maskTensor ? maskTensor->data_ptr<bool>() : nullptr;

  // Use the tensor's stride so this works correctly with narrow() views.
  auto stride = dataTensor.stride(0);

  const auto* rawOffsets = mapVector->rawOffsets();
  const auto* rawSizes = mapVector->rawSizes();

  for (vector_size_t i = 0; i < inputRange.size; ++i) {
    auto wrapperIdx = inputRange.offset + i;
    vector_size_t srcIdx;
    bool isNull;
    if constexpr (kIdentityMapping) {
      srcIdx = wrapperIdx;
      isNull = decoded.isNullAt(srcIdx);
    } else {
      srcIdx = decoded.index(wrapperIdx);
      isNull = decoded.isNullAt(wrapperIdx);
    }
    if (isNull) {
      continue;
    }

    auto offset = rawOffsets[srcIdx];
    auto size = rawSizes[srcIdx];

    for (vector_size_t j = offset; j < offset + size; ++j) {
      if constexpr (kValueHasNulls) {
        if (decodedValues.isNullAt(j)) {
          continue;
        }
      }

      auto featureId = static_cast<int64_t>(decodedKeys.valueAt<TKey>(j));
      const auto* featureIdx = featureIdToIdx.find(featureId);
      if (featureIdx == nullptr) {
        continue;
      }

      auto firstDimIdx = columnMajor ? *featureIdx : static_cast<int64_t>(i);
      auto secondDimIdx = columnMajor ? static_cast<int64_t>(i) : *featureIdx;
      auto linearIdx = firstDimIdx * stride + secondDimIdx;

      dataPtr[linearIdx] = decodedValues.valueAt<TValue>(j);
      if (maskPtr) {
        maskPtr[linearIdx] = true;
      }
    }
  }
}

/// Populates a zero-initialized data tensor (and optionally a mask tensor)
/// from a MapVector by pivoting map key-value pairs into a dense 2D tensor.
///
/// Input: DecodedVector wrapping a MapVector<TKey, TValue> where TKey is
/// int32_t or int64_t (feature ID) and TValue is any primitive type.
///
/// For each batch row, iterates the map's entries. If a key matches a
/// feature ID in featureIdToIdx, the corresponding value is written to
/// the output tensor at the mapped column position. Entries with null
/// values or unknown keys are skipped.
///
/// Supports both row-major [N, F] and column-major [F, N] layouts via
/// the `columnMajor` parameter. Uses tensor.stride(0) for indexing,
/// so it works with narrow() views.
///
/// @tparam TKey             Map key type (int32_t or int64_t).
/// @tparam TValue           Map value type (matches output tensor dtype).
/// @tparam kIdentityMapping Whether the outer DecodedVector is identity-mapped.
///
/// @param mapInputStream The map input, with its keys and values decoded.
/// @param featureIdToIdx Maps feature IDs to output column indices.
/// @param dataTensor     Pre-allocated, zero-initialized output tensor.
/// @param maskTensor     Optional mask tensor (zero-initialized), or nullptr.
/// @param columnMajor    If true, layout is [F, N]; if false, [N, F].
/// @param inputRange     Rows to read from the input vector.
template <typename TKey, typename TValue, bool kIdentityMapping>
void populateDenseFromMap(
    const MapInputStream& mapInputStream,
    const FeatureKeyIndex& featureIdToIdx,
    at::Tensor& dataTensor,
    at::Tensor* maskTensor,
    bool columnMajor,
    VectorRange inputRange) {
  VELOX_DCHECK(!mapInputStream.keysHaveNulls(), "Map key cannot be null");
  const auto& decoded = mapInputStream.decoded();
  const auto& decodedKeys = mapInputStream.keys();
  const auto& decodedValues = mapInputStream.values();

  // Whether find() tests the filter, from how many keys the slice's maps carry.
  featureIdToIdx.chooseLookup(
      countMapEntries<kIdentityMapping>(decoded, {&inputRange, 1}),
      inputRange.size);

  if (mapInputStream.valuesHaveNulls()) {
    populateDenseFromMapImpl<TKey, TValue, kIdentityMapping, true>(
        decoded,
        decodedKeys,
        decodedValues,
        featureIdToIdx,
        dataTensor,
        maskTensor,
        columnMajor,
        inputRange);
  } else {
    populateDenseFromMapImpl<TKey, TValue, kIdentityMapping, false>(
        decoded,
        decodedKeys,
        decodedValues,
        featureIdToIdx,
        dataTensor,
        maskTensor,
        columnMajor,
        inputRange);
  }
}

} // namespace facebook::a11::detail
