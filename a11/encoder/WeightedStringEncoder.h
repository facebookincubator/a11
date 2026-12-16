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

#include <optional>

#include <ATen/core/ScalarType.h>

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"

namespace facebook::a11::detail {

/// Whether `type` is a weighted string-keyed map (MAP<VARCHAR, scalar>) whose
/// weights map to a PyTorch ScalarType via tryToScalarType().
bool isWeightedStringMapType(const velox::Type& type);

/// The weight type of the empty JaggedTensor a ROW<MAP<VARCHAR, scalar>...>
/// emits for a requested feature it has no child for: that of the ROW's first
/// child satisfying isWeightedStringMapType(), regardless of which featureIds
/// are selected; nullopt when the ROW has none. Both encode() and the tensor
/// schema use this rule so they agree on missing features' weight dtype.
std::optional<at::ScalarType> missingWeightedStringWeightType(
    const velox::RowType& rowType);

/// Encodes a jagged column whose valueEncoding is weighted_string
/// (MAP<VARCHAR, scalar>, MAP<INTEGER|BIGINT, MAP<VARCHAR, scalar>>, or
/// ROW<MAP<VARCHAR, scalar>...>).
///
/// Each feature encodes to:
///   JaggedTensor(
///       ListTensor({GenericNonTensor(string keys), DenseTensor(weights)}),
///       boundaries,
///       repr)
/// skipping map entries whose key or weight is null. Multi-feature outputs are
/// wrapped according to `outputFormat` (DICT, LIST, or SINGLE for 1 feature);
/// COMBINED and deduplicateFeatureIds are rejected.
TensorPtr encodeJaggedWeightedString(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range);

} // namespace facebook::a11::detail
