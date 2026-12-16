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

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"

namespace facebook::a11::detail {

/// Whether `type` can be the per-feature value of a MAP or ROW that DICT, LIST,
/// or single-feature SINGLE generic encoding selects features from: VARCHAR,
/// or ARRAY<VARCHAR> (multi-valued text).
bool isGenericFeatureValueType(const velox::Type& type);

/// Encodes a Velox vector into a GenericNonTensor.
///
/// SINGLE format:
///   FlatVector<VARCHAR> -> GenericNonTensor with one string IValue per row.
///   Null strings are preserved as None IValues.
///   With exactly one explicit featureId, a MAP or ROW input as below ->
///   that feature's GenericNonTensor of length B.
///
/// DICT or LIST format (explicit featureIds required):
///   MapVector<BIGINT|INTEGER, V> or RowVector<V...>, where V is VARCHAR or
///   ARRAY<VARCHAR> -> one GenericNonTensor of length B per selected feature,
///   wrapped in a DictTensor<int64_t> keyed by feature id or a positional
///   ListTensor. A VARCHAR value is a string IValue; an ARRAY<VARCHAR> value
///   is a List[Optional[str]] whose null elements are None. Missing/null
///   values remain None; no string normalization occurs in the encoder.
///   Metadata order is preserved, including features absent from every row,
///   and an empty projection keeps the explicit root batch B.
TensorPtr encodeGenericNonTensor(
    const velox::VectorPtr& vector,
    const encoder::GenericNonTensorMetadata& metadata,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range);

/// Encodes a schema-derived pass-through as one GenericNonTensor value per
/// input row, with the schema-derived legacy element type retained for unwrap.
TensorPtr encodePassthrough(
    const velox::VectorPtr& vector,
    const encoder::PassthroughMetadata& metadata,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range);

} // namespace facebook::a11::detail
