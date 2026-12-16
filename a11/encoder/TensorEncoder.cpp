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

#include "a11/encoder/TensorEncoder.h"

#include <folly/Conv.h>

#include "a11/encoder/DenseEncoder.h"
#include "a11/encoder/EncodeColumn.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureGroupEncoder.h"
#include "a11/encoder/GenericNonTensorEncoder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataToString.h"

namespace facebook::a11 {

using detail::VectorRange;

namespace detail {

TensorPtr encodeColumn(
    const velox::VectorPtr& vector,
    const encoder::ColumnMetadata* metadata,
    VectorRange range) {
  if (metadata != nullptr) {
    const auto& enc = *metadata->encoding();
    auto outputFormat = *metadata->outputFormat();
    // Which features this column emits, and how to recognise them on the
    // input: both travel together to every encoder.
    auto featureIds = FeatureSelection::fromColumn(*metadata);

    switch (enc.getType()) {
      case encoder::FeatureValueEncoding::Type::dense:
        return detail::encodeDense(
            vector, *enc.dense(), outputFormat, featureIds, range);

      case encoder::FeatureValueEncoding::Type::jagged:
        return detail::encodeJagged(
            vector, *enc.jagged(), outputFormat, featureIds, range);

      case encoder::FeatureValueEncoding::Type::group:
        return detail::encodeFeatureGroup(vector, *enc.group(), range);

      case encoder::FeatureValueEncoding::Type::generic_non_tensor:
        return detail::encodeGenericNonTensor(
            vector, *enc.generic_non_tensor(), outputFormat, featureIds, range);

      case encoder::FeatureValueEncoding::Type::passthrough:
        return detail::encodePassthrough(
            vector, *enc.passthrough(), outputFormat, featureIds, range);

      case encoder::FeatureValueEncoding::Type::weighted_string:
        A11_FAIL(
            "WeightedStringFeature is only valid as a JaggedFeature "
            "valueEncoding, not as a top-level column encoding");

      default:
        A11_FAIL("Unknown feature type in encoder(): {}", toString(*metadata));
        break;
    }
  }

  // No metadata: default to dense for primitives/ROW, jagged for ARRAY/MAP.
  switch (vector->typeKind()) {
    case velox::TypeKind::ARRAY:
    case velox::TypeKind::MAP:
      return detail::encodeJagged(
          vector,
          encoder::JaggedFeatureMetadata{},
          encoder::FeatureOutputFormat::DICT,
          FeatureSelection{},
          range);
    default: {
      return detail::encodeDense(
          vector,
          encoder::DenseFeatureMetadata{},
          encoder::FeatureOutputFormat::COMBINED,
          FeatureSelection{},
          range);
    }
  }
}

} // namespace detail

TensorPtr encode(
    const velox::VectorPtr& vector,
    const encoder::ColumnMetadata* metadata,
    velox::vector_size_t inputOffset,
    std::optional<velox::vector_size_t> inputLength) {
  return detail::encodeColumn(
      vector,
      metadata,
      {inputOffset, inputLength.value_or(vector->size() - inputOffset)});
}

bool encodeJaggedInto(
    const velox::VectorPtr& vector,
    const encoder::ColumnMetadata* metadata,
    velox::vector_size_t inputOffset,
    velox::vector_size_t inputLength,
    std::span<JaggedFeatureSink*> sinks,
    detail::JaggedEncodeScratch& scratch) {
  if (metadata == nullptr) {
    return false;
  }
  const auto& enc = *metadata->encoding();
  VectorRange range{inputOffset, inputLength};
  switch (enc.getType()) {
    case encoder::FeatureValueEncoding::Type::jagged:
      return detail::encodeJaggedInto(
          vector,
          *enc.jagged(),
          *metadata->outputFormat(),
          FeatureSelection::fromColumn(*metadata),
          range,
          sinks,
          scratch);
    case encoder::FeatureValueEncoding::Type::group:
      return detail::encodeFeatureGroupInto(
          vector, *enc.group(), range, sinks, scratch);
    default:
      return false;
  }
}

} // namespace facebook::a11
