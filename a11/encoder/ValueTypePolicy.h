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

// Maps DenseFeatureMetadata.valueType to Velox TypeKind and checks whether an
// input Velox TypeKind can be converted to a declared TensorDtype, derived from
// ScalarConversion.h.
//
// Header-only and free of ATen, so metadata producers check the same
// conversion rules the encoder enforces without linking the encoder.

#pragma once

#include "a11/encoder/ScalarConversion.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/type/TypeKind.h"

namespace facebook::a11::encoder {

/// Maps a declared TensorDtype to the matching Velox TypeKind, or
/// TypeKind::INVALID for an unknown enum value.
inline velox::TypeKind toVeloxTypeKind(TensorDtype valueType) {
  switch (valueType) {
    case TensorDtype::FLOAT32:
      return velox::TypeKind::REAL;
    case TensorDtype::FLOAT64:
      return velox::TypeKind::DOUBLE;
  }
  return velox::TypeKind::INVALID;
}

/// Whether input values of type `input` may be written as `valueType`: the
/// same type, or a conversion pair listed in `kAllowedScalarConversions`.
inline bool isAllowedValueTypeConversion(
    velox::TypeKind input,
    TensorDtype valueType) {
  const auto target = toVeloxTypeKind(valueType);
  if (target == velox::TypeKind::INVALID) {
    return false;
  }
  if (input == target) {
    return true;
  }
  return detail::forEachAllowedScalarConversion([&](auto pair) {
    using TIn = typename decltype(pair)::In;
    using TOut = typename decltype(pair)::Out;
    return input == velox::SimpleTypeTrait<TIn>::typeKind &&
        target == velox::SimpleTypeTrait<TOut>::typeKind;
  });
}

} // namespace facebook::a11::encoder
