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

#include "a11/encoder/tests/VectorTestUtils.h"

#include <algorithm>
#include <set>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/Exceptions.h"
#include "a11/TensorShape.h"

#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/SelectivityVector.h"

namespace facebook::a11 {

std::vector<int64_t> extractMapKeys(const velox::VectorPtr& vector) {
  velox::SelectivityVector allRows(vector->size());
  velox::DecodedVector decoded(*vector, allRows);
  const auto* map = decoded.base()->as<velox::MapVector>();

  velox::SelectivityVector keyRows(map->mapKeys()->size());
  velox::DecodedVector decodedKeys(*map->mapKeys(), keyRows);

  std::set<int64_t> uniqueKeys;
  auto keyKind = map->mapKeys()->typeKind();
  for (velox::vector_size_t row = 0; row < vector->size(); ++row) {
    if (decoded.isNullAt(row)) {
      continue;
    }
    auto baseRow = decoded.index(row);
    for (auto i = map->offsetAt(baseRow);
         i < map->offsetAt(baseRow) + map->sizeAt(baseRow);
         ++i) {
      if (decodedKeys.isNullAt(i)) {
        continue;
      }
      if (keyKind == velox::TypeKind::BIGINT) {
        uniqueKeys.insert(decodedKeys.valueAt<int64_t>(i));
      } else if (keyKind == velox::TypeKind::INTEGER) {
        uniqueKeys.insert(
            static_cast<int64_t>(decodedKeys.valueAt<int32_t>(i)));
      }
    }
  }
  return {uniqueKeys.begin(), uniqueKeys.end()};
}

std::vector<int64_t> extractRandomFeatureIds(
    const velox::VectorPtr& vector,
    std::mt19937& rng) {
  auto result = extractMapKeys(vector);
  if (result.empty()) {
    result.push_back(999999);
    return result;
  }

  std::shuffle(result.begin(), result.end(), rng);
  auto count = std::uniform_int_distribution<size_t>(1, result.size())(rng);
  result.resize(count);
  if (std::uniform_int_distribution<int>(0, 1)(rng)) {
    result.push_back(999999);
  }
  return result;
}

// Returns true when the encoding wraps values in a layer that may introduce
// nulls not present in the base vector.
bool isNullIntroducingEncoding(velox::VectorEncoding::Simple enc) {
  return enc == velox::VectorEncoding::Simple::DICTIONARY ||
      enc == velox::VectorEncoding::Simple::CONSTANT;
}

void compareDenseWithLegacy(
    const at::Tensor& legacyData,
    const at::Tensor& legacyMask,
    const DenseMaskedTensor& a11Result,
    const velox::BaseVector& inputVector) {
  const auto& a11Mask = a11Result.mask();
  auto legacyBoolMask = legacyMask.to(at::kBool);
  auto commonValid = a11Mask.logical_and(legacyBoolMask);

  // a11 mask must be a subset of legacy mask (a11 may mark more positions
  // null due to encoding-level null propagation, but never fewer).
  EXPECT_TRUE(at::equal(a11Mask.logical_and(legacyBoolMask), a11Mask))
      << "a11 marks a position valid that legacy marks null";

  // Verify each extra null in a11 is traceable to a specific source.
  auto extraNulls = legacyBoolMask.logical_and(a11Mask.logical_not());
  if (extraNulls.dim() == 2 && extraNulls.any().item<bool>() &&
      inputVector.typeKind() == velox::TypeKind::ROW) {
    velox::SelectivityVector allRows(inputVector.size());
    velox::DecodedVector decoded(inputVector, allRows);
    const auto* row = decoded.base()->as<velox::RowVector>();

    auto batchDim =
        as<const DenseBaseShape>(a11Result.shape().get())->batchDimension();

    auto numBatch = extraNulls.size(batchDim);
    auto numFeatures = extraNulls.size(1 - batchDim);

    for (int64_t b = 0; b < numBatch; ++b) {
      auto baseRow = decoded.index(static_cast<velox::vector_size_t>(b));
      for (int64_t f = 0; f < numFeatures; ++f) {
        auto tensorIdx0 = batchDim == 0 ? b : f;
        auto tensorIdx1 = batchDim == 0 ? f : b;
        if (!extraNulls[tensorIdx0][tensorIdx1].item<bool>()) {
          continue;
        }

        // Source 1: ROW-level null (from encoding wrapping or base RowVector).
        if (decoded.isNullAt(static_cast<velox::vector_size_t>(b)) ||
            row->isNullAt(baseRow)) {
          continue;
        }

        // Source 2: child encoding null (DICTIONARY/CONSTANT on a child
        // introduces a null not present in the underlying flat data).
        bool isChildEncodingNull = false;
        if (f < static_cast<int64_t>(row->childrenSize()) &&
            isNullIntroducingEncoding(
                row->childAt(static_cast<velox::column_index_t>(f))
                    ->encoding())) {
          isChildEncodingNull =
              row->childAt(static_cast<velox::column_index_t>(f))
                  ->isNullAt(baseRow);
        }

        EXPECT_TRUE(isChildEncodingNull)
            << "Extra null at batch=" << b << " feature=" << f
            << " is not from ROW-level null or child encoding null";
      }
    }
  }

  // Compare data at commonly-valid positions.
  auto maskedLegacy = legacyData.masked_select(commonValid);
  auto maskedA11 = a11Result.tensor().masked_select(commonValid);
  EXPECT_TRUE(at::equal(maskedLegacy, maskedA11))
      << "Data mismatch at commonly-valid positions: legacy shape "
      << legacyData.sizes() << " vs a11 shape " << a11Result.tensor().sizes();
}

void flagLeafElementsAllValid(const velox::VectorPtr& vector) {
  switch (vector->encoding()) {
    case velox::VectorEncoding::Simple::ROW:
      for (const auto& child :
           vector->asChecked<velox::RowVector>()->children()) {
        flagLeafElementsAllValid(child);
      }
      break;
    case velox::VectorEncoding::Simple::ARRAY:
      flagLeafElementsAllValid(
          vector->asChecked<velox::ArrayVector>()->elements());
      break;
    case velox::VectorEncoding::Simple::MAP: {
      // Flag both keys and values: weighted encoding null-checks read both.
      auto* map = vector->asChecked<velox::MapVector>();
      flagLeafElementsAllValid(map->mapKeys());
      flagLeafElementsAllValid(map->mapValues());
      break;
    }
    case velox::VectorEncoding::Simple::FLAT:
      vector->mutableRawNulls();
      break;
    default:
      A11_FAIL(
          "flagLeafElementsAllValid: unexpected encoding {}",
          static_cast<int>(vector->encoding()));
  }
}

} // namespace facebook::a11
