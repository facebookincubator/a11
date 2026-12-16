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

#include "a11/encoder/EmbeddingEncoder.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/BufferPopulate.h"
#include "a11/encoder/Dispatch.h"
#include "a11/encoder/SourceViewAdapter.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {

namespace {

template <bool kChildIdentity, bool kChildHaveNulls>
EmbeddingChildWidth measureEmbeddingChildImpl(
    const velox::DecodedVector& childDecoded,
    const RowRangesView& rows) {
  // The arrays' sizes, indexed by array position.
  const auto* rawSizes =
      childDecoded.base()->asChecked<velox::ArrayVector>()->rawSizes();

  // Fold every present row's array size into the widest, narrowest and count.
  EmbeddingChildWidth width;
  forEachPresentRow<kChildIdentity, kChildHaveNulls>(
      rows, childDecoded, [&](int64_t /*outputRow*/, vector_size_t arrayIdx) {
        const int64_t size = rawSizes[arrayIdx];
        width.maxLen = std::max(width.maxLen, size);
        width.minLen = std::min(width.minLen, size);
        ++width.present;
      });
  return width;
}

// Writes the arrays `rows` addresses into the [rows.numRows, width] buffer at
// `data` (and `mask`), one padded slot per output row; see copyRunsPadded.
// TOut is TIn, or a type that holds every TIn exactly (kIsLosslessCopy).
template <
    typename TIn,
    typename TOut,
    bool kChildIdentity,
    bool kChildHaveNulls>
void populateEmbeddingRows(
    const velox::DecodedVector& childDecoded,
    const SourceView<TIn>& elements,
    const RowRangesView& rows,
    int64_t width,
    TOut* data,
    bool* mask) {
  // The arrays' offsets and sizes by array position.
  const auto* arrayVector =
      childDecoded.base()->asChecked<velox::ArrayVector>();
  const auto* rawOffsets = arrayVector->rawOffsets();
  const auto* rawSizes = arrayVector->rawSizes();

  // Each output row's range of array elements: an absent row keeps the empty
  // range.
  std::vector<VectorRange> elementsRanges(rows.numRows, VectorRange{0, 0});
  forEachPresentRow<kChildIdentity, kChildHaveNulls>(
      rows, childDecoded, [&](int64_t outputRow, vector_size_t arrayIdx) {
        elementsRanges[outputRow] = {rawOffsets[arrayIdx], rawSizes[arrayIdx]};
      });

  // Copy each row into its slot and pad the rest.
  copyRunsPadded<TIn, TOut>(
      elements, data, mask, static_cast<int32_t>(width), elementsRanges);
}

} // namespace

EmbeddingChildWidth measureEmbeddingChild(
    const velox::DecodedVector& array,
    bool arrayHasNulls,
    const RowRangesView& rows) {
  // Measure with the array's mapping and null-ness fixed at compile time.
  EmbeddingChildWidth width;
  dispatchChildMapping(
      array.isIdentityMapping(),
      arrayHasNulls,
      [&](auto kChildIdentity, auto kChildHaveNulls) {
        width = measureEmbeddingChildImpl<kChildIdentity(), kChildHaveNulls()>(
            array, rows);
      });
  return width;
}

void encodeEmbeddingChildInto(
    const velox::DecodedVector& array,
    bool arrayHasNulls,
    const SourceViewBase& elements,
    at::ScalarType elementsType,
    const RowRangesView& rows,
    int64_t width,
    at::Tensor& data,
    at::Tensor* mask,
    int64_t outputOffset) {
  // Nothing to write without rows or with zero-width buffers.
  if (rows.numRows == 0 || width == 0) {
    return;
  }

  // Populate with the element types and the array's mapping and null-ness
  // fixed at compile time.
  const auto populate = [&](auto inputTag, auto outputTag) {
    using TIn = typename decltype(inputTag)::type;
    using TOut = typename decltype(outputTag)::type;
    dispatchChildMapping(
        array.isIdentityMapping(),
        arrayHasNulls,
        [&](auto kChildIdentity, auto kChildHaveNulls) {
          populateEmbeddingRows<TIn, TOut, kChildIdentity(), kChildHaveNulls()>(
              array,
              SourceView<TIn>(elements),
              rows,
              width,
              data.data_ptr<TOut>() + outputOffset * width,
              mask != nullptr ? mask->data_ptr<bool>() + outputOffset * width
                              : nullptr);
        });
  };
  dispatchScalarConversion(
      elementsType, data.scalar_type(), "EMBEDDING", populate);
}

TensorPtr encodeEmbeddingChild(
    const velox::VectorPtr& child,
    const RowRangesView& rows,
    encoder::NullHandling nullHandling,
    std::optional<encoder::TensorDtype> valueType) {
  // Decode the array and its elements, the array's null answer computed once.
  velox::DecodedVector childDecoded(*child);
  const bool childHasNulls = childDecoded.hasNulls();
  const auto& elementsVector =
      childDecoded.base()->asChecked<velox::ArrayVector>()->elements();
  velox::DecodedVector elemDecoded(*elementsVector);

  // The output's shape inputs: row count, element type and mask. The elements
  // are read as their own type and written as the leaf's value type.
  const int64_t numRows = rows.numRows;
  const auto elementKind = child->type()->childAt(0)->kind();
  const auto elementsType = toScalarType(elementKind);
  const auto scalarType = leafValueType(valueType, elementKind);
  const bool addMask = nullHandling == encoder::NullHandling::ADD_MASK;

  // D = max array width. The writer fills every position, padding included,
  // so neither buffer needs a zero-fill.
  const auto width = measureEmbeddingChild(childDecoded, childHasNulls, rows);
  auto tensor = at::empty({numRows, width.maxLen}, scalarType);
  at::Tensor mask;
  if (addMask) {
    mask = at::empty({numRows, width.maxLen}, at::kBool);
  }

  // View the elements as their own type.
  SourceArena arena;
  SourceViewBase elements;
  A11_DISPATCH_ALL_TYPES(elementsType, "encodeEmbeddingChild", [&] {
    elements = sourceViewFromDecoded<scalar_t>(
        elemDecoded, elementsVector->size(), arena);
  });

  // Write the arrays into the [N, D] buffer.
  encodeEmbeddingChildInto(
      childDecoded,
      childHasNulls,
      elements,
      elementsType,
      rows,
      width.maxLen,
      tensor,
      addMask ? &mask : nullptr,
      /*outputOffset=*/0);

  // Wrap the buffer, with its mask when there is one.
  if (addMask) {
    return std::make_shared<DenseMaskedTensor>(
        std::move(tensor), std::move(mask), 0);
  }
  return std::make_shared<DenseTensor>(std::move(tensor), 0);
}

namespace {

using ResolvedFeatures = std::vector<std::pair<int64_t, TensorPtr>>;

TensorPtr makeEmptyEmbeddingTensor(
    int64_t batchSize,
    at::ScalarType scalarType,
    encoder::NullHandling nullHandling) {
  // Metadata can request features that are absent from the input row/map. Keep
  // the output arity stable by emitting an empty-width tensor for that feature.
  auto tensor = at::zeros({batchSize, 0}, scalarType);
  if (nullHandling == encoder::NullHandling::ADD_MASK) {
    return std::make_shared<DenseMaskedTensor>(
        std::move(tensor), at::zeros({batchSize, 0}, at::kBool), 0);
  }
  return std::make_shared<DenseTensor>(std::move(tensor), 0);
}

at::ScalarType inferMissingRowEmbeddingScalarType(const velox::RowVector& row) {
  // A missing ROW child has no vector to supply its element dtype. Use the
  // existing ARRAY children so absent features do not silently become float.
  std::optional<at::ScalarType> scalarType;
  for (uint32_t i = 0; i < row.childrenSize(); ++i) {
    if (row.childAt(i)->typeKind() == velox::TypeKind::ARRAY) {
      auto childScalarType =
          toScalarType(row.childAt(i)->type()->childAt(0)->kind());
      A11_CHECK(
          !scalarType.has_value() || *scalarType == childScalarType,
          "EMBEDDING ROW encoding requires homogeneous ARRAY child scalar "
          "types when metadata references missing features");
      scalarType = childScalarType;
    }
  }
  return scalarType.value_or(at::kFloat);
}

ResolvedFeatures encodeEmbeddingRowFeatures(
    const velox::VectorPtr& vector,
    const FeatureSelection& featureIds,
    VectorRange range,
    encoder::NullHandling nullHandling,
    std::optional<encoder::TensorDtype> valueType) {
  A11_CHECK(
      vector->typeKind() == velox::TypeKind::ROW,
      "EMBEDDING encoding requires ROW<ARRAY<T>...> input, got: {}",
      vector->type()->toString());

  velox::DecodedVector decoded(*vector);
  const auto* row = decoded.base()->asChecked<velox::RowVector>();

  auto resolved = featureIds.resolveFeatureIds(*row->type());
  std::optional<at::ScalarType> missingScalarType;

  // The outer ROW mapping (identity/dictionary + null rows) is shared by every
  // feature, so resolve it once into a single view.
  RowRanges outerRows;
  const auto rows = collectOutputRows(
      outerRows, decoded, std::span<const VectorRange>{&range, 1});

  ResolvedFeatures results;
  results.reserve(resolved.childIndices.size());

  for (size_t f = 0; f < resolved.childIndices.size(); ++f) {
    const auto featureId = resolved.featureIds[f];
    const auto childIdx = resolved.childIndices[f];
    if (!childIdx.has_value()) {
      auto batchSize = static_cast<int64_t>(range.size);
      if (!missingScalarType.has_value()) {
        missingScalarType =
            leafValueType(valueType, inferMissingRowEmbeddingScalarType(*row));
      }
      results.emplace_back(
          featureId,
          makeEmptyEmbeddingTensor(
              batchSize, *missingScalarType, nullHandling));
      continue;
    }

    auto child = row->childAt(*childIdx);
    A11_CHECK(
        child->typeKind() == velox::TypeKind::ARRAY,
        "EMBEDDING encoding requires ARRAY children, but child '{}' has type {}",
        row->type()->asRow().nameOf(*childIdx),
        child->type()->toString());

    results.emplace_back(
        featureId, encodeEmbeddingChild(child, rows, nullHandling, valueType));
  }

  return results;
}

template <typename TKey, bool kIdentityMapping>
ResolvedFeatures encodeEmbeddingMapFeaturesImpl(
    const velox::DecodedVector& decoded,
    const std::vector<int64_t>& featureIds,
    VectorRange range,
    encoder::NullHandling nullHandling,
    std::optional<encoder::TensorDtype> valueType) {
  // The map's values, and their element type for a feature with no entries.
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  const auto valueScalarType = leafValueType(
      valueType, mapVector->mapValues()->type()->childAt(0)->kind());

  // Each feature's rows: the entries with its key, a repeated key rejected.
  std::vector<RowRanges> featureRanges;
  collectPerFeatureRangesInto<TKey, kIdentityMapping>(
      decoded,
      FeatureKeyIndex(featureIds),
      static_cast<int64_t>(featureIds.size()),
      std::span<const VectorRange>(&range, 1),
      featureRanges,
      /*rejectRepeatedKeys=*/true);

  // Encode each feature's rows; a feature with no entries is [N, 0].
  ResolvedFeatures results;
  results.reserve(featureIds.size());
  for (size_t i = 0; i < featureIds.size(); ++i) {
    if (featureRanges[i].outputRowIds.empty()) {
      results.emplace_back(
          featureIds[i],
          makeEmptyEmbeddingTensor(range.size, valueScalarType, nullHandling));
    } else {
      results.emplace_back(
          featureIds[i],
          encodeEmbeddingChild(
              mapVector->mapValues(),
              featureRanges[i],
              nullHandling,
              valueType));
    }
  }
  return results;
}

template <typename TKey>
ResolvedFeatures encodeEmbeddingMapFeatures(
    const velox::DecodedVector& decoded,
    const std::vector<int64_t>& featureIds,
    VectorRange range,
    encoder::NullHandling nullHandling,
    std::optional<encoder::TensorDtype> valueType) {
  if (decoded.isIdentityMapping()) {
    return encodeEmbeddingMapFeaturesImpl<TKey, true>(
        decoded, featureIds, range, nullHandling, valueType);
  }
  return encodeEmbeddingMapFeaturesImpl<TKey, false>(
      decoded, featureIds, range, nullHandling, valueType);
}

ResolvedFeatures encodeEmbeddingMapFeatures(
    const velox::VectorPtr& vector,
    const FeatureSelection& featureIds,
    VectorRange range,
    encoder::NullHandling nullHandling,
    std::optional<encoder::TensorDtype> valueType) {
  A11_CHECK(featureIds.hasIds(), "EMBEDDING MAP encoding requires featureIds");

  velox::DecodedVector decoded(*vector);
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  A11_CHECK(
      mapVector->mapValues()->typeKind() == velox::TypeKind::ARRAY,
      "EMBEDDING MAP encoding requires ARRAY values, got: {}",
      mapVector->mapValues()->type()->toString());

  switch (mapVector->mapKeys()->typeKind()) {
    case velox::TypeKind::INTEGER:
      return encodeEmbeddingMapFeatures<int32_t>(
          decoded, featureIds.ids(), range, nullHandling, valueType);
    case velox::TypeKind::BIGINT:
      return encodeEmbeddingMapFeatures<int64_t>(
          decoded, featureIds.ids(), range, nullHandling, valueType);
    default:
      A11_FAIL(
          "EMBEDDING MAP encoding requires integer keys, got: {}",
          mapVector->mapKeys()->type()->toString());
  }
}

ResolvedFeatures encodeEmbeddingFeatures(
    const velox::VectorPtr& vector,
    const FeatureSelection& featureIds,
    VectorRange range,
    encoder::NullHandling nullHandling,
    std::optional<encoder::TensorDtype> valueType) {
  switch (vector->typeKind()) {
    case velox::TypeKind::ROW:
      return encodeEmbeddingRowFeatures(
          vector, featureIds, range, nullHandling, valueType);
    case velox::TypeKind::MAP:
      return encodeEmbeddingMapFeatures(
          vector, featureIds, range, nullHandling, valueType);
    default:
      A11_FAIL(
          "EMBEDDING encoding requires ROW<ARRAY<T>...> or MAP<int, ARRAY<T>> input, got: {}",
          vector->type()->toString());
  }
}

} // namespace

TensorPtr encodeDenseEmbedding(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  const auto valueType = metadata.valueType().to_optional();
  // An ARRAY column is one feature.
  if (vector->typeKind() == velox::TypeKind::ARRAY) {
    A11_CHECK(
        outputFormat == encoder::FeatureOutputFormat::SINGLE,
        "EMBEDDING encoding of an ARRAY column supports only SINGLE "
        "outputFormat, got {}",
        static_cast<int>(outputFormat));
    return encodeEmbeddingChild(
        vector,
        RowRangesView::implicitOutputRows({&range, 1}),
        *metadata.nullHandling(),
        valueType);
  }

  auto features = encodeEmbeddingFeatures(
      vector, featureIds, range, *metadata.nullHandling(), valueType);

  switch (outputFormat) {
    case encoder::FeatureOutputFormat::LIST: {
      std::vector<TensorPtr> elements;
      elements.reserve(features.size());
      for (auto& [id, tensor] : features) {
        elements.push_back(std::move(tensor));
      }
      return std::make_shared<ListTensor>(
          std::move(elements), static_cast<int64_t>(range.size));
    }
    case encoder::FeatureOutputFormat::DICT:
      return std::make_shared<DictTensor<int64_t>>(
          std::move(features), static_cast<int64_t>(range.size));
    case encoder::FeatureOutputFormat::SINGLE: {
      A11_CHECK_EQ(
          features.size(),
          1,
          "Dense EMBEDDING SINGLE requires exactly 1 feature");
      return std::move(features[0].second);
    }
    default:
      A11_FAIL(
          "EMBEDDING encoding supports LIST, DICT, or SINGLE outputFormat, got {}",
          static_cast<int>(outputFormat));
  }
}

} // namespace facebook::a11::detail
