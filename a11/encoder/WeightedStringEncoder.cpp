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

#include "a11/encoder/WeightedStringEncoder.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ATen/core/ivalue.h>

#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/FeatureKeyIndex.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataView.h"
#include "velox/type/StringView.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {

bool isWeightedStringMapType(const velox::Type& type) {
  if (type.kind() != velox::TypeKind::MAP) {
    return false;
  }
  const auto& mapType = type.asMap();
  return mapType.keyType()->kind() == velox::TypeKind::VARCHAR &&
      tryToScalarType(mapType.valueType()->kind()).has_value();
}

std::optional<at::ScalarType> missingWeightedStringWeightType(
    const velox::RowType& rowType) {
  for (velox::column_index_t childIdx = 0; childIdx < rowType.size();
       ++childIdx) {
    if (isWeightedStringMapType(*rowType.childAt(childIdx))) {
      return toScalarType(
          rowType.childAt(childIdx)->asMap().valueType()->kind());
    }
  }
  return std::nullopt;
}

namespace {

TensorPtr makeWeightedStringJagged(
    std::vector<c10::IValue> keyValues,
    at::Tensor weightTensor,
    at::Tensor boundaries,
    JaggedRepr repr) {
  const auto totalEntries = static_cast<int64_t>(keyValues.size());
  A11_CHECK_EQ(
      weightTensor.size(0),
      totalEntries,
      "Weighted string key and weight counts must match");
  auto keys = std::make_shared<GenericNonTensor>(
      std::move(keyValues), c10::StringType::get());
  auto weights = std::make_shared<DenseTensor>(std::move(weightTensor), 0);
  auto values = std::make_shared<ListTensor>(
      std::vector<TensorPtr>{std::move(keys), std::move(weights)},
      totalEntries);
  return std::make_shared<JaggedTensor>(
      std::move(values), std::move(boundaries), repr);
}

TensorPtr makeEmptyWeightedStringFeature(
    at::ScalarType weightType,
    int64_t numRows,
    JaggedRepr repr) {
  return makeWeightedStringJagged(
      {}, at::empty({0}, weightType), at::zeros({numRows}, at::kLong), repr);
}

// Encodes one feature's MAP<VARCHAR, scalar> entries at `rows` into
// JaggedTensor(ListTensor({GenericNonTensor(StringType), DenseTensor}),
// boundaries, repr), skipping pairs with a null key or null weight.
TensorPtr encodeWeightedStringMap(
    const velox::DecodedVector& decodedInner,
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedWeights,
    bool anyNulls,
    const RowRangesView& rows,
    JaggedRepr repr) {
  const auto* innerMap = decodedInner.base()->asChecked<velox::MapVector>();
  const auto* mapOffsets = innerMap->rawOffsets();
  const auto* mapSizes = innerMap->rawSizes();
  const auto weightType = toScalarType(decodedWeights.base()->typeKind());
  const bool identityMapping = decodedInner.isIdentityMapping();

  auto boundaries = at::empty({rows.numRows}, at::kLong);
  auto* boundariesData = boundaries.data_ptr<int64_t>();
  std::vector<VectorRange> entryRanges;

  auto countNonNullPairs = [&](vector_size_t offset, vector_size_t size) {
    if (!anyNulls) {
      return static_cast<int64_t>(size);
    }
    int64_t count = 0;
    for (vector_size_t j = offset; j < offset + size; ++j) {
      if (!decodedKeys.isNullAt(j) && !decodedWeights.isNullAt(j)) {
        ++count;
      }
    }
    return count;
  };

  auto appendMapAt = [&](vector_size_t pos) -> int64_t {
    if (decodedInner.isNullAt(pos)) {
      return 0;
    }
    const auto mapIdx = identityMapping ? pos : decodedInner.index(pos);
    const auto size = mapSizes[mapIdx];
    if (size <= 0) {
      return 0;
    }
    const auto offset = mapOffsets[mapIdx];
    entryRanges.push_back({offset, size});
    return countNonNullPairs(offset, size);
  };

  int64_t totalEntries = 0;
  const bool emitLengths = repr == JaggedRepr::Lengths;
  if (rows.outputRowIds.has_value()) {
    const auto outputRowIds = *rows.outputRowIds;
    size_t entry = 0;
    for (vector_size_t outRow = 0; outRow < rows.numRows; ++outRow) {
      int64_t rowCount = 0;
      while (entry < outputRowIds.size() && outputRowIds[entry] == outRow) {
        rowCount += appendMapAt(rows.ranges[entry].offset);
        ++entry;
      }
      boundariesData[outRow] = emitLengths ? rowCount : totalEntries;
      totalEntries += rowCount;
    }
  } else {
    vector_size_t outRow = 0;
    for (const auto& range : rows.ranges) {
      for (vector_size_t i = 0; i < range.size; ++i, ++outRow) {
        const int64_t rowCount = appendMapAt(range.offset + i);
        boundariesData[outRow] = emitLengths ? rowCount : totalEntries;
        totalEntries += rowCount;
      }
    }
  }

  if (totalEntries == 0) {
    return makeWeightedStringJagged(
        {}, at::empty({0}, weightType), std::move(boundaries), repr);
  }

  std::vector<c10::IValue> keyValues;
  keyValues.reserve(static_cast<size_t>(totalEntries));
  at::Tensor weightTensor;
  if (!anyNulls) {
    for (const auto& entryRange : entryRanges) {
      const auto end = entryRange.offset + entryRange.size;
      for (vector_size_t j = entryRange.offset; j < end; ++j) {
        const auto sv = decodedKeys.valueAt<velox::StringView>(j);
        keyValues.emplace_back(std::string(sv.data(), sv.size()));
      }
    }
    weightTensor = flattenDecodedVector(
        {totalEntries}, entryRanges, NeverNull{}, decodedWeights);
  } else {
    auto isNullPair = [&](vector_size_t j) {
      return decodedKeys.isNullAt(j) || decodedWeights.isNullAt(j);
    };
    for (const auto& entryRange : entryRanges) {
      const auto end = entryRange.offset + entryRange.size;
      for (vector_size_t j = entryRange.offset; j < end; ++j) {
        if (!isNullPair(j)) {
          const auto sv = decodedKeys.valueAt<velox::StringView>(j);
          keyValues.emplace_back(std::string(sv.data(), sv.size()));
        }
      }
    }
    weightTensor = flattenDecodedVector(
        {totalEntries}, entryRanges, isNullPair, decodedWeights);
  }

  return makeWeightedStringJagged(
      std::move(keyValues),
      std::move(weightTensor),
      std::move(boundaries),
      repr);
}

TensorPtr encodeWeightedStringSingleMap(
    const velox::VectorPtr& vector,
    VectorRange range,
    JaggedRepr repr) {
  A11_CHECK(
      isWeightedStringMapType(*vector->type()),
      "Weighted string SINGLE MAP encoding requires MAP<VARCHAR, scalar>, "
      "got {}",
      vector->type()->toString());
  velox::DecodedVector decoded(*vector);
  const auto* innerMap = decoded.base()->asChecked<velox::MapVector>();
  velox::DecodedVector decodedKeys(*innerMap->mapKeys());
  velox::DecodedVector decodedWeights(*innerMap->mapValues());
  const bool anyNulls = decodedWeights.hasNulls() || decodedKeys.hasNulls();
  return encodeWeightedStringMap(
      decoded,
      decodedKeys,
      decodedWeights,
      anyNulls,
      RowRangesView::implicitOutputRows(
          std::span<const VectorRange>{&range, 1}),
      repr);
}

TensorPtr encodeWeightedStringOuterMap(
    const velox::VectorPtr& vector,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range,
    JaggedRepr repr) {
  A11_CHECK(
      featureIds.hasIds(),
      "Weighted string MAP encoding requires explicit featureIds");
  const auto& mapType = vector->type()->asMap();
  const auto outerKeyKind = mapType.keyType()->kind();
  A11_CHECK(
      isIdKind(outerKeyKind),
      "Weighted string MAP encoding requires INTEGER or BIGINT keys, got {}",
      mapType.keyType()->toString());
  A11_CHECK(
      isWeightedStringMapType(*mapType.valueType()),
      "Weighted string MAP encoding requires MAP<VARCHAR, scalar> values, "
      "got {}",
      mapType.valueType()->toString());

  if (featureIds.ids().empty()) {
    A11_CHECK(
        outputFormat != encoder::FeatureOutputFormat::SINGLE,
        "Weighted string MAP SINGLE encoding requires exactly one featureId");
    return wrapEntries({}, outputFormat, static_cast<int64_t>(range.size));
  }

  velox::DecodedVector decoded(*vector);
  const auto* outerMap = decoded.base()->asChecked<velox::MapVector>();
  const auto& ids = featureIds.ids();
  const auto numFeatures = static_cast<int64_t>(ids.size());
  const FeatureKeyIndex featureIdToIdx(ids);

  velox::DecodedVector decodedOuterKeys(*outerMap->mapKeys());
  velox::DecodedVector decodedInner(*outerMap->mapValues());
  const bool outerKeysHaveNulls = decodedOuterKeys.hasNulls();
  const bool innerHasNulls = decodedInner.hasNulls();

  std::vector<RowRanges> perFeatureRanges;
  const std::span<const VectorRange> rangesSpan{&range, 1};
  if (outerKeyKind == velox::TypeKind::INTEGER) {
    collectPerFeatureRangesInto<int32_t>(
        decoded,
        decodedOuterKeys,
        outerKeysHaveNulls,
        decodedInner,
        innerHasNulls,
        featureIdToIdx,
        numFeatures,
        rangesSpan,
        perFeatureRanges);
  } else {
    collectPerFeatureRangesInto<int64_t>(
        decoded,
        decodedOuterKeys,
        outerKeysHaveNulls,
        decodedInner,
        innerHasNulls,
        featureIdToIdx,
        numFeatures,
        rangesSpan,
        perFeatureRanges);
  }

  const auto* innerMap = decodedInner.base()->asChecked<velox::MapVector>();
  velox::DecodedVector decodedKeys(*innerMap->mapKeys());
  velox::DecodedVector decodedWeights(*innerMap->mapValues());
  const bool anyNulls = decodedWeights.hasNulls() || decodedKeys.hasNulls();

  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    entries.emplace_back(
        ids[i],
        encodeWeightedStringMap(
            decodedInner,
            decodedKeys,
            decodedWeights,
            anyNulls,
            perFeatureRanges[i],
            repr));
  }
  return wrapEntries(
      std::move(entries), outputFormat, static_cast<int64_t>(range.size));
}

TensorPtr encodeWeightedStringRow(
    const velox::VectorPtr& vector,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range,
    JaggedRepr repr) {
  velox::DecodedVector decodedRow(*vector);
  const auto* rowVector = decodedRow.base()->asChecked<velox::RowVector>();
  const auto& rowType = rowVector->type()->asRow();
  auto resolved = featureIds.resolveFeatureIds(rowType);

  if (resolved.featureIds.empty()) {
    A11_CHECK(
        outputFormat != encoder::FeatureOutputFormat::SINGLE,
        "Weighted string ROW SINGLE encoding requires exactly one feature");
    return wrapEntries({}, outputFormat, static_cast<int64_t>(range.size));
  }

  RowRanges rowStorage;
  const auto outputRows = collectOutputRows(
      rowStorage, decodedRow, std::span<const VectorRange>{&range, 1});
  std::optional<at::ScalarType> missingWeightType;

  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(resolved.featureIds.size());
  for (size_t f = 0; f < resolved.featureIds.size(); ++f) {
    const auto childIdx = resolved.childIndices[f];
    if (!childIdx.has_value()) {
      if (!missingWeightType.has_value()) {
        missingWeightType = missingWeightedStringWeightType(rowType);
        A11_CHECK(
            missingWeightType.has_value(),
            "Weighted string ROW encoding cannot infer weight type for "
            "missing feature {}: ROW has no MAP<VARCHAR, scalar> child",
            resolved.featureIds[f]);
      }
      entries.emplace_back(
          resolved.featureIds[f],
          makeEmptyWeightedStringFeature(
              *missingWeightType, static_cast<int64_t>(range.size), repr));
      continue;
    }

    const auto& child = rowVector->childAt(*childIdx);
    A11_CHECK(
        isWeightedStringMapType(*child->type()),
        "Weighted string ROW encoding requires MAP<VARCHAR, scalar> children, "
        "but feature {} child '{}' has type {}",
        resolved.featureIds[f],
        rowType.nameOf(*childIdx),
        child->type()->toString());
    velox::DecodedVector decodedInner(*child);
    const auto* innerMap = decodedInner.base()->asChecked<velox::MapVector>();
    velox::DecodedVector decodedKeys(*innerMap->mapKeys());
    velox::DecodedVector decodedWeights(*innerMap->mapValues());
    const bool anyNulls = decodedWeights.hasNulls() || decodedKeys.hasNulls();
    entries.emplace_back(
        resolved.featureIds[f],
        encodeWeightedStringMap(
            decodedInner,
            decodedKeys,
            decodedWeights,
            anyNulls,
            outputRows,
            repr));
  }
  return wrapEntries(
      std::move(entries), outputFormat, static_cast<int64_t>(range.size));
}

} // namespace

TensorPtr encodeJaggedWeightedString(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  A11_CHECK(
      jagged.valueEncoding().has_value() &&
          encoder::MetadataView{*jagged.valueEncoding()}.isWeightedString(),
      "encodeJaggedWeightedString requires weighted_string valueEncoding");
  A11_CHECK(
      !deduplicatesIds(jagged),
      "Weighted string jagged encoding does not support deduplicateFeatureIds");
  A11_CHECK(
      outputFormat != encoder::FeatureOutputFormat::COMBINED,
      "Weighted string jagged encoding does not support COMBINED output");

  const auto repr = boundaryRepr(jagged);
  const auto& type = *vector->type();
  if (type.kind() == velox::TypeKind::ROW) {
    return encodeWeightedStringRow(
        vector, outputFormat, featureIds, range, repr);
  }
  A11_CHECK(
      type.kind() == velox::TypeKind::MAP,
      "Weighted string jagged encoding requires MAP or ROW input, got {}",
      type.toString());
  if (outputFormat == encoder::FeatureOutputFormat::SINGLE &&
      !featureIds.hasIds()) {
    return encodeWeightedStringSingleMap(vector, range, repr);
  }
  return encodeWeightedStringOuterMap(
      vector, outputFormat, featureIds, range, repr);
}

} // namespace facebook::a11::detail
