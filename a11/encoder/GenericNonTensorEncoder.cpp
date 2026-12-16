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

#include "a11/encoder/GenericNonTensorEncoder.h"

#include <optional>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>

#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/RecursiveIValueEncoder.h"
#include "a11/encoder/TensorEncoder.h"

#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {

namespace {

GenericNonTensorPtr encodeFlatStrings(
    const velox::DecodedVector& decoded,
    VectorRange range) {
  std::vector<c10::IValue> values;
  values.reserve(range.size);
  for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
    if (decoded.isNullAt(i)) {
      values.emplace_back();
    } else {
      auto sv = decoded.valueAt<velox::StringView>(i);
      values.emplace_back(std::string(sv.data(), sv.size()));
    }
  }
  return std::make_shared<GenericNonTensor>(std::move(values));
}

using GenericFeatureColumns = std::vector<std::vector<c10::IValue>>;

GenericFeatureColumns makeGenericFeatureColumns(
    size_t numFeatures,
    vector_size_t batchSize) {
  return GenericFeatureColumns(
      numFeatures, std::vector<c10::IValue>(static_cast<size_t>(batchSize)));
}

TensorPtr makeGenericFeatureTensor(
    const std::vector<int64_t>& featureIds,
    GenericFeatureColumns columns,
    encoder::FeatureOutputFormat outputFormat,
    vector_size_t batchSize) {
  A11_CHECK_EQ(
      featureIds.size(),
      columns.size(),
      "GenericNonTensor feature/value count mismatch");
  std::vector<TensorPtr> values;
  values.reserve(featureIds.size());
  for (size_t i = 0; i < featureIds.size(); ++i) {
    values.push_back(
        std::make_shared<GenericNonTensor>(std::move(columns.at(i))));
  }

  // The root batch size is explicit because an empty feature projection has
  // no child from which either container could infer it.
  if (outputFormat == encoder::FeatureOutputFormat::LIST) {
    return std::make_shared<ListTensor>(
        std::move(values), static_cast<int64_t>(batchSize));
  }

  A11_CHECK_EQ(
      fmt::underlying(outputFormat),
      fmt::underlying(encoder::FeatureOutputFormat::DICT),
      "GenericNonTensor feature collection requires DICT or LIST output");
  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(featureIds.size());
  for (size_t i = 0; i < featureIds.size(); ++i) {
    entries.emplace_back(featureIds[i], std::move(values.at(i)));
  }
  return std::make_shared<DictTensor<int64_t>>(
      std::move(entries), static_cast<int64_t>(batchSize));
}

bool isStringArray(const velox::Type& type) {
  return type.kind() == velox::TypeKind::ARRAY &&
      type.asArray().elementType()->kind() == velox::TypeKind::VARCHAR;
}

// Reads the value of a selected feature at a position of a MAP's values or of
// a ROW's child: a VARCHAR as a string, an ARRAY<VARCHAR> (multi-valued
// text) as a List[Optional[str]] whose null elements are None. Both match the
// legacy converter's populateTextFeatures_ for STRING and STRING_LIST values.
class GenericFeatureValueReader {
 public:
  GenericFeatureValueReader(
      const velox::BaseVector& values,
      std::string_view context)
      : decoded_{values} {
    if (values.typeKind() == velox::TypeKind::VARCHAR) {
      return;
    }
    A11_CHECK(
        isStringArray(*values.type()),
        "{} requires VARCHAR or ARRAY<VARCHAR> values, got {}",
        context,
        values.type()->toString());
    arrays_ = decoded_.base()->asChecked<velox::ArrayVector>();
    elements_.emplace(*arrays_->elements());
  }

  bool isNullAt(vector_size_t index) const {
    return decoded_.isNullAt(index);
  }

  c10::IValue valueAt(vector_size_t index) const {
    if (arrays_ == nullptr) {
      auto value = decoded_.valueAt<velox::StringView>(index);
      return std::string(value.data(), value.size());
    }
    const auto arrayIndex = decoded_.index(index);
    const auto offset = arrays_->offsetAt(arrayIndex);
    const auto size = arrays_->sizeAt(arrayIndex);
    c10::List<std::optional<std::string>> strings;
    strings.reserve(size);
    for (auto i = offset; i < offset + size; ++i) {
      if (elements_->isNullAt(i)) {
        strings.emplace_back(std::nullopt);
      } else {
        auto element = elements_->valueAt<velox::StringView>(i);
        strings.emplace_back(std::string(element.data(), element.size()));
      }
    }
    return strings;
  }

 private:
  velox::DecodedVector decoded_;
  const velox::ArrayVector* arrays_{nullptr};
  std::optional<velox::DecodedVector> elements_;
};

template <typename TKey>
TensorPtr encodeSelectedMapValues(
    const velox::DecodedVector& decoded,
    const std::vector<int64_t>& featureIds,
    encoder::FeatureOutputFormat outputFormat,
    VectorRange range) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  const GenericFeatureValueReader values(
      *mapVector->mapValues(),
      "GenericNonTensor selected-feature MAP encoding");

  auto columns = makeGenericFeatureColumns(featureIds.size(), range.size);
  folly::F14FastMap<int64_t, size_t> featureToColumn;
  featureToColumn.reserve(featureIds.size());
  for (size_t i = 0; i < featureIds.size(); ++i) {
    featureToColumn.emplace(featureIds[i], i);
  }

  velox::DecodedVector decodedKeys(*mapVector->mapKeys());
  const bool mapIdentityMapping = decoded.isIdentityMapping();
  for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
    if (decoded.isNullAt(i)) {
      continue;
    }
    const auto outputRow = static_cast<size_t>(i - range.offset);
    const auto mapIdx = mapIdentityMapping ? i : decoded.index(i);
    const auto mapOffset = mapVector->offsetAt(mapIdx);
    const auto mapSize = mapVector->sizeAt(mapIdx);
    for (vector_size_t j = mapOffset;
         j < mapOffset + static_cast<vector_size_t>(mapSize);
         ++j) {
      // Legacy text map semantics treat null keys and null values as absent
      // entries. In particular, a trailing null duplicate must not erase an
      // earlier non-null value.
      if (decodedKeys.isNullAt(j) || values.isNullAt(j)) {
        continue;
      }
      const auto key = static_cast<int64_t>(decodedKeys.valueAt<TKey>(j));
      auto feature = featureToColumn.find(key);
      if (feature == featureToColumn.end()) {
        continue;
      }
      columns[feature->second][outputRow] = values.valueAt(j);
    }
  }
  return makeGenericFeatureTensor(
      featureIds, std::move(columns), outputFormat, range.size);
}

TensorPtr encodeSelectedMapValues(
    const velox::DecodedVector& decoded,
    const std::vector<int64_t>& featureIds,
    encoder::FeatureOutputFormat outputFormat,
    VectorRange range) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  switch (mapVector->mapKeys()->typeKind()) {
    case velox::TypeKind::INTEGER:
      return encodeSelectedMapValues<int32_t>(
          decoded, featureIds, outputFormat, range);
    case velox::TypeKind::BIGINT:
      return encodeSelectedMapValues<int64_t>(
          decoded, featureIds, outputFormat, range);
    default:
      A11_FAIL(
          "GenericNonTensor selected-feature MAP encoding requires INTEGER or BIGINT "
          "keys, got {}",
          static_cast<int>(mapVector->mapKeys()->typeKind()));
  }
}

TensorPtr encodeSelectedRowValues(
    const velox::DecodedVector& decoded,
    const FeatureSelection& featureIds,
    encoder::FeatureOutputFormat outputFormat,
    VectorRange range) {
  const auto* rowVector = decoded.base()->asChecked<velox::RowVector>();
  auto resolved = featureIds.resolveFeatureIds(*rowVector->type());
  auto columns =
      makeGenericFeatureColumns(resolved.childIndices.size(), range.size);
  const bool rowIdentityMapping = decoded.isIdentityMapping();

  for (size_t feature = 0; feature < resolved.childIndices.size(); ++feature) {
    const auto childIdx = resolved.childIndices[feature];
    if (!childIdx.has_value()) {
      continue;
    }
    const GenericFeatureValueReader values(
        *rowVector->childAt(*childIdx),
        fmt::format(
            "GenericNonTensor selected-feature ROW encoding of feature {}",
            resolved.featureIds[feature]));
    for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
      if (decoded.isNullAt(i)) {
        continue;
      }
      const auto rowIdx = rowIdentityMapping ? i : decoded.index(i);
      if (values.isNullAt(rowIdx)) {
        continue;
      }
      columns.at(feature).at(static_cast<size_t>(i - range.offset)) =
          values.valueAt(rowIdx);
    }
  }

  return makeGenericFeatureTensor(
      resolved.featureIds, std::move(columns), outputFormat, range.size);
}

// Selects the configured features of a MAP or ROW into a DICT or LIST.
TensorPtr encodeSelectedFeatures(
    const velox::VectorPtr& vector,
    const FeatureSelection& featureIds,
    encoder::FeatureOutputFormat outputFormat,
    VectorRange range) {
  A11_CHECK(
      featureIds.hasIds(),
      "GenericNonTensor feature selection requires explicit featureIds");
  const auto& selectedFeatureIds = featureIds.ids();
  folly::F14FastSet<int64_t> uniqueFeatureIds;
  uniqueFeatureIds.reserve(selectedFeatureIds.size());
  for (auto featureId : selectedFeatureIds) {
    A11_CHECK(
        uniqueFeatureIds.insert(featureId).second,
        "GenericNonTensor feature selection has duplicate configured "
        "featureId {}",
        featureId);
  }
  velox::DecodedVector decoded(*vector);
  A11_CHECK(
      decoded.base() != nullptr,
      "GenericNonTensor feature selection requires MAP or ROW input");
  switch (decoded.base()->typeKind()) {
    case velox::TypeKind::MAP:
      return encodeSelectedMapValues(
          decoded, selectedFeatureIds, outputFormat, range);
    case velox::TypeKind::ROW:
      return encodeSelectedRowValues(decoded, featureIds, outputFormat, range);
    default:
      A11_FAIL(
          "GenericNonTensor feature selection requires MAP<INTEGER|BIGINT, V> "
          "or ROW<V...> input with V VARCHAR or ARRAY<VARCHAR>, got {}",
          static_cast<int>(decoded.base()->typeKind()));
  }
}

} // namespace

bool isGenericFeatureValueType(const velox::Type& type) {
  return type.kind() == velox::TypeKind::VARCHAR || isStringArray(type);
}

TensorPtr encodeGenericNonTensor(
    const velox::VectorPtr& vector,
    const encoder::GenericNonTensorMetadata& /*metadata*/,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  switch (outputFormat) {
    case encoder::FeatureOutputFormat::SINGLE: {
      if (featureIds.hasIds()) {
        // One configured feature of a MAP or ROW, returned unwrapped, as the
        // dense encoder does for SINGLE over a MAP.
        A11_CHECK_EQ(
            featureIds.ids().size(),
            1,
            "GenericNonTensor SINGLE encoding selects exactly one featureId");
        return unwrapSingleFeature(
            encodeSelectedFeatures(
                vector, featureIds, encoder::FeatureOutputFormat::DICT, range),
            "GenericNonTensor");
      }
      velox::DecodedVector decoded(*vector);
      const auto* base = decoded.base();
      A11_CHECK(
          base != nullptr && base->typeKind() == velox::TypeKind::VARCHAR,
          "GenericNonTensor SINGLE encoding requires VARCHAR input, got {}",
          vector->type()->toString());
      return encodeFlatStrings(decoded, range);
    }

    case encoder::FeatureOutputFormat::DICT:
    case encoder::FeatureOutputFormat::LIST:
      A11_CHECK(
          featureIds.hasIds(),
          "GenericNonTensor DICT/LIST encoding requires explicit featureIds");
      return encodeSelectedFeatures(vector, featureIds, outputFormat, range);

    default:
      A11_FAIL(
          "GenericNonTensor encoding only supports SINGLE, DICT, or LIST "
          "outputFormat, got {}",
          static_cast<int>(outputFormat));
  }
}

TensorPtr encodePassthrough(
    const velox::VectorPtr& vector,
    const encoder::PassthroughMetadata& /*metadata*/,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  A11_CHECK(
      outputFormat == encoder::FeatureOutputFormat::SINGLE,
      "Passthrough encoding only supports SINGLE outputFormat, got {}",
      static_cast<int>(outputFormat));
  A11_CHECK(
      !featureIds.hasIds() && !featureIds.hasNameMappings(),
      "Passthrough encoding does not support feature selectors");
  return encodeRecursiveIValues(vector, range);
}

} // namespace facebook::a11::detail
