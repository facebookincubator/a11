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

#include "a11/encoder/TensorSchema.h"

#include <fmt/format.h>

#include "a11/Casts.h"
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"

namespace facebook::a11::detail {

namespace {

// How a size reads in toString(): its value, or `?` when dynamic.
std::string sizesName(const std::vector<std::optional<int64_t>>& sizes) {
  std::string result;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (i > 0) {
      result += ", ";
    }
    result += sizes[i].has_value() ? std::to_string(*sizes[i]) : "?";
  }
  return result;
}

std::string_view reprName(JaggedRepr repr) {
  return repr == JaggedRepr::Lengths ? "LENGTHS" : "OFFSETS";
}

// Whether `tensor`'s values are `valueType`, it has the schema's dimensions,
// and each fixed size is the tensor's.
bool denseValuesMatch(
    const at::Tensor& tensor,
    at::ScalarType valueType,
    const std::vector<std::optional<int64_t>>& sizes) {
  if (tensor.scalar_type() != valueType ||
      tensor.dim() != static_cast<int64_t>(sizes.size())) {
    return false;
  }
  for (size_t d = 0; d < sizes.size(); ++d) {
    if (sizes[d].has_value() && tensor.size(d) != *sizes[d]) {
      return false;
    }
  }
  return true;
}

} // namespace

// ---- DenseSchema -----------------------------------------------------------

DenseSchema::DenseSchema(
    at::ScalarType valueType,
    Companion companion,
    std::vector<std::optional<int64_t>> sizes,
    uint32_t batchDimension,
    at::ScalarType weightType)
    : valueType_{valueType},
      companion_{companion},
      sizes_{std::move(sizes)},
      batchDimension_{batchDimension},
      weightType_{weightType} {
  // A batch dimension within the dimensions, its size dynamic.
  A11_CHECK_LT(batchDimension_, sizes_.size(), "batch dimension out of range");
  A11_CHECK(
      !sizes_[batchDimension_].has_value(),
      "a dense schema's batch dimension is dynamic");

  // Weights' type exactly when it carries weights.
  A11_CHECK_EQ(
      companion_ == Companion::kWeights,
      weightType_ != at::ScalarType::Undefined,
      "a dense schema has a weight type exactly when it carries weights");
}

TensorShapePtr DenseSchema::shape() const {
  const auto numDimensions = static_cast<uint32_t>(sizes_.size());
  switch (companion_) {
    case Companion::kNone:
      return DENSE(numDimensions, batchDimension_);
    case Companion::kMask:
      return DENSE_MASKED(numDimensions, batchDimension_);
    case Companion::kWeights:
      return DENSE_WEIGHTED(numDimensions, batchDimension_);
  }
  A11_FAIL("Unknown dense companion");
}

bool DenseSchema::matches(const TensorBase& tensor) const {
  // The tensor class its companion makes it, and its batch dimension.
  const auto* dense = try_as<const DenseBaseTensor>(&tensor);
  if (dense == nullptr ||
      as<const DenseBaseShape>(dense->shape().get())->batchDimension() !=
          batchDimension_) {
    return false;
  }

  // Its values, and its companion's.
  switch (companion_) {
    case Companion::kNone:
      return is<const DenseTensor>(dense) &&
          denseValuesMatch(dense->tensor(), valueType_, sizes_);
    case Companion::kMask:
      return is<const DenseMaskedTensor>(dense) &&
          denseValuesMatch(dense->tensor(), valueType_, sizes_);
    case Companion::kWeights: {
      const auto* weighted = try_as<const DenseWeightedTensor>(dense);
      return weighted != nullptr &&
          denseValuesMatch(weighted->tensor(), valueType_, sizes_) &&
          weighted->weights().scalar_type() == weightType_;
    }
  }
  A11_FAIL("Unknown dense companion");
}

std::string DenseSchema::toString() const {
  switch (companion_) {
    case Companion::kNone:
      return fmt::format(
          "DENSE({}[{}], batchDim={})",
          c10::toString(valueType_),
          sizesName(sizes_),
          batchDimension_);
    case Companion::kMask:
      return fmt::format(
          "DENSE_MASKED({}[{}], batchDim={})",
          c10::toString(valueType_),
          sizesName(sizes_),
          batchDimension_);
    case Companion::kWeights:
      return fmt::format(
          "DENSE_WEIGHTED({}[{}], weights={}, batchDim={})",
          c10::toString(valueType_),
          sizesName(sizes_),
          c10::toString(weightType_),
          batchDimension_);
  }
  A11_FAIL("Unknown dense companion");
}

// ---- JaggedSchema ----------------------------------------------------------

JaggedSchema::JaggedSchema(
    TensorSchemaPtr values,
    JaggedRepr repr,
    at::ScalarType boundaryType)
    : values_{std::move(values)}, repr_{repr}, boundaryType_{boundaryType} {
  A11_CHECK(values_ != nullptr, "a jagged schema needs its values' schema");
}

TensorShapePtr JaggedSchema::shape() const {
  return JAGGED(values_->shape());
}

bool JaggedSchema::matches(const TensorBase& tensor) const {
  const auto* jagged = try_as<const JaggedTensor>(&tensor);
  return jagged != nullptr && jagged->repr() == repr_ &&
      jagged->boundaries().scalar_type() == boundaryType_ &&
      values_->matches(*jagged->values());
}

std::string JaggedSchema::toString() const {
  return fmt::format(
      "JAGGED({}, {} {})",
      values_->toString(),
      reprName(repr_),
      c10::toString(boundaryType_));
}

// ---- KeyedJaggedSchema -----------------------------------------------------

KeyedJaggedSchema::KeyedJaggedSchema(
    std::vector<std::string> keys,
    at::ScalarType indexType,
    TensorSchemaPtr values)
    : keys_{std::move(keys)},
      indexType_{indexType},
      values_{std::move(values)} {
  A11_CHECK(
      values_ != nullptr, "a keyed jagged schema needs its values' schema");
}

TensorShapePtr KeyedJaggedSchema::shape() const {
  return KEYED_JAGGED(values_->shape());
}

bool KeyedJaggedSchema::matches(const TensorBase& tensor) const {
  const auto* keyedJagged = try_as<const KeyedJaggedTensor>(&tensor);
  return keyedJagged != nullptr && keyedJagged->keys() == keys_ &&
      keyedJagged->lengths().scalar_type() == indexType_ &&
      keyedJagged->values() != nullptr &&
      values_->matches(*keyedJagged->values());
}

std::string KeyedJaggedSchema::toString() const {
  return fmt::format(
      "KEYED_JAGGED({}, keys={{{}}}, index={})",
      values_->toString(),
      fmt::join(keys_, ", "),
      c10::toString(indexType_));
}

// ---- DictSchema ------------------------------------------------------------

template <typename TKey>
TensorShapePtr DictSchema<TKey>::shape() const {
  std::vector<std::pair<TKey, TensorShapePtr>> shapes;
  shapes.reserve(entries_.size());
  for (const auto& [key, schema] : entries_) {
    shapes.emplace_back(key, schema->shape());
  }
  return DICT<TKey>(std::move(shapes));
}

template <typename TKey>
bool DictSchema<TKey>::matches(const TensorBase& tensor) const {
  // The same keys, in order.
  const auto* dict = try_as<const DictTensor<TKey>>(&tensor);
  if (dict == nullptr ||
      dict->size() != static_cast<int64_t>(entries_.size())) {
    return false;
  }

  // Each key's value.
  for (size_t i = 0; i < entries_.size(); ++i) {
    if (dict->keyAt(static_cast<int64_t>(i)) != entries_[i].first ||
        !entries_[i].second->matches(*dict->valueAt(static_cast<int64_t>(i)))) {
      return false;
    }
  }
  return true;
}

template <typename TKey>
std::string DictSchema<TKey>::toString() const {
  std::string result = fmt::format("DICT<{}>({{", KeyTypeTag<TKey>::value);
  for (size_t i = 0; i < entries_.size(); ++i) {
    if (i > 0) {
      result += ", ";
    }
    result += fmt::format(
        "{}: {}", entries_[i].first, entries_[i].second->toString());
  }
  return result + "})";
}

template class DictSchema<int64_t>;
template class DictSchema<std::string>;

// ---- ListSchema ------------------------------------------------------------

TensorShapePtr ListSchema::shape() const {
  std::vector<TensorShapePtr> shapes;
  shapes.reserve(elements_.size());
  for (const auto& schema : elements_) {
    shapes.push_back(schema->shape());
  }
  return LIST(std::move(shapes));
}

bool ListSchema::matches(const TensorBase& tensor) const {
  // As many elements.
  const auto* list = try_as<const ListTensor>(&tensor);
  if (list == nullptr || list->size() != elements_.size()) {
    return false;
  }

  // Each element.
  for (uint32_t i = 0; i < elements_.size(); ++i) {
    if (!elements_[i]->matches(*list->at(i))) {
      return false;
    }
  }
  return true;
}

std::string ListSchema::toString() const {
  std::string result = "LIST({";
  for (size_t i = 0; i < elements_.size(); ++i) {
    if (i > 0) {
      result += ", ";
    }
    result += elements_[i]->toString();
  }
  return result + "})";
}

// ---- DedupSchema -----------------------------------------------------------

DedupSchema::DedupSchema(TensorSchemaPtr values) : values_{std::move(values)} {
  A11_CHECK(values_ != nullptr, "a dedup schema needs its values' schema");
}

TensorShapePtr DedupSchema::shape() const {
  return DEDUP(values_->shape());
}

bool DedupSchema::matches(const TensorBase& tensor) const {
  const auto* dedup = try_as<const DedupTensor>(&tensor);
  return dedup != nullptr && values_->matches(*dedup->values());
}

std::string DedupSchema::toString() const {
  return fmt::format("DEDUP({})", values_->toString());
}

// ---- GenericNonTensorSchema ------------------------------------------------

TensorShapePtr GenericNonTensorSchema::shape() const {
  return GENERIC_NON_TENSOR();
}

bool GenericNonTensorSchema::matches(const TensorBase& tensor) const {
  return is<const GenericNonTensor>(&tensor);
}

std::string GenericNonTensorSchema::toString() const {
  return "GENERIC_NON_TENSOR";
}

} // namespace facebook::a11::detail
