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

#include "a11/encoder/FeatureBinding.h"

#include <algorithm>
#include <string>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "a11/Exceptions.h"
#include "a11/encoder/MetadataView.h"
#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::detail {

namespace {

// How a feature's kind reads in an error.
std::string_view featureValuesName(FeatureValues values) {
  switch (values) {
    case FeatureValues::kArrays:
      return "arrays";
    case FeatureValues::kScalars:
      return "scalars";
    case FeatureValues::kOpaque:
      return "an OPAQUE payload";
    case FeatureValues::kRows:
      return "a ROW";
  }
  A11_FAIL("Unknown feature values");
}

// What a feature binds as: its element type, its kind, and the type of its
// elements' weights, Undefined when they carry none.
struct BoundFeature {
  at::ScalarType scalarType;
  FeatureValues values;
  at::ScalarType weightType{at::ScalarType::Undefined};
};

// How a feature's types read in an error: its elements' type, and the weights'
// when its elements carry them.
std::string featureTypeName(const BoundFeature& feature) {
  if (feature.weightType != at::ScalarType::Undefined) {
    return fmt::format(
        "{} to {}",
        c10::toString(feature.scalarType),
        c10::toString(feature.weightType));
  }
  return c10::toString(feature.scalarType);
}

// The kind of vector an ARRAY feature reads: an ARRAY, or a MAP when its
// arrays are the map's keys weighted by its values.
velox::TypeKind arrayKind(const FeatureBindingRules& rules) {
  return rules.weights == ArrayWeights::kNone ? velox::TypeKind::ARRAY
                                              : velox::TypeKind::MAP;
}

// Whether `type` is an ARRAY of ROW<K, V> pairs.
bool isArrayOfPairs(const velox::Type& type) {
  return type.kind() == velox::TypeKind::ARRAY &&
      type.childAt(0)->kind() == velox::TypeKind::ROW &&
      type.childAt(0)->size() >= 2;
}

// Whether an ARRAY feature can read `type`: of arrayKind(), or an ARRAY of
// pairs under kPairs, and with ARRAY elements when its elements are arrays.
bool readsArraysFrom(
    const velox::Type& type,
    const FeatureBindingRules& rules) {
  if (rules.weights == ArrayWeights::kPairs && isArrayOfPairs(type)) {
    return true;
  }
  return type.kind() == arrayKind(rules) &&
      (rules.elements == ArrayElements::kScalars ||
       type.childAt(0)->kind() == velox::TypeKind::ARRAY);
}

// How the type an ARRAY feature reads names in an error.
std::string_view arrayTypeName(const FeatureBindingRules& rules) {
  if (rules.elements == ArrayElements::kArrays) {
    return "ARRAY<ARRAY>";
  }
  if (rules.weights == ArrayWeights::kPairs) {
    return "MAP or ARRAY<ROW<K, V>>";
  }
  return velox::TypeKindName::toName(arrayKind(rules));
}

// An ARRAY feature's types from the type of what it reads: an ARRAY's element
// type, its elements' when they are arrays, or a MAP's or ARRAY of pairs' key
// and weight types.
BoundFeature arrayFeature(
    const velox::Type& type,
    const FeatureBindingRules& rules) {
  // Arrays of arrays: the inner arrays' element type.
  if (rules.elements == ArrayElements::kArrays) {
    return {
        toScalarType(type.childAt(0)->childAt(0)->kind()),
        FeatureValues::kArrays};
  }

  // Keys weighted by values: a MAP's, or an ARRAY of pairs' fields. Else an
  // ARRAY's elements.
  if (rules.weights != ArrayWeights::kNone) {
    const auto& pair = isArrayOfPairs(type) ? *type.childAt(0) : type;
    return {
        toScalarType(pair.childAt(0)->kind()),
        FeatureValues::kArrays,
        toScalarType(pair.childAt(1)->kind())};
  }
  return {toScalarType(type.childAt(0)->kind()), FeatureValues::kArrays};
}

// The type of the ROW's scalar child `childIdx`.
at::ScalarType childScalarType(
    const velox::RowType& rowType,
    velox::column_index_t childIdx,
    std::string_view context) {
  const auto& childType = rowType.childAt(childIdx);
  const auto scalarType = tryToScalarType(childType->kind());
  A11_CHECK(
      scalarType.has_value(),
      "{} encoding requires scalar children, but child '{}' has type {}",
      context,
      rowType.nameOf(childIdx),
      childType->toString());
  return *scalarType;
}

// The ROW's ROW child `childIdx`, as feature `featureId`, which has no type of
// its own.
BoundFeature rowFeature(
    int64_t featureId,
    const velox::RowType& rowType,
    velox::column_index_t childIdx,
    std::string_view context) {
  const auto& childType = rowType.childAt(childIdx);
  A11_CHECK(
      childType->kind() == velox::TypeKind::ROW,
      "{} encoding requires ROW children, but feature {} child '{}' has type {}",
      context,
      featureId,
      rowType.nameOf(childIdx),
      childType->toString());
  return {at::ScalarType::Undefined, FeatureValues::kRows};
}

// How a ROW binds its present child `childIdx` as feature `featureId`: as an
// OPAQUE payload where the rules allow one, else as the rules' values, of the
// child's types.
BoundFeature bindChild(
    int64_t featureId,
    const velox::RowType& rowType,
    velox::column_index_t childIdx,
    const FeatureBindingRules& rules) {
  // An OPAQUE payload: only its encoder knows its types.
  const bool opaqueAllowed = rules.opaqueChildren == OpaqueChildren::kAllowed;
  const auto& childType = rowType.childAt(childIdx);
  if (opaqueAllowed && childType->kind() == velox::TypeKind::OPAQUE) {
    return {at::ScalarType::Undefined, FeatureValues::kOpaque};
  }

  // Arrays need a child they can read, or an OPAQUE one where the rules allow
  // it.
  A11_CHECK(
      rules.values != FeatureValues::kArrays ||
          readsArraysFrom(*childType, rules),
      "{} encoding requires {}{} children, but feature {} child '{}' has type "
      "{}",
      rules.context,
      arrayTypeName(rules),
      opaqueAllowed ? " or OPAQUE" : "",
      featureId,
      rowType.nameOf(childIdx),
      childType->toString());

  // Arrays: their types from the child. A ROW: no type of its own. Anything
  // else: the rules' values.
  if (rules.values == FeatureValues::kArrays) {
    return arrayFeature(*childType, rules);
  }
  if (rules.values == FeatureValues::kRows) {
    return rowFeature(featureId, rowType, childIdx, rules.context);
  }
  return {childScalarType(rowType, childIdx, rules.context), rules.values};
}

// The element type of a feature missing from the ROW under kAgreed: it has no
// ARRAY to take one from, so it takes the other features', which must agree.
at::ScalarType agreedScalarType(
    const velox::RowType& rowType,
    std::string_view context) {
  std::optional<at::ScalarType> scalarType;
  for (const auto& childType : rowType.children()) {
    if (childType->kind() == velox::TypeKind::ARRAY) {
      const auto elementType = toScalarType(childType->childAt(0)->kind());
      A11_CHECK(
          !scalarType.has_value() || *scalarType == elementType,
          "{} ROW encoding requires homogeneous ARRAY child scalar types when "
          "metadata references missing features",
          context);
      scalarType = elementType;
    }
  }
  return scalarType.value_or(at::kFloat);
}

// The child a feature missing from the ROW takes its types from under
// kFirstArray and kFirstArrayElseFloat: the first requested child its arrays
// can be read from, else the ROW's first such child; nullptr when there is
// none.
const velox::Type* firstArrayChild(
    const velox::RowType& rowType,
    const std::vector<std::optional<velox::column_index_t>>& childIndices,
    const FeatureBindingRules& rules) {
  // A requested child.
  for (const auto& childIdx : childIndices) {
    if (childIdx.has_value() &&
        readsArraysFrom(*rowType.childAt(*childIdx), rules)) {
      return rowType.childAt(*childIdx).get();
    }
  }

  // Any child.
  for (const auto& childType : rowType.children()) {
    if (readsArraysFrom(*childType, rules)) {
      return childType.get();
    }
  }
  return nullptr;
}

// The types a feature missing from the ROW takes under kFirstArray and
// kFirstArrayElseFloat: firstArrayChild()'s, else float under
// kFirstArrayElseFloat and an error under kFirstArray.
BoundFeature firstArrayFeature(
    const velox::RowType& rowType,
    const std::vector<std::optional<velox::column_index_t>>& childIndices,
    const FeatureBindingRules& rules) {
  // The first child the arrays can be read from.
  if (const auto* childType = firstArrayChild(rowType, childIndices, rules)) {
    return arrayFeature(*childType, rules);
  }

  // None: float, or an error naming what was needed.
  const auto typeName = arrayTypeName(rules);
  A11_CHECK(
      rules.missingType == MissingFeatureType::kFirstArrayElseFloat,
      "{} encoding needs at least one {} child to infer the {} for empty "
      "tensors when requested featureIds are missing; no {} child found in "
      "ROW type: {}",
      rules.context,
      typeName,
      rules.weights != ArrayWeights::kNone ? "key and weight types"
                                           : "element type",
      typeName,
      rowType.toString());
  return {at::kFloat, rules.values};
}

// The types a feature missing from the ROW takes under `rules`.
BoundFeature missingFeature(
    const velox::RowType& rowType,
    const std::vector<std::optional<velox::column_index_t>>& childIndices,
    const FeatureBindingRules& rules) {
  switch (rules.missingType) {
    case MissingFeatureType::kAgreed:
      return {agreedScalarType(rowType, rules.context), rules.values};
    case MissingFeatureType::kFirstArray:
    case MissingFeatureType::kFirstArrayElseFloat:
      return firstArrayFeature(rowType, childIndices, rules);
    case MissingFeatureType::kFirstChild:
      A11_CHECK_GT(rowType.size(), 0, "{} ROW has no children", rules.context);
      return {childScalarType(rowType, 0, rules.context), rules.values};
    case MissingFeatureType::kFloat:
      return {at::kFloat, rules.values};
    case MissingFeatureType::kRejected:
      A11_FAIL("{} encoding takes no missing feature", rules.context);
  }
  A11_FAIL("Unknown missing feature type");
}

constexpr FeatureBindingRules kEmbeddingRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kScalars,
    .missingType = MissingFeatureType::kAgreed,
    .nonFeatureChildren = NonFeatureChildren::kSkipped,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kRejected,
    .repeatedKeys = RepeatedKeys::kRejected,
    .context = "EMBEDDING"};

constexpr FeatureBindingRules kEventEmbeddingRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kArrays,
    .missingType = MissingFeatureType::kRejected,
    .nonFeatureChildren = NonFeatureChildren::kSkipped,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kRejected,
    .repeatedKeys = RepeatedKeys::kRejected,
    .context = "Jagged EMBEDDING"};

constexpr FeatureBindingRules kDenseRules{
    .values = FeatureValues::kScalars,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kScalars,
    .missingType = MissingFeatureType::kFirstChild,
    .nonFeatureChildren = NonFeatureChildren::kRejected,
    .duplicateIds = DuplicateFeatureIds::kLastWins,
    .opaqueChildren = OpaqueChildren::kRejected,
    .repeatedKeys = RepeatedKeys::kEachRead,
    .context = "Dense"};

constexpr FeatureBindingRules kJaggedRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kScalars,
    .missingType = MissingFeatureType::kFirstArray,
    .nonFeatureChildren = NonFeatureChildren::kSkipped,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kAllowed,
    .repeatedKeys = RepeatedKeys::kEachRead,
    .context = "Jagged FLAT"};

constexpr FeatureBindingRules kJaggedWeightedRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kMapValues,
    .elements = ArrayElements::kScalars,
    .missingType = MissingFeatureType::kFirstArray,
    .nonFeatureChildren = NonFeatureChildren::kSkipped,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kAllowed,
    .repeatedKeys = RepeatedKeys::kEachRead,
    .context = "Jagged FLAT_WEIGHTED"};

// A weighted KeyedJaggedTensor's: as a FLAT_WEIGHTED column's, but its
// features may also be ARRAY<ROW<K, V>> pairs, as its encode() reads them.
constexpr FeatureBindingRules kKeyedJaggedWeightedRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kPairs,
    .elements = ArrayElements::kScalars,
    .missingType = MissingFeatureType::kFirstArray,
    .nonFeatureChildren = NonFeatureChildren::kSkipped,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kAllowed,
    .repeatedKeys = RepeatedKeys::kEachRead,
    .context = "Jagged FLAT_WEIGHTED"};

// An EVENT COMBINED column's: its features' events, each present, as its
// schema requires (kFirstArray never applies).
constexpr FeatureBindingRules kEventCombinedRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kArrays,
    .missingType = MissingFeatureType::kFirstArray,
    .nonFeatureChildren = NonFeatureChildren::kSkipped,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kRejected,
    .repeatedKeys = RepeatedKeys::kEachRead,
    .context = "Jagged EVENT COMBINED"};

// A grouped bitmask column's groups, and a group's features: every requested
// one present, as its encode() requires.
constexpr FeatureBindingRules kBitmaskGroupsRules{
    .values = FeatureValues::kRows,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kScalars,
    .missingType = MissingFeatureType::kRejected,
    .nonFeatureChildren = NonFeatureChildren::kSkipped,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kRejected,
    .repeatedKeys = RepeatedKeys::kEachRead,
    .context = "Jagged bitmask"};

constexpr FeatureBindingRules kBitmaskFeaturesRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kScalars,
    .missingType = MissingFeatureType::kRejected,
    .nonFeatureChildren = NonFeatureChildren::kSkipped,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kAllowed,
    .repeatedKeys = RepeatedKeys::kEachRead,
    .context = "Jagged bitmask"};

constexpr FeatureBindingRules kFeatureGroupEventRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kArrays,
    .missingType = MissingFeatureType::kFirstArrayElseFloat,
    .nonFeatureChildren = NonFeatureChildren::kRejected,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kAllowed,
    .repeatedKeys = RepeatedKeys::kRejected,
    .context = "Feature group"};

// A feature group's flat jagged elements, of dense values, as the group encodes
// them without a binding.
constexpr FeatureBindingRules kFeatureGroupJaggedRules{
    .values = FeatureValues::kArrays,
    .weights = ArrayWeights::kNone,
    .elements = ArrayElements::kScalars,
    .missingType = MissingFeatureType::kFloat,
    .nonFeatureChildren = NonFeatureChildren::kRejected,
    .duplicateIds = DuplicateFeatureIds::kEachRead,
    .opaqueChildren = OpaqueChildren::kAllowed,
    .repeatedKeys = RepeatedKeys::kRejected,
    .context = "Feature group"};

// Unbinds every feature but the last that reads a given child, so the earlier
// ones read as missing. Distinct ids resolve to distinct children, so a child
// read again is an id listed again. Tracks one bit per child of the ROW's
// `numChildren`.
void keepLastReadOfEachChild(
    std::vector<std::optional<velox::column_index_t>>& childIndices,
    size_t numChildren) {
  std::vector<uint64_t> laterChildren(velox::bits::nwords(numChildren));
  for (size_t f = childIndices.size(); f-- > 0;) {
    const auto childIdx = childIndices[f];
    if (!childIdx.has_value()) {
      continue;
    }
    if (velox::bits::isBitSet(laterChildren.data(), *childIdx)) {
      childIndices[f] = std::nullopt;
    } else {
      velox::bits::setBit(laterChildren.data(), *childIdx);
    }
  }
}

} // namespace

RowFeatureBinding::RowFeatureBinding(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection,
    const FeatureBindingRules& rules)
    : FeatureBinding(rules),
      selection_{selection},
      rowType_{std::move(rowType)} {
  bind(*rowType_);
}

void RowFeatureBinding::bind(const velox::RowType& rowType) {
  // Without listed ids, the features are the first ROW's children by position:
  // a later ROW must list the same ones in the same order.
  const bool rebinding = bound_;
  if (!selection_.hasIds()) {
    if (!rebinding) {
      childNames_ = rowType.names();
    } else {
      A11_CHECK(
          rowType.names() == childNames_,
          "{} input type {} lists other children than the first input's [{}]: a column without feature ids reads the same children in the same order",
          rules_.context,
          rowType.toString(),
          fmt::join(childNames_, ", "));
    }
  }

  // Resolve each feature's child, rejecting misnamed children per the rules.
  auto resolved = selection_.resolveFeatureIds(
      rowType, rules_.nonFeatureChildren == NonFeatureChildren::kRejected);

  // A rebinding resolves the features the first binding did.
  if (rebinding) {
    A11_CHECK(
        resolved.featureIds.size() == featureIds_.size(),
        "{} input type {} has {} features, not {}",
        rules_.context,
        rowType.toString(),
        resolved.featureIds.size(),
        featureIds_.size());
    const auto [first, rebound] = std::mismatch(
        featureIds_.begin(), featureIds_.end(), resolved.featureIds.begin());
    A11_CHECK(
        first == featureIds_.end(),
        "{} input type {} has feature {} where the first input had {}",
        rules_.context,
        rowType.toString(),
        *rebound,
        *first);
  }

  // Each requested feature's child, and on the first binding its id.
  childIndices_ = std::move(resolved.childIndices);
  if (!rebinding) {
    featureIds_ = std::move(resolved.featureIds);
    scalarTypes_.reserve(childIndices_.size());
    featureValues_.reserve(childIndices_.size());
    if (weighted()) {
      weightTypes_.reserve(childIndices_.size());
    }
  }

  // The types a missing feature takes, per the encoding's rule: worked out
  // for the first missing feature and shared by the rest, as each rule scans
  // the ROW's children.
  std::optional<BoundFeature> missing;
  const auto missingFeatureOnce = [&] {
    if (!missing.has_value()) {
      missing = missingFeature(rowType, childIndices_, rules_);
    }
    return *missing;
  };

  // A feature's types into the aligned vectors, and back out of them.
  const auto add = [&](const BoundFeature& feature) {
    scalarTypes_.push_back(feature.scalarType);
    featureValues_.push_back(feature.values);
    if (weighted()) {
      weightTypes_.push_back(feature.weightType);
    }
  };
  const auto bound = [&](size_t f) {
    return BoundFeature{
        scalarTypes_[f],
        featureValues_[f],
        weighted() ? weightTypes_[f] : at::ScalarType::Undefined};
  };

  // Each feature's types on the first binding, checked on a rebinding.
  for (size_t f = 0; f < childIndices_.size(); ++f) {
    const auto childIdx = childIndices_[f];

    // A missing feature keeps the types and kind it was first bound with,
    // where the rules allow one.
    if (!childIdx.has_value()) {
      A11_CHECK(
          rules_.missingType != MissingFeatureType::kRejected,
          "{} featureId {} not found in ROW children of {}",
          rules_.context,
          featureIds_[f],
          rowType.toString());
      if (!rebinding) {
        add(missingFeatureOnce());
      }
      continue;
    }

    // A present child keeps the kind and types it was first bound with.
    const auto feature = bindChild(featureIds_[f], rowType, *childIdx, rules_);
    if (rebinding) {
      const auto first = bound(f);
      A11_CHECK(
          feature.values == first.values &&
              feature.scalarType == first.scalarType &&
              feature.weightType == first.weightType,
          "{} feature {} is {} of type {} in input type {}, not {} of type {}",
          rules_.context,
          featureIds_[f],
          featureValuesName(feature.values),
          featureTypeName(feature),
          rowType.toString(),
          featureValuesName(first.values),
          featureTypeName(first));
    } else {
      add(feature);
    }
  }

  // Whether the slice's rows are needed: only arrays and ROWs read them.
  readsRows_ = std::any_of(
      featureValues_.begin(), featureValues_.end(), [](FeatureValues values) {
        return values == FeatureValues::kArrays ||
            values == FeatureValues::kRows;
      });

  // Under kLastWins, only an id's last listing reads its child.
  if (rules_.duplicateIds == DuplicateFeatureIds::kLastWins &&
      selection_.hasIds()) {
    keepLastReadOfEachChild(childIndices_, rowType.size());
  }
  bound_ = true;
  checkAligned();
}

void RowFeatureBinding::beginInput(const velox::BaseVector& column) {
  rebindTo(column.type());
  borrowedInput_ = nullptr;
  ownInput_.reset(column);
}

void RowFeatureBinding::beginInput(RowInputStream& input) {
  rebindTo(input.type());
  borrowedInput_ = &input;
}

void RowFeatureBinding::rebindTo(const velox::TypePtr& type) {
  // An input of another ROW type rebinds the features to its children. The
  // type is compared by pointer first, and an equal type under a new pointer is
  // kept without rebinding, so later inputs sharing that type object skip the
  // structural comparison.
  if (type.get() != rowType_.get()) {
    if (*type != *rowType_) {
      bind(type->asRow());
    }
    rowType_ = velox::asRowType(type);
  }
}

void RowFeatureBinding::beginSlice(VectorRange range) {
  A11_CHECK(
      borrowedInput_ == nullptr,
      "{} binding over a borrowed input reads its owner's slices",
      rules_.context);

  // Only arrays and ROWs read the slice's rows; values are read at the slice
  // itself.
  if (readsRows_) {
    ownInput_.beginSlice(range);
  }
}

void FeatureBinding::checkAligned() const {
  VELOX_DCHECK_EQ(scalarTypes_.size(), numFeatures());
  VELOX_DCHECK_EQ(featureValues_.size(), numFeatures());
  VELOX_DCHECK_EQ(weightTypes_.size(), weighted() ? numFeatures() : 0);
}

void FeatureBinding::failValues(FeatureValues actual, FeatureValues expected)
    const {
  A11_FAIL(
      "{} feature is {}, not {}",
      rules_.context,
      featureValuesName(actual),
      featureValuesName(expected));
}

MapFeatureBinding::MapFeatureBinding(
    const velox::MapType& mapType,
    const FeatureSelection& selection,
    const FeatureBindingRules& rules)
    : FeatureBinding(rules), keyKind_{mapType.keyType()->kind()} {
  // The requested ids, and the integer keys they come from.
  A11_CHECK(
      selection.hasIds(), "{} MAP encoding requires featureIds", rules.context);
  A11_CHECK(
      isIdKind(keyKind_),
      "{} MAP encoding requires integer keys, got: {}",
      rules.context,
      mapType.keyType()->toString());

  // The values' types: arrays' from values of arrayKind(), or a scalar
  // value's own.
  const auto& valueType = mapType.valueType();
  std::optional<BoundFeature> feature;
  if (rules.values == FeatureValues::kArrays) {
    A11_CHECK(
        readsArraysFrom(*valueType, rules),
        "{} MAP encoding requires {} values, got: {}",
        rules.context,
        arrayTypeName(rules),
        valueType->toString());
    feature = arrayFeature(*valueType, rules);
  } else {
    const auto scalarType = tryToScalarType(valueType->kind());
    A11_CHECK(
        scalarType.has_value(),
        "{} MAP encoding requires scalar values, got: {}",
        rules.context,
        valueType->toString());
    feature = BoundFeature{*scalarType, rules.values};
  }

  // One feature per requested id, all of the values' types.
  featureIds_ = selection.ids();
  scalarTypes_.assign(featureIds_.size(), feature->scalarType);
  featureValues_.assign(featureIds_.size(), feature->values);
  if (weighted()) {
    weightTypes_.assign(featureIds_.size(), feature->weightType);
  }
  featureIdToIdx_ = FeatureKeyIndex(featureIds_);

  // Only arrays read per-feature rows.
  if (rules.values == FeatureValues::kArrays) {
    featureRows_.resize(numFeatures());
  }
  checkAligned();
}

void MapFeatureBinding::beginInput(const velox::BaseVector& column) {
  input_.reset(column);
}

void MapFeatureBinding::beginSlice(VectorRange range) {
  // Only arrays read per-feature rows; a scatter reads the entries whole.
  if (rules_.values != FeatureValues::kArrays) {
    return;
  }

  // Each feature's rows: the slice's entries with its key, a key repeated
  // within a map rejected.
  const auto collect = [&](auto keyTag) {
    collectPerFeatureRangesInto<decltype(keyTag)>(
        input_.decoded(),
        input_.keys(),
        input_.keysHaveNulls(),
        input_.values(),
        input_.valuesHaveNulls(),
        featureIdToIdx_,
        static_cast<int64_t>(numFeatures()),
        std::span<const VectorRange>(&range, 1),
        featureRows_,
        /*rejectRepeatedKeys=*/rules_.repeatedKeys == RepeatedKeys::kRejected);
  };
  if (keyKind_ == velox::TypeKind::INTEGER) {
    collect(int32_t{});
  } else {
    collect(int64_t{});
  }
}

RowFeatureBinding bindEmbeddingFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(std::move(rowType), selection, kEmbeddingRules);
}

MapFeatureBinding bindEmbeddingFeatures(
    const velox::MapType& mapType,
    const FeatureSelection& selection) {
  return MapFeatureBinding(mapType, selection, kEmbeddingRules);
}

RowFeatureBinding bindEventEmbeddingFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(std::move(rowType), selection, kEventEmbeddingRules);
}

RowFeatureBinding bindDenseFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(std::move(rowType), selection, kDenseRules);
}

MapFeatureBinding bindDenseFeatures(
    const velox::MapType& mapType,
    const FeatureSelection& selection) {
  return MapFeatureBinding(mapType, selection, kDenseRules);
}

RowFeatureBinding bindJaggedFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(std::move(rowType), selection, kJaggedRules);
}

MapFeatureBinding bindJaggedFeatures(
    const velox::MapType& mapType,
    const FeatureSelection& selection) {
  return MapFeatureBinding(mapType, selection, kJaggedRules);
}

RowFeatureBinding bindJaggedWeightedFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(std::move(rowType), selection, kJaggedWeightedRules);
}

MapFeatureBinding bindJaggedWeightedFeatures(
    const velox::MapType& mapType,
    const FeatureSelection& selection) {
  return MapFeatureBinding(mapType, selection, kJaggedWeightedRules);
}

RowFeatureBinding bindKeyedJaggedWeightedFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(
      std::move(rowType), selection, kKeyedJaggedWeightedRules);
}

RowFeatureBinding bindFeatureGroupEvents(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(
      std::move(rowType), selection, kFeatureGroupEventRules);
}

RowFeatureBinding bindEventCombinedFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(std::move(rowType), selection, kEventCombinedRules);
}

RowFeatureBinding bindBitmaskGroups(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(std::move(rowType), selection, kBitmaskGroupsRules);
}

RowFeatureBinding bindBitmaskFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection) {
  return RowFeatureBinding(
      std::move(rowType), selection, kBitmaskFeaturesRules);
}

at::ScalarType missingFeatureType(
    const velox::RowType& rowType,
    const std::vector<std::optional<velox::column_index_t>>& childIndices,
    const FeatureBindingRules& rules) {
  return missingFeature(rowType, childIndices, rules).scalarType;
}

const FeatureBindingRules& featureGroupElementRules(
    const encoder::FeatureValueEncoding& encoding) {
  const encoder::MetadataView view{encoding};
  const auto values = view.jaggedValues();
  A11_CHECK(
      values.isDense() || values.isJagged(),
      "a feature group element binds its child only as jagged values or "
      "events, got {}",
      view.toString());
  return values.isJagged() ? kFeatureGroupEventRules : kFeatureGroupJaggedRules;
}

} // namespace facebook::a11::detail
