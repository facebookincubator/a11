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

#include "a11/encoder/EncoderUtils.h"

#include <folly/Conv.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/MetadataView.h"

namespace facebook::a11 {

std::optional<int64_t> FeatureSelection::tryResolveChildId(
    const std::string& name) const {
  if (auto mapped = lookupChildId(name)) {
    return mapped;
  }
  if (auto parsed = folly::tryTo<int64_t>(name); parsed.hasValue()) {
    return parsed.value();
  }
  return std::nullopt;
}

int64_t FeatureSelection::resolveChildId(
    const std::string& name,
    velox::column_index_t childIdx) const {
  if (auto resolved = tryResolveChildId(name)) {
    return *resolved;
  }
  // Reparses only to build the error; parseChildNameAsFeatureId always throws
  // here, and its message names the offending child.
  return detail::parseChildNameAsFeatureId(name, childIdx);
}

int64_t FeatureSelection::resolveChildIdOrPosition(
    const std::string& name,
    velox::column_index_t childIdx) const {
  return tryResolveChildId(name).value_or(static_cast<int64_t>(childIdx));
}

namespace {

// id -> child, over the children that can be addressed by id at all. A child
// whose name is neither mapped nor integer-parseable is skipped rather than
// fatal: it cannot match any requested id, so it is simply not selectable, and
// failing here would reject a column for a child nobody asked for. This is
// deliberately laxer than the legacy converter, which rejects such a
// column outright while constructing -- so no working config can contain one.
//
// `rejectNonFeatureChildren` makes such a child fatal instead, for an encoding
// that requires every child to be named for a feature.
folly::F14FastMap<int64_t, velox::column_index_t> buildIdToChild(
    const FeatureSelection& selection,
    const velox::RowType& rowType,
    bool rejectNonFeatureChildren = false) {
  folly::F14FastMap<int64_t, velox::column_index_t> idToChild;
  idToChild.reserve(rowType.size());
  for (velox::column_index_t c = 0; c < rowType.size(); ++c) {
    if (rejectNonFeatureChildren) {
      idToChild[selection.resolveChildId(rowType.nameOf(c), c)] = c;
    } else if (auto id = selection.tryResolveChildId(rowType.nameOf(c))) {
      idToChild[*id] = c;
    }
  }
  return idToChild;
}

// Feature count for a childless input, where the declared ids are the
// features -- so there must be some.
size_t declaredCount(const FeatureSelection& selection) {
  A11_CHECK(
      selection.hasIds(),
      "featureIds required when the input has no ROW children");
  return selection.ids().size();
}

// Feature count for a ROW resolve, for reserving up front.
size_t selectedCount(
    const FeatureSelection& selection,
    const velox::RowType& rowType) {
  return selection.hasIds() ? selection.ids().size() : rowType.size();
}

// The ROW walk shared by the three resolves: calls emit(childIdx) once per
// selected feature, in output order. Positional without a projection, so every
// child is present; with one, an id matching no child emits nullopt when
// tolerated and throws otherwise.
template <typename Emit>
void forEachSelectedChild(
    const FeatureSelection& selection,
    const velox::RowType& rowType,
    bool throwOnMissing,
    Emit emit,
    bool rejectNonFeatureChildren = false) {
  if (!selection.hasIds()) {
    for (velox::column_index_t c = 0; c < rowType.size(); ++c) {
      emit(std::optional(c));
    }
    return;
  }

  // An empty list selects nothing, so no child name is read.
  if (selection.ids().empty()) {
    return;
  }
  const auto idToChild =
      buildIdToChild(selection, rowType, rejectNonFeatureChildren);
  for (auto featureId : selection.ids()) {
    auto it = idToChild.find(featureId);
    const bool found = it != idToChild.end();
    if (throwOnMissing) {
      A11_CHECK(found, "featureId {} not found in ROW children", featureId);
    }
    emit(found ? std::optional(it->second) : std::nullopt);
  }
}

} // namespace

ResolvedFeatures FeatureSelection::resolveFeatures(
    const velox::Type& type) const {
  if (type.kind() != velox::TypeKind::ROW) {
    ResolvedFeatures declared;
    const auto count = declaredCount(*this);
    declared.childIndices.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      declared.childIndices.push_back(static_cast<velox::column_index_t>(i));
    }
    return declared;
  }
  const auto& rowType = type.asRow();
  ResolvedFeatures result;
  result.childIndices.reserve(selectedCount(*this, rowType));
  forEachSelectedChild(
      *this, rowType, /*throwOnMissing=*/true, [&](auto childIdx) {
        result.childIndices.push_back(*childIdx);
      });
  return result;
}

ResolvedFeatureIds FeatureSelection::resolveFeatureIds(
    const velox::Type& type,
    bool rejectNonFeatureChildren) const {
  if (type.kind() != velox::TypeKind::ROW) {
    ResolvedFeatureIds declared;
    const auto count = declaredCount(*this);
    declared.featureIds = ids();
    declared.childIndices.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      declared.childIndices.emplace_back(static_cast<velox::column_index_t>(i));
    }
    return declared;
  }
  const auto& rowType = type.asRow();
  ResolvedFeatureIds result;
  const auto count = selectedCount(*this, rowType);
  result.childIndices.reserve(count);
  result.featureIds.reserve(count);
  if (hasIds()) {
    // The projection is the key list verbatim, matched or not.
    result.featureIds = ids();
  }
  forEachSelectedChild(
      *this,
      rowType,
      /*throwOnMissing=*/false,
      [&](auto childIdx) {
        result.childIndices.push_back(childIdx);
        if (!hasIds()) {
          // Needs an integer key; an unmapped name falls back to the position.
          result.featureIds.push_back(
              lookupChildId(rowType.nameOf(*childIdx))
                  .value_or(static_cast<int64_t>(*childIdx)));
        }
      },
      rejectNonFeatureChildren);
  return result;
}

ResolvedFeatureNames FeatureSelection::resolveFeatureNames(
    const velox::RowType& rowType) const {
  ResolvedFeatureNames result;
  const auto count = selectedCount(*this, rowType);
  result.childIndices.reserve(count);
  result.names.reserve(count);
  forEachSelectedChild(
      *this, rowType, /*throwOnMissing=*/true, [&](auto childIdx) {
        result.childIndices.push_back(*childIdx);
        result.names.emplace_back(rowType.nameOf(*childIdx));
      });
  return result;
}

} // namespace facebook::a11

namespace facebook::a11::detail {

int64_t parseChildNameAsFeatureId(
    const std::string& name,
    column_index_t childIdx) {
  A11_CHECK(
      !name.empty(),
      "parseChildNameAsFeatureId: ROW child {} has empty name",
      childIdx);
  auto result = folly::tryTo<int64_t>(name);
  A11_CHECK(
      result.hasValue(),
      "parseChildNameAsFeatureId: ROW child {} name '{}' is not a valid integer feature ID",
      childIdx,
      name);
  return result.value();
}

int64_t denseNumFeatures(
    const velox::TypePtr& type,
    const FeatureSelection& featureIds) {
  if (featureIds.hasIds()) {
    return static_cast<int64_t>(featureIds.ids().size());
  }
  switch (type->kind()) {
    case velox::TypeKind::ROW:
      return static_cast<int64_t>(type->asRow().size());
    case velox::TypeKind::MAP:
      A11_FAIL("denseNumFeatures: MAP vectors require featureIds in metadata");
    default:
      return 1;
  }
}

TensorPtr unwrapSingleFeature(const TensorPtr& dict, const char* context) {
  const auto* dictTensor = as<const DictTensor<int64_t>>(dict.get());
  A11_CHECK_EQ(
      dictTensor->size(),
      1,
      "{} SINGLE format with nested MAP requires exactly 1 feature ID",
      context);
  return dictTensor->valueAt(0);
}

namespace {

// Every tensor type implements toString(), so this stays right as types are
// added -- and says which one it got, rather than lumping everything outside
// the dense/jagged family together.
std::string describe(const TensorPtr& tensor) {
  return tensor == nullptr ? "nothing" : tensor->toString();
}

// Weighted, masked and plain values are sibling tensors, so featureType and
// nullHandling cannot each add to the leaf independently: featureType decides
// first, and nullHandling only speaks where it leaves the mask free. Listing
// every feature type rather than defaulting makes a new one a build error
// here.
void validateDenseFormat(
    const TensorPtr& tensor,
    const encoder::DenseFeatureMetadata& dense) {
  switch (*dense.featureType()) {
    case encoder::DenseFeatureType::WEIGHTED:
      // No dense tensor carries weights and a mask at once, so nullHandling
      // has no say in the format. The encode paths separately require SKIP.
      A11_CHECK(
          is<DenseWeightedTensor>(tensor),
          "encoding declares featureType=WEIGHTED but got {}",
          describe(tensor));
      return;
    case encoder::DenseFeatureType::SCALAR:
    case encoder::DenseFeatureType::EMBEDDING:
      if (*dense.nullHandling() == encoder::NullHandling::ADD_MASK) {
        A11_CHECK(
            is<DenseMaskedTensor>(tensor),
            "encoding declares nullHandling=ADD_MASK but got {}",
            describe(tensor));
      } else {
        A11_CHECK(
            is<DenseTensor>(tensor),
            "encoding declares neither weights nor a mask but got {}",
            describe(tensor));
      }
      return;
  }
}

// Mutually recursive with validateValues: a feature group element is itself a
// value encoding.
void validateFeatureGroupFormat(
    const TensorPtr& tensor,
    const encoder::FeatureGroupMetadata& group);

// One step of the descent, plus the one thing that is not a plain step: an
// EMBEDDING leaf turns the innermost arrays into its [N, D] second dimension,
// so the level directly above it carries no JaggedTensor of its own. Measured
// against the encoder, which encodes jagged(jagged(EMBEDDING)) to
// Jagged(Dense) -- but jagged(EMBEDDING) to Jagged(Dense) as well, so the
// absorption needs a level above it to eat and cannot apply at the outermost
// one. That is what `nestedUnderJagged` tracks.
void validateValues(
    const TensorPtr& tensor,
    const encoder::FeatureValueEncoding& config,
    bool nestedUnderJagged) {
  // is<>() rejects a null pointer with its own message before describe() can
  // report one, so the null case has to be caught up front.
  A11_CHECK(tensor != nullptr, "encoding declares a value but got nothing");
  switch (config.getType()) {
    case encoder::FeatureValueEncoding::Type::dense:
      validateDenseFormat(tensor, *config.dense());
      return;
    case encoder::FeatureValueEncoding::Type::jagged: {
      const auto values = encoder::MetadataView{config}.jaggedValues();
      A11_CHECK(values, "jagged encoding requires valueEncoding to be set");
      if (nestedUnderJagged && values.isEmbedding()) {
        validateDenseFormat(tensor, values.asDense());
        return;
      }
      const auto* level = try_as<const JaggedTensor>(tensor.get());
      A11_CHECK(
          level != nullptr,
          "encoding declares a jagged level but got {}",
          describe(tensor));
      validateValues(
          level->values(), values.encoding(), /*nestedUnderJagged=*/true);
      return;
    }
    case encoder::FeatureValueEncoding::Type::generic_non_tensor:
    case encoder::FeatureValueEncoding::Type::passthrough:
      A11_CHECK(
          is<GenericNonTensor>(tensor),
          "encoding declares a pass-through value but got {}",
          describe(tensor));
      return;
    case encoder::FeatureValueEncoding::Type::group:
      validateFeatureGroupFormat(tensor, *config.group());
      return;
    case encoder::FeatureValueEncoding::Type::bitmask:
      A11_CHECK(
          is<DenseTensor>(tensor),
          "encoding declares a bitmask but got {}",
          describe(tensor));
      return;
    case encoder::FeatureValueEncoding::Type::weighted_string: {
      const auto* list = try_as<const ListTensor>(tensor.get());
      A11_CHECK(
          list != nullptr && list->size() == 2 &&
              is<GenericNonTensor>(list->at(0)) && is<DenseTensor>(list->at(1)),
          "encoding declares a weighted string value "
          "(ListTensor({{GenericNonTensor, DenseTensor}})) but got {}",
          describe(tensor));
      return;
    }
    case encoder::FeatureValueEncoding::Type::__EMPTY__:
      A11_FAIL("encoding has no value type set");
  }
}

// A feature group's dict is intrinsic to the encoding rather than an output
// container: it emits one entry per declared element type whatever the column
// asked for, each holding that element's own encoding.
void validateFeatureGroupFormat(
    const TensorPtr& tensor,
    const encoder::FeatureGroupMetadata& group) {
  const auto* dict = try_as<const DictTensor<int64_t>>(tensor.get());
  A11_CHECK(
      dict != nullptr,
      "feature group encoding declares a dict of features but got {}",
      describe(tensor));
  for (const auto& element : *group.features()) {
    const auto& entry = dict->get(*element.featureId());
    A11_CHECK(
        entry != nullptr,
        "feature group declares feature {} but the dict has no such key",
        *element.featureId());
    validateFeatureFormat(entry, *element.metadata()->encoding());
  }
}

} // namespace

void validateFeatureFormat(
    const TensorPtr& tensor,
    const encoder::FeatureValueEncoding& config) {
  validateValues(tensor, config, /*nestedUnderJagged=*/false);
}

} // namespace facebook::a11::detail
