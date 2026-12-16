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

#include "a11/encoder/ResolveTensorSchema.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <folly/container/F14Set.h>
#include <thrift/lib/cpp/util/EnumUtils.h>

#include "a11/Exceptions.h"
#include "a11/encoder/BitmaskEncoder.h"
#include "a11/encoder/DenseEncoder.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/GenericNonTensorEncoder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataToString.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/OpaqueEncoderRegistry.h"
#include "a11/encoder/RecursiveIValueSchema.h"
#include "a11/encoder/WeightedStringEncoder.h"

namespace facebook::a11::detail {

namespace {

// A dynamic size.
constexpr std::optional<int64_t> kDynamic = std::nullopt;

// A [rows] dense tensor of `valueType`, with `companion` (and weights of
// `weightType`).
TensorSchemaPtr denseRows(
    at::ScalarType valueType,
    DenseSchema::Companion companion,
    at::ScalarType weightType = at::ScalarType::Undefined) {
  return std::make_shared<DenseSchema>(
      valueType,
      companion,
      std::vector<std::optional<int64_t>>{kDynamic},
      0,
      weightType);
}

// A dense value's companion under `nullHandling`: a mask under ADD_MASK.
DenseSchema::Companion maskUnder(encoder::NullHandling nullHandling) {
  return nullHandling == encoder::NullHandling::ADD_MASK
      ? DenseSchema::Companion::kMask
      : DenseSchema::Companion::kNone;
}

// [rows, D] EMBEDDING rows of `itemType`, D each batch's widest, with
// `companion`.
TensorSchemaPtr embeddingRows(
    at::ScalarType itemType,
    DenseSchema::Companion companion) {
  return std::make_shared<DenseSchema>(
      itemType,
      companion,
      std::vector<std::optional<int64_t>>{kDynamic, kDynamic},
      0);
}

// The [rows, D] EMBEDDING rows `leaf` writes items of `itemType` as: of its
// declared valueType (tryLeafValueType()), masked under ADD_MASK. Null when
// its valueType does not allow the conversion.
TensorSchemaPtr leafEmbeddingRows(
    const encoder::DenseFeatureMetadata& leaf,
    at::ScalarType itemType) {
  const auto outputType =
      tryLeafValueType(leaf.valueType().to_optional(), itemType);
  if (!outputType.has_value()) {
    return nullptr;
  }
  return embeddingRows(*outputType, maskUnder(*leaf.nullHandling()));
}

// Each row's events, each event's items: [items] of `itemType`, masked under
// ADD_MASK, the rows' boundaries stored as `outerRepr` and the events' as
// `innerRepr`.
TensorSchemaPtr eventsOfItems(
    at::ScalarType itemType,
    const encoder::DenseFeatureMetadata& leaf,
    JaggedRepr outerRepr,
    JaggedRepr innerRepr) {
  return std::make_shared<JaggedSchema>(
      std::make_shared<JaggedSchema>(
          denseRows(itemType, maskUnder(*leaf.nullHandling())), innerRepr),
      outerRepr);
}

// Each row's events of EMBEDDING items, each event one [D] row `leaf` writes
// items of `itemType` as (leafEmbeddingRows()), with `repr` boundaries: the
// leaf absorbs the events' level. Null when its valueType does not allow the
// conversion.
TensorSchemaPtr eventEmbeddings(
    at::ScalarType itemType,
    const encoder::DenseFeatureMetadata& leaf,
    JaggedRepr repr) {
  auto rows = leafEmbeddingRows(leaf, itemType);
  if (rows == nullptr) {
    return nullptr;
  }
  return std::make_shared<JaggedSchema>(std::move(rows), repr);
}

// `features`, by `featureIds`, in the container `outputFormat` wraps them in:
// a SINGLE column's one feature alone, a DICT of them by id, or a LIST. Null
// for COMBINED, which has no per-feature container, and for a SINGLE column of
// other than one feature.
TensorSchemaPtr wrapFeatures(
    std::vector<TensorSchemaPtr> features,
    std::span<const int64_t> featureIds,
    encoder::FeatureOutputFormat outputFormat) {
  switch (outputFormat) {
    case encoder::FeatureOutputFormat::SINGLE:
      return features.size() == 1 ? features[0] : nullptr;
    case encoder::FeatureOutputFormat::DICT: {
      std::vector<DictSchema<int64_t>::TEntry> entries;
      entries.reserve(features.size());
      for (size_t f = 0; f < features.size(); ++f) {
        entries.emplace_back(featureIds[f], std::move(features[f]));
      }
      return std::make_shared<DictSchema<int64_t>>(std::move(entries));
    }
    case encoder::FeatureOutputFormat::LIST:
      return std::make_shared<ListSchema>(std::move(features));
    case encoder::FeatureOutputFormat::COMBINED:
      return nullptr;
  }
}

// A column whose output schema is derived: its encoding, output format and
// feature selection, read from its metadata once, and its input type.
struct SchemaColumn {
  const encoder::FeatureValueEncoding& encoding;
  encoder::FeatureOutputFormat outputFormat;
  FeatureSelection selection;
  const velox::TypePtr& type;
};

// Whether `selection` lists ids but none of them, so it selects no feature.
bool selectsNoFeature(const FeatureSelection& selection) {
  return selection.hasIds() && selection.ids().empty();
}

// ---- Input types -----------------------------------------------------------

// The children of `rowType` that `selection` selects, in output order; nullopt
// when a requested feature is missing from it, which the encodings that
// resolve features by name reject.
std::optional<std::vector<velox::column_index_t>> selectedChildren(
    const FeatureSelection& selection,
    const velox::RowType& rowType) {
  std::vector<velox::column_index_t> children;
  for (const auto childIdx :
       selection.resolveFeatureIds(rowType).childIndices) {
    if (!childIdx.has_value()) {
      return std::nullopt;
    }
    children.push_back(*childIdx);
  }
  return children;
}

// The element type of an ARRAY<T>, T; nullopt for any other type.
std::optional<at::ScalarType> arrayElementType(const velox::Type& type) {
  if (type.kind() != velox::TypeKind::ARRAY) {
    return std::nullopt;
  }
  return tryToScalarType(type.childAt(0)->kind());
}

// The element type of an ARRAY<ARRAY<T>>'s inner arrays, T; nullopt for any
// other type.
std::optional<at::ScalarType> eventItemType(const velox::Type& type) {
  if (type.kind() != velox::TypeKind::ARRAY ||
      type.childAt(0)->kind() != velox::TypeKind::ARRAY) {
    return std::nullopt;
  }
  return tryToScalarType(type.childAt(0)->childAt(0)->kind());
}

// The type `typeOf` gives each of `children` of `rowType`, when it gives them
// all the same one; nullopt otherwise, or when there are none.
template <typename TTypeOf>
std::optional<at::ScalarType> sharedChildType(
    const velox::RowType& rowType,
    const std::vector<velox::column_index_t>& children,
    TTypeOf typeOf) {
  std::optional<at::ScalarType> shared;
  for (const auto childIdx : children) {
    const auto childType = typeOf(*rowType.childAt(childIdx));
    if (!childType.has_value() ||
        (shared.has_value() && *shared != *childType)) {
      return std::nullopt;
    }
    shared = childType;
  }
  return shared;
}

// Whether `type` holds weighted ids: a MAP<K, REAL> or ARRAY<ROW<K, REAL>>,
// with INTEGER or BIGINT ids K.
bool isWeightedIds(const velox::Type& type) {
  // Its ids and weights.
  velox::TypePtr ids;
  velox::TypePtr weights;
  if (type.kind() == velox::TypeKind::MAP) {
    ids = type.asMap().keyType();
    weights = type.asMap().valueType();
  } else if (
      type.kind() == velox::TypeKind::ARRAY &&
      type.childAt(0)->kind() == velox::TypeKind::ROW &&
      type.childAt(0)->size() >= 2) {
    ids = type.childAt(0)->childAt(0);
    weights = type.childAt(0)->childAt(1);
  } else {
    return false;
  }

  // Integer ids, float weights.
  return (ids->kind() == velox::TypeKind::INTEGER ||
          ids->kind() == velox::TypeKind::BIGINT) &&
      weights->kind() == velox::TypeKind::REAL;
}

// The names of `children` of `rowType`, a KeyedJaggedTensor's keys.
std::vector<std::string> childNames(
    const velox::RowType& rowType,
    const std::vector<velox::column_index_t>& children) {
  std::vector<std::string> names;
  names.reserve(children.size());
  for (const auto childIdx : children) {
    names.push_back(rowType.nameOf(childIdx));
  }
  return names;
}

// ---- OPAQUE payloads -------------------------------------------------------

// Feature `featureId` of an OPAQUE payload of `opaqueType` in a column of
// `jagged`: a jagged level per declared one, each with the column's repr, over
// [values] of the types the payload's registered encoder declares, weighted or
// masked as the leaf says. Null for an EMBEDDING leaf, which encode() rejects;
// routeOpaqueInput() throws without a registered encoder or for a layout it
// declines.
TensorSchemaPtr opaqueFeature(
    const velox::Type& opaqueType,
    const encoder::JaggedFeatureMetadata& jagged,
    int64_t featureId) {
  // The types its encoder writes.
  encoder::FeatureValueEncoding encoding;
  encoding.set_jagged(jagged);
  const auto types = encoder::routeOpaqueInput(
      opaqueType.as<velox::TypeKind::OPAQUE>().typeIndex(),
      opaqueType.toString(),
      encoding,
      featureId);

  // The declared levels, down to the dense leaf.
  const encoder::MetadataView view{encoding};
  const auto leaf = view.jaggedLeaf();
  if (!leaf.isDense()) {
    return nullptr;
  }

  // The leaf's values.
  if (leaf.asDense().valueType().has_value()) {
    return nullptr;
  }
  TensorSchemaPtr schema;
  switch (leaf.featureType()) {
    case encoder::DenseFeatureType::SCALAR:
      schema = denseRows(types.values, maskUnder(leaf.nullHandling()));
      break;
    case encoder::DenseFeatureType::WEIGHTED:
      if (types.weights == at::ScalarType::Undefined) {
        return nullptr;
      }
      schema = denseRows(
          types.values, DenseSchema::Companion::kWeights, types.weights);
      break;
    case encoder::DenseFeatureType::EMBEDDING:
      return nullptr;
  }

  // Its levels.
  const auto repr = boundaryRepr(jagged);
  const int numLevels = view.jaggedDepth();
  for (int i = 0; i < numLevels; ++i) {
    schema = std::make_shared<JaggedSchema>(std::move(schema), repr);
  }
  return schema;
}

// An OPAQUE payload's features, by `selection`'s ids, which it requires, in the
// container `outputFormat` wraps them in.
TensorSchemaPtr opaqueFeatures(
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& selection,
    const velox::Type& type) {
  if (!selection.hasIds() || selection.ids().empty()) {
    return nullptr;
  }
  std::vector<TensorSchemaPtr> features;
  features.reserve(selection.ids().size());
  for (const auto featureId : selection.ids()) {
    auto feature = opaqueFeature(type, jagged, featureId);
    if (feature == nullptr) {
      return nullptr;
    }
    features.push_back(std::move(feature));
  }
  return wrapFeatures(std::move(features), selection.ids(), outputFormat);
}

// The items of feature `featureId` of an OPAQUE payload of `opaqueType`, as
// one jagged level of `jagged` over unmasked, unweighted values: the type its
// registered encoder declares for them. Nullopt for any other feature.
std::optional<at::ScalarType> opaqueItemType(
    const velox::Type& opaqueType,
    const encoder::JaggedFeatureMetadata& jagged,
    int64_t featureId) {
  const auto feature = opaqueFeature(opaqueType, jagged, featureId);
  const auto* level = dynamic_cast<const JaggedSchema*>(feature.get());
  if (level == nullptr) {
    return std::nullopt;
  }
  const auto* values = dynamic_cast<const DenseSchema*>(level->values().get());
  if (values == nullptr ||
      values->companion() != DenseSchema::Companion::kNone) {
    return std::nullopt;
  }
  return values->valueType();
}

// ---- Dense columns ---------------------------------------------------------

// The one tensor getDenseTensorLayout() lays every feature out in: [rows] for a
// primitive, else [rows, F] or, column-major, [F, rows].
TensorSchemaPtr denseLayoutSchema(const DenseTensorLayout& layout) {
  std::vector<std::optional<int64_t>> sizes{kDynamic};
  if (!layout.isPrimitive) {
    sizes = layout.batchDimension == 0
        ? std::vector<std::optional<int64_t>>{kDynamic, layout.numFeatures}
        : std::vector<std::optional<int64_t>>{layout.numFeatures, kDynamic};
  }
  return std::make_shared<DenseSchema>(
      layout.scalarType,
      layout.hasMask ? DenseSchema::Companion::kMask
                     : DenseSchema::Companion::kNone,
      std::move(sizes),
      layout.batchDimension);
}

// A dense SCALAR column: one tensor of every feature
// (getDenseTensorLayout()'s), each feature's [rows] alone (SINGLE over a ROW or
// MAP), or a DICT of them by feature id. Null where encode() rejects the shape.
TensorSchemaPtr denseScalarSchema(const SchemaColumn& column) {
  const auto& dense = *column.encoding.dense();
  if (dense.valueType().has_value()) {
    return nullptr;
  }

  // A primitive, a MAP with ids, or a ROW of primitive children.
  const auto kind = column.type->kind();
  if (kind == velox::TypeKind::MAP) {
    if (!column.selection.hasIds()) {
      return nullptr;
    }
  } else if (kind == velox::TypeKind::ROW) {
    for (const auto& child : column.type->asRow().children()) {
      if (!child->isPrimitiveType()) {
        return nullptr;
      }
    }
  } else if (!column.type->isPrimitiveType()) {
    return nullptr;
  }
  const bool hasFeatures =
      kind == velox::TypeKind::ROW || kind == velox::TypeKind::MAP;
  const auto layout =
      getDenseTensorLayout(column.type, dense, column.selection);
  const auto companion = maskUnder(*dense.nullHandling());

  switch (column.outputFormat) {
    // A ROW or MAP's one feature, squeezed to [rows].
    case encoder::FeatureOutputFormat::SINGLE:
      if (hasFeatures) {
        if (layout.numFeatures != 1) {
          return nullptr;
        }
        return denseRows(layout.scalarType, companion);
      }
      [[fallthrough]];

    // Every feature in one tensor: [rows] for a primitive, else [rows, F] or,
    // column-major, [F, rows].
    case encoder::FeatureOutputFormat::COMBINED:
      return denseLayoutSchema(layout);

    // Each feature's [rows], by its id.
    case encoder::FeatureOutputFormat::DICT: {
      if (!hasFeatures) {
        return nullptr;
      }
      const auto featureIds =
          column.selection.resolveFeatureIds(*column.type).featureIds;
      std::vector<TensorSchemaPtr> features;
      features.reserve(featureIds.size());
      for (size_t f = 0; f < featureIds.size(); ++f) {
        features.push_back(denseRows(layout.scalarType, companion));
      }
      return wrapFeatures(std::move(features), featureIds, column.outputFormat);
    }

    // Dense columns have no LIST output.
    case encoder::FeatureOutputFormat::LIST:
      return nullptr;
  }
}

// A dense EMBEDDING column of a ROW of ARRAY features, or of a MAP<int,
// ARRAY<T>> with ids: each feature's [rows, D] embeddings, masked under
// ADD_MASK, in the container the format wraps them in, through the binding its
// encoder uses. A SINGLE column of an ARRAY<T> is its one [rows, D] tensor.
// Null outside the covered shapes.
TensorSchemaPtr denseEmbeddingSchema(const SchemaColumn& column) {
  const auto& dense = *column.encoding.dense();

  // Each feature's embeddings, in their container.
  const auto embeddings = [&](const auto& binding) -> TensorSchemaPtr {
    std::vector<TensorSchemaPtr> features;
    features.reserve(binding.numFeatures());
    for (size_t f = 0; f < binding.numFeatures(); ++f) {
      if (binding.featureValues(f) != FeatureValues::kArrays) {
        return nullptr;
      }
      auto feature = leafEmbeddingRows(dense, binding.scalarType(f));
      if (feature == nullptr) {
        return nullptr;
      }
      features.push_back(std::move(feature));
    }
    return wrapFeatures(
        std::move(features), binding.featureIds(), column.outputFormat);
  };

  // A ROW's features, a MAP's by id, or an ARRAY column as its one feature.
  switch (column.type->kind()) {
    case velox::TypeKind::ARRAY: {
      const auto itemType = arrayElementType(*column.type);
      if (column.outputFormat != encoder::FeatureOutputFormat::SINGLE ||
          !itemType.has_value()) {
        return nullptr;
      }
      return leafEmbeddingRows(dense, *itemType);
    }
    case velox::TypeKind::ROW:
      return embeddings(bindEmbeddingFeatures(
          velox::asRowType(column.type), column.selection));
    case velox::TypeKind::MAP:
      if (!column.selection.hasIds()) {
        return nullptr;
      }
      return embeddings(
          bindEmbeddingFeatures(column.type->asMap(), column.selection));
    default:
      return nullptr;
  }
}

// A dense column: SCALAR or EMBEDDING features. Null for WEIGHTED ones, which
// encode() does not take as a column of their own.
TensorSchemaPtr denseSchema(const SchemaColumn& column) {
  switch (*column.encoding.dense()->featureType()) {
    case encoder::DenseFeatureType::SCALAR:
      return denseScalarSchema(column);
    case encoder::DenseFeatureType::EMBEDDING:
      return denseEmbeddingSchema(column);
    case encoder::DenseFeatureType::WEIGHTED:
      return nullptr;
  }
  return nullptr;
}

// ---- Feature group columns -------------------------------------------------

// A group element's dense values per event over events of `eventType`, a
// MAP<int, T>: each row's events, each event's features, as
// getDenseTensorLayout() lays them out. Null unless its features are selected
// by id.
TensorSchemaPtr denseOverMapEvents(
    const encoder::ColumnMetadata& element,
    const velox::TypePtr& eventType) {
  const auto selection = FeatureSelection::fromColumn(element);
  if (!selection.hasIds()) {
    return nullptr;
  }
  const auto& jagged = *element.encoding()->jagged();
  if (jagged.valueEncoding()->dense()->valueType().has_value()) {
    return nullptr;
  }
  return std::make_shared<JaggedSchema>(
      denseLayoutSchema(getDenseTensorLayout(
          eventType, *jagged.valueEncoding()->dense(), selection)),
      boundaryRepr(jagged));
}

// A group element of a ROW child of `childType`, which a group encodes per its
// own encoding: EVENT elements' events of SCALAR or EMBEDDING items, dense
// values per event over ARRAY<MAP<int, T>> events, a scalar's [rows], an
// ARRAY's [rows, D] EMBEDDING rows, or a jagged level over its SCALAR items.
// Null for any other element.
TensorSchemaPtr groupRowElement(
    const encoder::ColumnMetadata& element,
    const velox::Type& childType) {
  const auto& encoding = *element.encoding();
  switch (encoding.getType()) {
    // A scalar's values, or an ARRAY's as EMBEDDING rows.
    case encoder::FeatureValueEncoding::Type::dense: {
      const auto& dense = *encoding.dense();
      switch (*dense.featureType()) {
        case encoder::DenseFeatureType::SCALAR: {
          if (dense.valueType().has_value()) {
            return nullptr;
          }
          const auto valueType = tryToScalarType(childType.kind());
          return valueType.has_value()
              ? denseRows(*valueType, maskUnder(*dense.nullHandling()))
              : nullptr;
        }
        case encoder::DenseFeatureType::EMBEDDING: {
          const auto itemType = arrayElementType(childType);
          if (!itemType.has_value()) {
            return nullptr;
          }
          return leafEmbeddingRows(dense, *itemType);
        }
        case encoder::DenseFeatureType::WEIGHTED:
          return nullptr;
      }
      return nullptr;
    }

    // Events, of items or of maps of dense features, or an ARRAY's items.
    case encoder::FeatureValueEncoding::Type::jagged: {
      const auto& jagged = *encoding.jagged();
      const auto repr = boundaryRepr(jagged);
      const encoder::MetadataView view{encoding};
      if (const auto items = view.jaggedValues(2); items.isDense()) {
        const auto itemType = eventItemType(childType);
        if (!itemType.has_value()) {
          return nullptr;
        }
        switch (items.featureType()) {
          case encoder::DenseFeatureType::SCALAR:
            if (items.asDense().valueType().has_value()) {
              return nullptr;
            }
            return eventsOfItems(*itemType, items.asDense(), repr, repr);
          case encoder::DenseFeatureType::EMBEDDING:
            return eventEmbeddings(*itemType, items.asDense(), repr);
          case encoder::DenseFeatureType::WEIGHTED:
            return nullptr;
        }
        return nullptr;
      }
      const auto values = view.jaggedValues();
      if (!values.isDense() || childType.kind() != velox::TypeKind::ARRAY) {
        return nullptr;
      }
      if (childType.childAt(0)->kind() == velox::TypeKind::MAP) {
        return denseOverMapEvents(element, childType.childAt(0));
      }
      const auto itemType = arrayElementType(childType);
      if (!values.isScalar() || values.asDense().valueType().has_value() ||
          !itemType.has_value()) {
        return nullptr;
      }
      return std::make_shared<JaggedSchema>(
          denseRows(*itemType, maskUnder(values.nullHandling())), repr);
    }

    default:
      return nullptr;
  }
}

// A group element missing from `rowType`, whose elements are not all EVENT of
// items, `children` the child of each: every row empty, masked per the
// element's leaf, of the type a binding with the element's rules gives it
// (featureGroupElementRules()). Only jagged elements, of dense values or EVENT,
// can be missing.
TensorSchemaPtr missingGroupElement(
    const encoder::ColumnMetadata& element,
    const velox::RowType& rowType,
    const std::vector<std::optional<velox::column_index_t>>& children) {
  // The type of its values, as the binding reads them.
  const encoder::MetadataView view{element};
  const auto valueType = [&] {
    return missingFeatureType(
        rowType, children, featureGroupElementRules(view.encoding()));
  };

  // Flat, jagged over dense values: its rows of values.
  if (const auto values = view.jaggedValues(); values.isDense()) {
    if (values.asDense().valueType().has_value()) {
      return nullptr;
    }
    return std::make_shared<JaggedSchema>(
        denseRows(valueType(), maskUnder(values.nullHandling())),
        boundaryRepr(view.asJagged()));
  }

  // EVENT, jagged over jagged over dense items: each row's events, EMBEDDING
  // ones of the leaf's declared valueType if it has one
  // (missingLeafValueType()).
  if (const auto items = view.jaggedValues(2); items.isDense()) {
    const auto repr = boundaryRepr(view.asJagged());
    const auto& leaf = items.asDense();
    if (items.isEmbedding()) {
      return eventEmbeddings(
          missingLeafValueType(leaf.valueType().to_optional(), valueType()),
          leaf,
          repr);
    }
    if (leaf.valueType().has_value()) {
      return nullptr;
    }
    return eventsOfItems(valueType(), leaf, repr, repr);
  }

  // No other element can be missing.
  return nullptr;
}

// The elements of a feature group over a ROW of only EVENT elements of SCALAR
// items, through the binding its encoder uses, both levels taking the
// element's repr. A feature missing from the ROW takes its type from the
// binding (the first requested child's), however the group is encoded. An
// OPAQUE child's element is as its encoder declares it, over one range only.
TensorSchemaPtr rowEventGroupSchema(
    const std::vector<encoder::FeatureGroupElementMetadata>& elements,
    const std::vector<int64_t>& featureIds,
    const FeatureSelection& selection,
    const velox::TypePtr& type,
    bool singleRange) {
  const auto binding =
      bindFeatureGroupEvents(velox::asRowType(type), selection);
  std::vector<TensorSchemaPtr> features;
  features.reserve(elements.size());
  for (size_t f = 0; f < elements.size(); ++f) {
    const auto& metadata = *elements[f].metadata();

    // An OPAQUE child's element, as its encoder declares it.
    if (binding.featureValues(f) == FeatureValues::kOpaque) {
      auto opaque = singleRange ? opaqueFeature(
                                      binding.childType(f),
                                      *metadata.encoding()->jagged(),
                                      featureIds[f])
                                : nullptr;
      if (opaque == nullptr) {
        return nullptr;
      }
      features.push_back(std::move(opaque));
      continue;
    }

    // Each row's events of SCALAR items.
    const auto items = encoder::MetadataView{metadata}.jaggedValues(2);
    if (!items.isScalar() || items.asDense().valueType().has_value()) {
      return nullptr;
    }
    const auto repr = boundaryRepr(metadata);
    features.push_back(
        eventsOfItems(binding.scalarType(f), items.asDense(), repr, repr));
  }
  return wrapFeatures(
      std::move(features), featureIds, encoder::FeatureOutputFormat::DICT);
}

// The elements of a feature group over a ROW of `type`: through the binding
// when all are EVENT (rowEventGroupSchema()), else each per groupRowElement(),
// and a missing one per missingGroupElement(). An OPAQUE child's element is as
// its encoder declares it, over one range only.
TensorSchemaPtr rowGroupSchema(
    const std::vector<encoder::FeatureGroupElementMetadata>& elements,
    const std::vector<int64_t>& featureIds,
    const velox::TypePtr& type,
    bool singleRange) {
  // Each element's child.
  const auto selection = FeatureSelection::fromIds(featureIds);
  const auto& rowType = type->asRow();
  const auto children = selection.resolveFeatureIds(rowType).childIndices;

  // Whether each element is EVENT, or a jagged one over an OPAQUE child.
  const auto opaqueChild = [&](size_t f) {
    return children[f].has_value() &&
        rowType.childAt(*children[f])->kind() == velox::TypeKind::OPAQUE;
  };
  bool allEvents = true;
  for (size_t f = 0; f < elements.size(); ++f) {
    const encoder::MetadataView view{*elements[f].metadata()};
    const auto items = view.jaggedValues(2);
    allEvents = allEvents &&
        ((items.isDense() && !items.isEmbedding()) ||
         (opaqueChild(f) && view.isJagged()));
  }

  // Only EVENT elements, through the binding.
  if (allEvents) {
    return rowEventGroupSchema(
        elements, featureIds, selection, type, singleRange);
  }

  // Other elements, each per its own encoding; an OPAQUE child's as its
  // encoder declares them, which only one range encodes.
  std::vector<TensorSchemaPtr> features;
  features.reserve(elements.size());
  for (size_t f = 0; f < elements.size(); ++f) {
    const auto& metadata = *elements[f].metadata();
    TensorSchemaPtr feature;
    if (opaqueChild(f)) {
      if (const encoder::MetadataView view{metadata};
          singleRange && view.isJagged()) {
        feature = opaqueFeature(
            *rowType.childAt(*children[f]), view.asJagged(), featureIds[f]);
      }
    } else {
      feature = children[f].has_value()
          ? groupRowElement(metadata, *rowType.childAt(*children[f]))
          : missingGroupElement(metadata, rowType, children);
    }
    if (feature == nullptr) {
      return nullptr;
    }
    features.push_back(std::move(feature));
  }
  return wrapFeatures(
      std::move(features), featureIds, encoder::FeatureOutputFormat::DICT);
}

// The elements of a feature group over a MAP<int, ARRAY<ARRAY<T>>> of EVENT
// elements of SCALAR items, the inner level taking its own repr, or of
// EMBEDDING ones, or a MAP<int, ARRAY<MAP<int, T>>> of dense values per event.
TensorSchemaPtr mapGroupSchema(
    const std::vector<encoder::FeatureGroupElementMetadata>& elements,
    const std::vector<int64_t>& featureIds,
    const velox::MapType& mapType) {
  // Integer keys, each an ARRAY of events.
  const auto keyKind = mapType.keyType()->kind();
  const auto& eventsType = mapType.valueType();
  if ((keyKind != velox::TypeKind::INTEGER &&
       keyKind != velox::TypeKind::BIGINT) ||
      eventsType->kind() != velox::TypeKind::ARRAY) {
    return nullptr;
  }

  // Each key's events, of items or of maps of dense features.
  std::vector<TensorSchemaPtr> features;
  features.reserve(elements.size());
  for (size_t f = 0; f < elements.size(); ++f) {
    const auto& metadata = *elements[f].metadata();
    const encoder::MetadataView view{metadata};
    const auto items = view.jaggedValues(2);
    TensorSchemaPtr feature;
    if (items.isDense()) {
      const auto itemType = eventItemType(*eventsType);
      if (itemType.has_value() && items.isScalar() &&
          !items.asDense().valueType().has_value()) {
        feature = eventsOfItems(
            *itemType,
            items.asDense(),
            boundaryRepr(metadata),
            boundaryRepr(view.jaggedValues().asJagged()));
      } else if (itemType.has_value() && items.isEmbedding()) {
        feature =
            eventEmbeddings(*itemType, items.asDense(), boundaryRepr(metadata));
      }
    } else if (
        view.jaggedValues().isDense() &&
        eventsType->childAt(0)->kind() == velox::TypeKind::MAP) {
      feature = denseOverMapEvents(metadata, eventsType->childAt(0));
    }
    if (feature == nullptr) {
      return nullptr;
    }
    features.push_back(std::move(feature));
  }
  return wrapFeatures(
      std::move(features), featureIds, encoder::FeatureOutputFormat::DICT);
}

// A feature group over `type`: a DICT of each element by its id, in element
// order, whatever the format, over a ROW (rowGroupSchema()) or a MAP
// (mapGroupSchema()). Null for any other group.
TensorSchemaPtr featureGroupSchema(
    const encoder::FeatureGroupMetadata& group,
    const velox::TypePtr& type,
    bool singleRange) {
  // Each element's id.
  const auto& elements = *group.features();
  std::vector<int64_t> featureIds;
  featureIds.reserve(elements.size());
  for (const auto& element : elements) {
    featureIds.push_back(*element.featureId());
  }

  // Its elements over a ROW or a MAP.
  switch (type->kind()) {
    case velox::TypeKind::ROW:
      return rowGroupSchema(elements, featureIds, type, singleRange);
    case velox::TypeKind::MAP:
      return mapGroupSchema(elements, featureIds, type->asMap());
    default:
      return nullptr;
  }
}

// A feature group column: its elements over every row at once.
TensorSchemaPtr groupSchema(const SchemaColumn& column) {
  return featureGroupSchema(
      *column.encoding.group(), column.type, /*singleRange=*/true);
}

// ---- Jagged columns --------------------------------------------------------

// A flat jagged column's features: each a JaggedTensor of `repr` boundaries
// over its [values], weighted, masked under ADD_MASK, or neither.
class FlatJaggedFeatures {
 public:
  explicit FlatJaggedFeatures(const encoder::JaggedFeatureMetadata& jagged)
      : jagged_{&jagged},
        repr_{boundaryRepr(jagged)},
        dense_{&*jagged.valueEncoding()->dense()},
        weighted_{
            *dense_->featureType() == encoder::DenseFeatureType::WEIGHTED} {
    const auto deduplicateIds = jagged.deduplicateFeatureIds();
    if (deduplicateIds.has_value()) {
      deduplicateIds_ = *deduplicateIds;
    }
  }

  bool weighted() const {
    return weighted_;
  }

  // Whether the column deduplicates any feature.
  bool deduplicates() const {
    return !deduplicateIds_.empty();
  }

  // A feature of elements of `valueType`, weighted by `weightType` if the
  // column is weighted.
  TensorSchemaPtr feature(at::ScalarType valueType, at::ScalarType weightType)
      const {
    return std::make_shared<JaggedSchema>(values(valueType, weightType), repr_);
  }

  // A feature of EMBEDDING values: each element an [items, D] row the leaf
  // writes items of `itemType` as (leafEmbeddingRows()). Null when its
  // valueType does not allow the conversion.
  TensorSchemaPtr embeddings(at::ScalarType itemType) const {
    auto rows = leafEmbeddingRows(*dense_, itemType);
    if (rows == nullptr) {
      return nullptr;
    }
    return std::make_shared<JaggedSchema>(std::move(rows), repr_);
  }

  // Whether a ROW can deduplicate the features `binding` binds. A ROW
  // deduplicates a feature once it is encoded, which fails on masked values
  // and on boundaries stored as lengths.
  template <typename TBinding>
  bool canDeduplicateEncoded(const TBinding& binding) const {
    const bool masked = !weighted_ &&
        *dense_->nullHandling() == encoder::NullHandling::ADD_MASK;
    if (!masked && repr_ != JaggedRepr::Lengths) {
      return true;
    }
    for (size_t f = 0; f < binding.numFeatures(); ++f) {
      if (deduplicated(binding.featureId(f))) {
        return false;
      }
    }
    return true;
  }

  // The features `binding` binds, in the container `outputFormat` wraps them
  // in: an OPAQUE child's as its encoder declares them. Null when a SINGLE
  // column has other than one feature, or an OPAQUE child's is deduplicated or
  // undeclared.
  template <typename TBinding>
  TensorSchemaPtr wrap(
      const TBinding& binding,
      encoder::FeatureOutputFormat outputFormat) const {
    // Each feature.
    std::vector<TensorSchemaPtr> features;
    for (size_t f = 0; f < binding.numFeatures(); ++f) {
      if (binding.featureValues(f) != FeatureValues::kArrays) {
        if constexpr (std::is_same_v<TBinding, RowFeatureBinding>) {
          auto opaque = deduplicated(binding.featureId(f))
              ? nullptr
              : opaqueFeature(
                    binding.childType(f), *jagged_, binding.featureId(f));
          if (opaque == nullptr) {
            return nullptr;
          }
          features.push_back(std::move(opaque));
          continue;
        }
        return nullptr;
      }
      const auto weightType =
          weighted_ ? binding.weightType(f) : at::ScalarType::Undefined;
      features.push_back(
          deduplicated(binding.featureId(f))
              ? deduplicatedFeature(binding.scalarType(f), weightType)
              : feature(binding.scalarType(f), weightType));
    }

    // Their container.
    return wrapFeatures(
        std::move(features), binding.featureIds(), outputFormat);
  }

 private:
  // The [values] of a feature of elements of `valueType`: weighted by
  // `weightType`, masked under ADD_MASK, or neither.
  TensorSchemaPtr values(at::ScalarType valueType, at::ScalarType weightType)
      const {
    return weighted_
        ? denseRows(valueType, DenseSchema::Companion::kWeights, weightType)
        : denseRows(valueType, maskUnder(*dense_->nullHandling()));
  }

  bool deduplicated(int64_t featureId) const {
    return std::find(
               deduplicateIds_.begin(), deduplicateIds_.end(), featureId) !=
        deduplicateIds_.end();
  }

  // A deduplicated feature: its distinct rows, as a JaggedTensor whose
  // boundaries are offsets whatever the column's repr, which its indices
  // address.
  TensorSchemaPtr deduplicatedFeature(
      at::ScalarType valueType,
      at::ScalarType weightType) const {
    return std::make_shared<DedupSchema>(std::make_shared<JaggedSchema>(
        values(valueType, weightType), JaggedRepr::Offsets));
  }

  const encoder::JaggedFeatureMetadata* jagged_;
  JaggedRepr repr_;
  const encoder::DenseFeatureMetadata* dense_;
  bool weighted_;
  std::vector<int64_t> deduplicateIds_;
};

// A flat jagged column, not COMBINED: a bare ARRAY's or weighted SINGLE
// MAP<K, V>'s one feature, whatever the format, a ROW or MAP's features,
// through the binding its encoder uses, the listed ones deduplicated, or an
// OPAQUE payload's features, as its encoder declares them. Null outside the
// covered shapes.
TensorSchemaPtr flatJaggedSchema(const SchemaColumn& column) {
  const auto& jagged = *column.encoding.jagged();

  // Dense values.
  const auto values = encoder::MetadataView{column.encoding}.jaggedValues();
  if (!values.isDense()) {
    return nullptr;
  }

  // WEIGHTED values only under SKIP, the only null handling defined for them,
  // and EMBEDDING ones only of a bare ARRAY, the only input that encodes them
  // as such.
  if ((!values.isEmbedding() && values.asDense().valueType().has_value()) ||
      (values.isWeighted() && !values.skipsNulls()) ||
      (values.isEmbedding() && column.type->kind() != velox::TypeKind::ARRAY)) {
    return nullptr;
  }
  const FlatJaggedFeatures features(jagged);

  switch (column.type->kind()) {
    // One feature, its elements, or its inner arrays as EMBEDDING rows; it
    // cannot be deduplicated.
    case velox::TypeKind::ARRAY: {
      if (features.weighted() || features.deduplicates()) {
        return nullptr;
      }
      if (values.isEmbedding()) {
        const auto itemType = eventItemType(*column.type);
        return itemType.has_value() ? features.embeddings(*itemType) : nullptr;
      }
      const auto valueType = arrayElementType(*column.type);
      if (!valueType.has_value()) {
        return nullptr;
      }
      return features.feature(*valueType, at::ScalarType::Undefined);
    }

    // One feature of keys weighted by values, which cannot be deduplicated,
    // or a feature per id.
    case velox::TypeKind::MAP: {
      const auto& mapType = column.type->asMap();
      if (features.weighted() &&
          mapType.valueType()->kind() != velox::TypeKind::MAP &&
          column.outputFormat == encoder::FeatureOutputFormat::SINGLE) {
        const auto keyType = tryToScalarType(mapType.keyType()->kind());
        const auto weightType = tryToScalarType(mapType.valueType()->kind());
        if (features.deduplicates() || !keyType.has_value() ||
            !weightType.has_value()) {
          return nullptr;
        }
        return features.feature(*keyType, *weightType);
      }
      if (!column.selection.hasIds()) {
        return nullptr;
      }
      return features.wrap(
          features.weighted()
              ? bindJaggedWeightedFeatures(mapType, column.selection)
              : bindJaggedFeatures(mapType, column.selection),
          column.outputFormat);
    }

    // A feature per child.
    case velox::TypeKind::ROW: {
      const auto rowType = velox::asRowType(column.type);
      const auto binding = features.weighted()
          ? bindJaggedWeightedFeatures(rowType, column.selection)
          : bindJaggedFeatures(rowType, column.selection);
      if (!features.canDeduplicateEncoded(binding)) {
        return nullptr;
      }
      return features.wrap(binding, column.outputFormat);
    }

    // The payload's features, as its encoder declares them; it cannot be
    // deduplicated.
    case velox::TypeKind::OPAQUE:
      if (features.deduplicates()) {
        return nullptr;
      }
      return opaqueFeatures(
          jagged, column.outputFormat, column.selection, *column.type);

    default:
      return nullptr;
  }
}

// An EVENT column, jagged over jagged over dense, not COMBINED: an
// ARRAY<ARRAY<T>> of SCALAR or EMBEDDING items, SINGLE, a ROW of
// ARRAY<ARRAY<T>> features of EMBEDDING items, or an OPAQUE payload's features,
// as its encoder declares them. EMBEDDING items absorb the events' level: each
// event is an [D] row of [events, D]. Null outside the covered shapes.
TensorSchemaPtr eventSchema(const SchemaColumn& column) {
  const auto& jagged = *column.encoding.jagged();

  // Jagged over jagged over dense.
  const auto items = encoder::MetadataView{column.encoding}.jaggedValues(2);
  if (!items.isDense()) {
    return nullptr;
  }
  const auto& leaf = items.asDense();
  const auto repr = boundaryRepr(jagged);
  const auto leafType = items.featureType();

  // An OPAQUE payload's features, as its encoder declares them, or none when
  // the ids select none.
  if (column.type->kind() == velox::TypeKind::OPAQUE) {
    if (deduplicatesIds(jagged)) {
      return nullptr;
    }
    if (column.outputFormat != encoder::FeatureOutputFormat::SINGLE &&
        selectsNoFeature(column.selection)) {
      return wrapFeatures({}, {}, column.outputFormat);
    }
    return opaqueFeatures(
        jagged, column.outputFormat, column.selection, *column.type);
  }

  // An ARRAY's one feature: events of items, its inner level taking the
  // column's repr, or of EMBEDDING rows.
  if (column.outputFormat == encoder::FeatureOutputFormat::SINGLE) {
    const auto itemType = eventItemType(*column.type);
    if (!itemType.has_value()) {
      return nullptr;
    }
    switch (leafType) {
      case encoder::DenseFeatureType::SCALAR:
        if (leaf.valueType().has_value()) {
          return nullptr;
        }
        return eventsOfItems(*itemType, leaf, repr, repr);
      case encoder::DenseFeatureType::EMBEDDING:
        return eventEmbeddings(*itemType, leaf, repr);
      case encoder::DenseFeatureType::WEIGHTED:
        return nullptr;
    }
    return nullptr;
  }

  // A ROW's features, sharing the events of each row, or none when the ids
  // select none.
  if (leafType != encoder::DenseFeatureType::EMBEDDING ||
      column.type->kind() != velox::TypeKind::ROW) {
    return nullptr;
  }
  if (selectsNoFeature(column.selection)) {
    return wrapFeatures({}, {}, column.outputFormat);
  }

  // Each feature, by its child's id, else its position.
  const auto& rowType = column.type->asRow();
  const auto children = selectedChildren(column.selection, rowType);
  if (!children.has_value() || children->empty()) {
    return nullptr;
  }
  std::vector<TensorSchemaPtr> features;
  std::vector<int64_t> featureIds;
  features.reserve(children->size());
  featureIds.reserve(children->size());
  for (const auto childIdx : *children) {
    const auto itemType = eventItemType(*rowType.childAt(childIdx));
    if (!itemType.has_value()) {
      return nullptr;
    }
    auto feature = eventEmbeddings(*itemType, leaf, repr);
    if (feature == nullptr) {
      return nullptr;
    }
    features.push_back(std::move(feature));
    featureIds.push_back(column.selection.resolveChildIdOrPosition(
        rowType.nameOf(childIdx), childIdx));
  }
  return wrapFeatures(std::move(features), featureIds, column.outputFormat);
}

// A jagged column over feature groups, SINGLE, of an ARRAY: each row's
// elements, which the group encodes as its rows. Null outside the covered
// shapes.
TensorSchemaPtr jaggedGroupSchema(const SchemaColumn& column) {
  const auto& jagged = *column.encoding.jagged();

  if (column.outputFormat != encoder::FeatureOutputFormat::SINGLE ||
      column.type->kind() != velox::TypeKind::ARRAY) {
    return nullptr;
  }
  auto candidates = featureGroupSchema(
      *jagged.valueEncoding()->group(),
      column.type->childAt(0),
      /*singleRange=*/false);
  if (candidates == nullptr) {
    return nullptr;
  }
  return std::make_shared<JaggedSchema>(
      std::move(candidates), boundaryRepr(jagged));
}

// A flat jagged column, COMBINED, of a ROW of ARRAY features: under SKIP, a
// KeyedJaggedTensor of every feature by its child's name, its lengths of the
// column's index type, and its values the features' items, of the first
// feature's type, or for WEIGHTED their ids, of the index type, weighted by
// float weights; otherwise, one JaggedTensor of each row's items across the
// features, [items, F], masked under ADD_MASK. Under SKIP, an unweighted
// feature may also be an OPAQUE child, whose encoder declares its items. Null
// outside the covered shapes.
TensorSchemaPtr flatCombinedSchema(const SchemaColumn& column) {
  const auto& jagged = *column.encoding.jagged();
  const auto& dense = *jagged.valueEncoding()->dense();

  // A ROW's SCALAR or WEIGHTED features, none deduplicated, all present.
  const auto featureType = *dense.featureType();
  if (featureType == encoder::DenseFeatureType::EMBEDDING ||
      dense.valueType().has_value() || deduplicatesIds(jagged) ||
      column.type->kind() != velox::TypeKind::ROW) {
    return nullptr;
  }
  const auto& rowType = column.type->asRow();
  const auto children = selectedChildren(column.selection, rowType);
  if (!children.has_value()) {
    return nullptr;
  }
  const bool weighted = featureType == encoder::DenseFeatureType::WEIGHTED;
  const auto itemType = sharedChildType(rowType, *children, arrayElementType);

  // Each row's items across the features, defined only for SCALAR ones.
  if (*dense.nullHandling() != encoder::NullHandling::SKIP) {
    if (weighted || !itemType.has_value()) {
      return nullptr;
    }
    return std::make_shared<JaggedSchema>(
        std::make_shared<DenseSchema>(
            *itemType,
            maskUnder(*dense.nullHandling()),
            std::vector<std::optional<int64_t>>{
                kDynamic, static_cast<int64_t>(children->size())},
            0),
        boundaryRepr(jagged));
  }

  // A KeyedJaggedTensor from here on, which holds lengths only.
  checkKeyedJaggedLengths(jagged);

  // The features' ids, weighted.
  if (weighted) {
    for (const auto childIdx : *children) {
      if (!isWeightedIds(*rowType.childAt(childIdx))) {
        return nullptr;
      }
    }
    const auto indexType = resolveKjtIndexType(jagged, rowType, *children);
    return std::make_shared<KeyedJaggedSchema>(
        childNames(rowType, *children),
        indexType,
        denseRows(indexType, DenseSchema::Companion::kWeights, at::kFloat));
  }

  // The features' items; int64 when there are none.
  if (children->empty()) {
    return std::make_shared<KeyedJaggedSchema>(
        std::vector<std::string>{},
        at::kLong,
        denseRows(at::kLong, DenseSchema::Companion::kNone));
  }

  // Each feature's items, an ARRAY child's elements or what an OPAQUE child's
  // encoder declares, which must agree. Each feature's child and id come from
  // one resolution; every feature has a child, as selectedChildren() found.
  const auto resolved = column.selection.resolveFeatureIds(rowType);
  std::optional<at::ScalarType> sharedItemType;
  for (size_t f = 0; f < resolved.childIndices.size(); ++f) {
    const auto& childType = *rowType.childAt(*resolved.childIndices[f]);
    const auto childItemType = childType.kind() == velox::TypeKind::OPAQUE
        ? opaqueItemType(childType, jagged, resolved.featureIds[f])
        : arrayElementType(childType);
    if (!childItemType.has_value() ||
        (sharedItemType.has_value() && *sharedItemType != *childItemType)) {
      return nullptr;
    }
    sharedItemType = childItemType;
  }

  // The ids are the items, so SCHEMA takes their type: int32 for INTEGER ids,
  // else int64, as resolveKjtIndexType() reads them off ARRAY children.
  const auto indexType = *jagged.indexType() == encoder::KjtIndexType::SCHEMA &&
          *sharedItemType == at::kInt
      ? at::kInt
      : at::kLong;
  return std::make_shared<KeyedJaggedSchema>(
      childNames(rowType, *children),
      indexType,
      denseRows(*sharedItemType, DenseSchema::Companion::kNone));
}

// An EVENT column, COMBINED, of a ROW of ARRAY<ARRAY<T>> or ARRAY<MAP<K, V>>
// features: each row's events, which the features share, as one
// KeyedJaggedTensor over them by the features' names, its lengths int64
// whatever the ids, and its values the items, of the first feature's type, or,
// when the items are WEIGHTED or the first feature's events are maps, their ids
// weighted by float weights. Ids that select no feature leave it without keys.
// Null outside the covered shapes, such as EMBEDDING items, which it does not
// encode as such.
TensorSchemaPtr eventCombinedSchema(const SchemaColumn& column) {
  const auto& jagged = *column.encoding.jagged();

  // A ROW of features of SCALAR or WEIGHTED items.
  const auto items = encoder::MetadataView{column.encoding}.jaggedValues(2);
  if (!items.isDense() || items.isEmbedding() ||
      items.asDense().valueType().has_value() ||
      column.type->kind() != velox::TypeKind::ROW) {
    return nullptr;
  }
  const auto repr = boundaryRepr(jagged);

  // No feature selected.
  if (selectsNoFeature(column.selection)) {
    return std::make_shared<JaggedSchema>(
        std::make_shared<KeyedJaggedSchema>(
            std::vector<std::string>{},
            at::kLong,
            denseRows(at::kLong, DenseSchema::Companion::kNone)),
        repr);
  }

  // Each feature present, an ARRAY of events.
  const auto& rowType = column.type->asRow();
  const auto children = selectedChildren(column.selection, rowType);
  if (!children.has_value() || children->empty()) {
    return nullptr;
  }
  for (const auto childIdx : *children) {
    if (rowType.childAt(childIdx)->kind() != velox::TypeKind::ARRAY) {
      return nullptr;
    }
  }

  // Their ids, weighted, or their items.
  TensorSchemaPtr values;
  if (items.isWeighted() ||
      rowType.childAt(children->front())->childAt(0)->kind() ==
          velox::TypeKind::MAP) {
    for (const auto childIdx : *children) {
      if (!isWeightedIds(*rowType.childAt(childIdx)->childAt(0))) {
        return nullptr;
      }
    }
    values = denseRows(at::kLong, DenseSchema::Companion::kWeights, at::kFloat);
  } else {
    const auto itemType = sharedChildType(rowType, *children, eventItemType);
    if (!itemType.has_value()) {
      return nullptr;
    }
    values = denseRows(*itemType, DenseSchema::Companion::kNone);
  }
  return std::make_shared<JaggedSchema>(
      std::make_shared<KeyedJaggedSchema>(
          childNames(rowType, *children), at::kLong, std::move(values)),
      repr);
}

// Whether `children` of `rowType` make one bitmask group: at most
// kMaxPresenceBitmaskFeatures features, ARRAYs of one INTEGER or BIGINT type
// and OPAQUE ones whose encoder writes their values, which
// checkBitmaskOpaqueFeature() throws for otherwise.
bool isBitmaskGroup(
    const velox::RowType& rowType,
    const std::vector<velox::column_index_t>& children) {
  if (static_cast<int64_t>(children.size()) > kMaxPresenceBitmaskFeatures) {
    return false;
  }

  // The OPAQUE features, each as its encoder declares it.
  std::vector<velox::column_index_t> arrays;
  for (const auto childIdx : children) {
    const auto& childType = *rowType.childAt(childIdx);
    if (childType.kind() == velox::TypeKind::OPAQUE) {
      checkBitmaskOpaqueFeature(childType);
    } else {
      arrays.push_back(childIdx);
    }
  }

  // The ARRAY features, of one integer type.
  const auto elementType = sharedChildType(rowType, arrays, arrayElementType);
  return arrays.empty() || elementType == at::kInt || elementType == at::kLong;
}

// A bitmask column, COMBINED: a KeyedJaggedTensor of int32 presence bitmasks,
// its lengths int64, keyed presence_bitmask over a ROW of ARRAY or OPAQUE
// features, or by name over a ROW of ROW groups, one key per selected group.
// Null outside the covered shapes.
TensorSchemaPtr bitmaskSchema(const SchemaColumn& column) {
  checkKeyedJaggedLengths(*column.encoding.jagged());

  // A ROW, every selected feature or group present.
  if (column.type->kind() != velox::TypeKind::ROW) {
    return nullptr;
  }
  const auto& rowType = column.type->asRow();
  const auto children = selectedChildren(column.selection, rowType);
  if (!children.has_value()) {
    return nullptr;
  }

  // One group of every feature.
  const bool grouped =
      rowType.size() > 0 && rowType.childAt(0)->kind() == velox::TypeKind::ROW;
  const auto bitmasks = denseRows(at::kInt, DenseSchema::Companion::kNone);
  if (!grouped) {
    if (!isBitmaskGroup(rowType, *children)) {
      return nullptr;
    }
    return std::make_shared<KeyedJaggedSchema>(
        std::vector<std::string>{kPresenceBitmaskKey}, at::kLong, bitmasks);
  }

  // A group per selected child, of all its features.
  for (const auto childIdx : *children) {
    const auto& group = rowType.childAt(childIdx);
    if (group->kind() != velox::TypeKind::ROW) {
      return nullptr;
    }
    std::vector<velox::column_index_t> features(group->size());
    std::iota(features.begin(), features.end(), 0);
    if (!isBitmaskGroup(group->asRow(), features)) {
      return nullptr;
    }
  }
  return std::make_shared<KeyedJaggedSchema>(
      childNames(rowType, *children), at::kLong, bitmasks);
}

// A jagged column, COMBINED: its features in one KeyedJaggedTensor, or, for
// flat dense values outside SKIP, one JaggedTensor across them.
TensorSchemaPtr combinedJaggedSchema(const SchemaColumn& column) {
  switch (encoder::MetadataView{column.encoding}.jaggedValues().kind()) {
    case encoder::FeatureValueEncoding::Type::dense:
      return flatCombinedSchema(column);
    case encoder::FeatureValueEncoding::Type::jagged:
      return eventCombinedSchema(column);
    case encoder::FeatureValueEncoding::Type::bitmask:
      return bitmaskSchema(column);
    default:
      return nullptr;
  }
}

TensorSchemaPtr weightedStringFeatureSchema(
    at::ScalarType weightType,
    JaggedRepr repr) {
  return std::make_shared<JaggedSchema>(
      std::make_shared<ListSchema>(std::vector<TensorSchemaPtr>{
          std::make_shared<GenericNonTensorSchema>(),
          denseRows(weightType, DenseSchema::Companion::kNone)}),
      repr);
}

TensorSchemaPtr weightedStringMapSchema(
    const SchemaColumn& column,
    JaggedRepr repr) {
  const auto& mapType = column.type->asMap();
  if (column.outputFormat == encoder::FeatureOutputFormat::SINGLE &&
      !column.selection.hasIds()) {
    if (!isWeightedStringMapType(*column.type)) {
      return nullptr;
    }
    return weightedStringFeatureSchema(
        toScalarType(mapType.valueType()->kind()), repr);
  }
  if (!column.selection.hasIds() || !isIdKind(mapType.keyType()->kind()) ||
      !isWeightedStringMapType(*mapType.valueType())) {
    return nullptr;
  }
  const auto feature = weightedStringFeatureSchema(
      toScalarType(mapType.valueType()->asMap().valueType()->kind()), repr);
  const auto& featureIds = column.selection.ids();
  return wrapFeatures(
      std::vector<TensorSchemaPtr>(featureIds.size(), feature),
      featureIds,
      column.outputFormat);
}

TensorSchemaPtr weightedStringRowSchema(
    const SchemaColumn& column,
    JaggedRepr repr) {
  const auto& rowType = column.type->asRow();
  const auto resolved = column.selection.resolveFeatureIds(rowType);
  if (resolved.featureIds.empty()) {
    return wrapFeatures({}, {}, column.outputFormat);
  }
  std::optional<at::ScalarType> missingWeightType;
  std::vector<TensorSchemaPtr> features;
  features.reserve(resolved.featureIds.size());
  for (const auto childIdx : resolved.childIndices) {
    if (!childIdx.has_value()) {
      if (!missingWeightType.has_value()) {
        missingWeightType = missingWeightedStringWeightType(rowType);
        if (!missingWeightType.has_value()) {
          return nullptr;
        }
      }
      features.push_back(weightedStringFeatureSchema(*missingWeightType, repr));
      continue;
    }
    if (!isWeightedStringMapType(*rowType.childAt(*childIdx))) {
      return nullptr;
    }
    features.push_back(weightedStringFeatureSchema(
        toScalarType(rowType.childAt(*childIdx)->asMap().valueType()->kind()),
        repr));
  }
  return wrapFeatures(
      std::move(features), resolved.featureIds, column.outputFormat);
}

// A flat jagged column over weighted string-keyed maps, not COMBINED: a bare
// MAP<VARCHAR, scalar> (SINGLE without featureIds), a
// MAP<INTEGER|BIGINT, MAP<VARCHAR, scalar>>, or a ROW<MAP<VARCHAR, scalar>...>.
// Null outside the covered shapes and for deduplicated ids.
TensorSchemaPtr flatWeightedStringSchema(const SchemaColumn& column) {
  const auto& jagged = *column.encoding.jagged();
  if (!encoder::MetadataView{column.encoding}
           .jaggedValues()
           .isWeightedString() ||
      deduplicatesIds(jagged)) {
    return nullptr;
  }
  const auto repr = boundaryRepr(jagged);
  if (column.type->kind() == velox::TypeKind::MAP) {
    return weightedStringMapSchema(column, repr);
  }
  if (column.type->kind() == velox::TypeKind::ROW) {
    return weightedStringRowSchema(column, repr);
  }
  return nullptr;
}

// A jagged column: its features in one tensor (COMBINED), or, by what its
// features' items are, events (EVENT), feature groups, weighted string maps, or
// values (flat).
TensorSchemaPtr jaggedSchema(const SchemaColumn& column) {
  // COMBINED, whatever the items.
  if (column.outputFormat == encoder::FeatureOutputFormat::COMBINED) {
    return combinedJaggedSchema(column);
  }

  // Otherwise by the items.
  const auto values = encoder::MetadataView{column.encoding}.jaggedValues();
  if (values.isJagged()) {
    return eventSchema(column);
  }
  if (values.isGroup()) {
    return jaggedGroupSchema(column);
  }
  if (values.isWeightedString()) {
    return flatWeightedStringSchema(column);
  }
  return flatJaggedSchema(column);
}

// ---- Generic and passthrough columns ---------------------------------------

// Whether a generic column can read its requested features, each once: from a
// MAP<INTEGER|BIGINT, V>, or from a ROW whose requested children, those
// present, are V's. V is a generic feature value type: a VARCHAR, or an
// ARRAY<VARCHAR> for multi-valued text.
bool readsGenericFeatures(const SchemaColumn& column) {
  if (!column.selection.hasIds()) {
    return false;
  }
  const auto& featureIds = column.selection.ids();
  if (folly::F14FastSet<int64_t>(featureIds.begin(), featureIds.end()).size() !=
      featureIds.size()) {
    return false;
  }
  if (column.type->kind() == velox::TypeKind::MAP) {
    const auto& mapType = column.type->asMap();
    const auto keyKind = mapType.keyType()->kind();
    return (keyKind == velox::TypeKind::INTEGER ||
            keyKind == velox::TypeKind::BIGINT) &&
        isGenericFeatureValueType(*mapType.valueType());
  }
  if (column.type->kind() == velox::TypeKind::ROW) {
    const auto& rowType = column.type->asRow();
    for (const auto childIdx :
         column.selection.resolveFeatureIds(rowType).childIndices) {
      if (childIdx.has_value() &&
          !isGenericFeatureValueType(*rowType.childAt(*childIdx))) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// A generic non-tensor column: a VARCHAR's strings, SINGLE, or the values of a
// MAP's or ROW's requested features (see readsGenericFeatures), by id (DICT),
// in a LIST, or, for exactly one id, that feature's values alone (SINGLE).
// Null outside the covered shapes.
TensorSchemaPtr genericSchema(const SchemaColumn& column) {
  const auto values = std::make_shared<GenericNonTensorSchema>();
  switch (column.outputFormat) {
    case encoder::FeatureOutputFormat::SINGLE:
      if (column.selection.hasIds()) {
        return column.selection.ids().size() == 1 &&
                readsGenericFeatures(column)
            ? values
            : nullptr;
      }
      return column.type->kind() == velox::TypeKind::VARCHAR ? values : nullptr;

    case encoder::FeatureOutputFormat::DICT:
    case encoder::FeatureOutputFormat::LIST: {
      if (!readsGenericFeatures(column)) {
        return nullptr;
      }
      const auto& featureIds = column.selection.ids();
      return wrapFeatures(
          std::vector<TensorSchemaPtr>(featureIds.size(), values),
          featureIds,
          column.outputFormat);
    }

    case encoder::FeatureOutputFormat::COMBINED:
      return nullptr;
  }
}

// A passthrough column: each row's value whole, SINGLE, without feature
// selectors, of a type it can carry. Null otherwise.
TensorSchemaPtr passthroughSchema(const SchemaColumn& column) {
  if (column.outputFormat != encoder::FeatureOutputFormat::SINGLE ||
      column.selection.hasIds() || column.selection.hasNameMappings() ||
      !supportsRecursiveIValueSchema(column.type)) {
    return nullptr;
  }
  return std::make_shared<GenericNonTensorSchema>();
}

} // namespace

TensorSchemaPtr tryResolveTensorSchema(
    const encoder::ColumnMetadata& metadata,
    const velox::TypePtr& inputType) {
  const SchemaColumn column{
      *metadata.encoding(),
      *metadata.outputFormat(),
      FeatureSelection::fromColumn(metadata),
      inputType};
  switch (column.encoding.getType()) {
    case encoder::FeatureValueEncoding::Type::dense:
      return denseSchema(column);
    case encoder::FeatureValueEncoding::Type::jagged:
      return jaggedSchema(column);
    case encoder::FeatureValueEncoding::Type::group:
      return groupSchema(column);
    case encoder::FeatureValueEncoding::Type::generic_non_tensor:
      return genericSchema(column);
    case encoder::FeatureValueEncoding::Type::passthrough:
      return passthroughSchema(column);

    // Bitmask and weighted_string are only jagged column items.
    case encoder::FeatureValueEncoding::Type::bitmask:
    case encoder::FeatureValueEncoding::Type::weighted_string:
    case encoder::FeatureValueEncoding::Type::__EMPTY__:
      return nullptr;
  }
  return nullptr;
}

TensorSchemaPtr resolveTensorSchema(
    const encoder::ColumnMetadata& metadata,
    const velox::TypePtr& inputType) {
  auto schema = tryResolveTensorSchema(metadata, inputType);
  A11_CHECK(
      schema != nullptr,
      "encode() rejects a column of {} encoding over {}: {}",
      apache::thrift::util::enumNameSafe(metadata.encoding()->getType()),
      inputType->toString(),
      ::facebook::a11::toString(metadata));
  return schema;
}

TensorSchemaPtr tryResolveGroupElementSchema(
    const encoder::ColumnMetadata& element,
    const velox::Type& childType) {
  return groupRowElement(element, childType);
}

} // namespace facebook::a11::detail
