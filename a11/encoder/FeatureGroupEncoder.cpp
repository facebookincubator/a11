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

#include "a11/encoder/FeatureGroupEncoder.h"

#include <optional>

#include <folly/container/F14Map.h>

#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/encoder/DenseEncoder.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/FeatureGroupRowJaggedEncoder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {
namespace {

// An element's metadata describes its whole value, outer level included:
// Jagged(Dense) for dense values per event, Jagged(Jagged(...)) for an EVENT
// element. MAP input, OPAQUE children and absent features only encode jagged
// elements so far, whose outer level is the child's array.
const encoder::JaggedFeatureMetadata& elementOuterLevel(
    const encoder::FeatureGroupElementMetadata& element) {
  const auto& encoding = *element.metadata()->encoding();
  if (encoding.getType() != encoder::FeatureValueEncoding::Type::jagged) {
    A11_NYI(
        "non-jagged feature group element {} (encoding type {})",
        *element.featureId(),
        static_cast<int>(encoding.getType()));
  }
  A11_CHECK(
      encoding.jagged()->valueEncoding().has_value(),
      "feature group element {} declares a jagged level without a "
      "valueEncoding",
      *element.featureId());
  return *encoding.jagged();
}

// Dense values per event over ARRAY<MAP<int, T>>: each event holds features
// keyed by id, which only the dense map encoder reads.
bool isDenseOverMapEvents(
    encoder::MetadataView element,
    const velox::Type& childType) {
  return element.jaggedValues().isDense() &&
      childType.kind() == velox::TypeKind::ARRAY &&
      childType.childAt(0)->kind() == velox::TypeKind::MAP;
}

TensorPtr encodeFeatureGroupDenseInner(
    const MapInputStream& innerMaps,
    const encoder::DenseFeatureMetadata& denseMeta,
    const FeatureSelection& innerFeatureIds,
    const velox::VectorPtr& valuesElements,
    const JaggedArrayInfo& outerInfo) {
  auto layout =
      getDenseTensorLayout(valuesElements->type(), denseMeta, innerFeatureIds);
  auto dims = layout.shape(outerInfo.totalElements);

  auto dataTensor = at::zeros(dims, layout.scalarType);
  at::Tensor maskTensor;
  at::Tensor* maskPtr = nullptr;
  if (layout.hasMask) {
    maskTensor = at::zeros(dims, at::kBool);
    maskPtr = &maskTensor;
  }

  // NOLINTNEXTLINE(facebook-hte-NullableDereference)
  encodeDenseMapInto(
      innerMaps,
      denseMeta,
      innerFeatureIds,
      dataTensor,
      maskPtr,
      outerInfo.ranges,
      layout.batchDimension);

  if (maskPtr) {
    return std::make_shared<DenseMaskedTensor>(
        std::move(dataTensor), std::move(maskTensor), layout.batchDimension);
  }
  return std::make_shared<DenseTensor>(
      std::move(dataTensor), layout.batchDimension);
}

TensorPtr encodeFeatureGroupJaggedInner(
    const velox::DecodedVector& decodedElements,
    const encoder::JaggedFeatureMetadata& innerJaggedMeta,
    const JaggedArrayInfo& outerInfo,
    JaggedArrayInfo& innerScratch) {
  const auto* innerArray =
      decodedElements.base()->asChecked<velox::ArrayVector>();
  velox::DecodedVector decodedInnerElems(*innerArray->elements());

  // The outer build already coalesced the inner-array positions into
  // outerInfo.ranges; each position is one inner array (one output row). Feed
  // them straight to the offset builder as an implicit-row RowRangesView.
  RowRangesView rows = RowRangesView::implicitOutputRows(outerInfo.ranges);
  if (decodedElements.isIdentityMapping()) {
    return encodeJaggedArray<true>(
        decodedElements,
        innerJaggedMeta,
        rows,
        decodedInnerElems,
        innerScratch);
  }
  return encodeJaggedArray<false>(
      decodedElements, innerJaggedMeta, rows, decodedInnerElems, innerScratch);
}

template <typename TKey, bool kIdentityMapping>
TensorPtr encodeFeatureGroupEventMapImpl(
    const velox::DecodedVector& decoded,
    const encoder::FeatureGroupMetadata& metadata,
    std::optional<std::span<const VectorRange>> inputRanges) {
  const auto* outerMap = decoded.base()->asChecked<velox::MapVector>();
  const auto& elements = *metadata.features();
  auto numFeatures = static_cast<int64_t>(elements.size());
  const auto batchSize = totalBatchRows(inputRanges, decoded.size());

  std::vector<int64_t> featureIds;
  featureIds.reserve(numFeatures);
  for (const auto& elem : elements) {
    featureIds.push_back(*elem.featureId());
  }
  const FeatureKeyIndex featureIdToIdx(featureIds);

  const auto& mapValuesVec = outerMap->mapValues();
  velox::DecodedVector decodedMapValues(*mapValuesVec);
  const velox::ArrayVector* outerArray =
      decodedMapValues.base()->asChecked<velox::ArrayVector>();

  const auto& valuesElements = outerArray->elements();
  velox::DecodedVector decodedValuesElements(*valuesElements);

  // A plain local (not thread-local) is fine here: this scratch is filled once
  // per call and consumed immediately, and on the feature group path the
  // per-feature collect allocation is negligible against the nested inner-event
  // encoding, so cross-batch capacity reuse isn't worth the hidden per-thread
  // state.
  std::vector<RowRanges> perFeatureRanges;
  collectPerFeatureRangesInto<TKey>(
      decoded, featureIdToIdx, numFeatures, inputRanges, perFeatureRanges);

  bool outerIdentityMapping = decodedMapValues.isIdentityMapping();

  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(numFeatures);

  // Hoist scratch buffers; reused across features.
  JaggedArrayInfo outerInfo;
  JaggedArrayInfo innerScratch;
  // Every element reads the same `valuesElements`. Built on first use because a
  // jagged element's values are not a MAP.
  std::optional<MapInputStream> innerMaps;

  for (int64_t i = 0; i < numFeatures; ++i) {
    const auto& elemMeta = elements[i];
    const encoder::MetadataView values{
        *elementOuterLevel(elemMeta).valueEncoding()};

    // Each element declares its own repr, so one feature group column can mix
    // them -- an EVENT element wanting lengths beside a dense element wanting
    // offsets.
    const auto repr = boundaryRepr(*elemMeta.metadata());

    if (outerIdentityMapping) {
      encodeJaggedOffsetsInto<true>(
          decodedMapValues, perFeatureRanges[i], outerInfo, repr);
    } else {
      encodeJaggedOffsetsInto<false>(
          decodedMapValues, perFeatureRanges[i], outerInfo, repr);
    }

    TensorPtr innerValues;
    switch (values.kind()) {
      case encoder::FeatureValueEncoding::Type::dense:
        if (!innerMaps.has_value()) {
          innerMaps.emplace(*valuesElements);
        }
        innerValues = encodeFeatureGroupDenseInner(
            *innerMaps,
            values.asDense(),
            FeatureSelection::fromColumn(*elemMeta.metadata()),
            valuesElements,
            outerInfo);
        break;
      case encoder::FeatureValueEncoding::Type::jagged: {
        // EMBEDDING items absorb the events' level: each event is one
        // embedding row.
        const auto items = values.jaggedValues();
        if (items.isEmbedding()) {
          innerValues = encodeInnerValues(
              valuesElements,
              items.encoding(),
              RowRangesView::implicitOutputRows(outerInfo.ranges));
          break;
        }

        // Unsupported here as on the ROW path. Without this the MAP payload
        // reaches toScalarType and surfaces as a raw "Unsupported Velox
        // TypeKind: 31" from three frames down.
        checkItemsNotWeighted(items);
        innerValues = encodeFeatureGroupJaggedInner(
            decodedValuesElements, values.asJagged(), outerInfo, innerScratch);
        break;
      }
      default:
        A11_FAIL(
            "encodeFeatureGroupMap: unsupported element values {}",
            values.toString());
    }

    entries.emplace_back(
        *elemMeta.featureId(),
        std::make_shared<JaggedTensor>(
            std::move(innerValues), std::move(outerInfo.offsets), repr));
  }
  return std::make_shared<DictTensor<int64_t>>(
      std::move(entries), static_cast<int64_t>(batchSize));
}

template <typename TKey>
TensorPtr encodeFeatureGroupEventMapImpl(
    const velox::DecodedVector& decoded,
    const encoder::FeatureGroupMetadata& metadata,
    std::optional<std::span<const VectorRange>> inputRanges) {
  if (decoded.isIdentityMapping()) {
    return encodeFeatureGroupEventMapImpl<TKey, true>(
        decoded, metadata, inputRanges);
  }
  return encodeFeatureGroupEventMapImpl<TKey, false>(
      decoded, metadata, inputRanges);
}

TensorPtr encodeFeatureGroupMap(
    const velox::VectorPtr& vector,
    const encoder::FeatureGroupMetadata& metadata,
    std::span<const VectorRange> ranges) {
  velox::DecodedVector decoded(*vector);
  const velox::MapVector* mapVector =
      decoded.base()->asChecked<velox::MapVector>();

  auto keyKind = mapVector->mapKeys()->typeKind();
  switch (keyKind) {
    case velox::TypeKind::INTEGER:
      return encodeFeatureGroupEventMapImpl<int32_t>(decoded, metadata, ranges);
    case velox::TypeKind::BIGINT:
      return encodeFeatureGroupEventMapImpl<int64_t>(decoded, metadata, ranges);
    default:
      A11_FAIL(
          "encodeFeatureGroupMap: unsupported map key type {}",
          static_cast<int>(keyKind));
  }
}

// Builds the feature-id -> ROW child-index map for a feature group ROW input,
// parsing each child name as a feature id. Shared by the encode() and
// streaming paths so the two cannot diverge.
folly::F14FastMap<int64_t, column_index_t> buildFeatureIdToChild(
    const velox::RowType& rowType) {
  folly::F14FastMap<int64_t, column_index_t> featureIdToChild;
  featureIdToChild.reserve(rowType.size());
  for (column_index_t child = 0; child < rowType.size(); ++child) {
    // TODO: a feature group does not receive a FeatureSelection (it keys off
    // elements), so descriptor-named children are not resolved here yet.
    featureIdToChild[parseChildNameAsFeatureId(rowType.nameOf(child), child)] =
        child;
  }
  return featureIdToChild;
}

// Decodes one feature group ROW child (ARRAY<ARRAY<T>>)'s outer events array
// into `decodedEvents` and returns its values-elements; the caller builds the
// outer offsets from `decodedEvents` + `featureRows`.
velox::VectorPtr decodeFeatureGroupOuter(
    const velox::VectorPtr& child,
    velox::DecodedVector& decodedEvents) {
  decodedEvents.decode(*child);
  return decodedEvents.base()->asChecked<velox::ArrayVector>()->elements();
}

TensorPtr encodeFeatureGroupRow(
    const velox::VectorPtr& vector,
    const encoder::FeatureGroupMetadata& metadata,
    std::span<const VectorRange> ranges) {
  velox::DecodedVector decoded(*vector);
  const velox::RowVector* rowVector =
      decoded.base()->asChecked<velox::RowVector>();

  // The streaming planner and the OPAQUE path take one contiguous range.
  const auto singleRange = ranges.size() == 1
      ? std::optional<VectorRange>(ranges.front())
      : std::nullopt;

  const auto& elements = *metadata.features();
  if (singleRange.has_value()) {
    if (auto jaggedEncoder = FeatureGroupRowJaggedEncoder::create(
            velox::asRowType(vector->type()), metadata)) {
      JaggedEncodeScratch scratch;
      jaggedEncoder->beginInput(*vector);
      return jaggedEncoder->encode(*singleRange, scratch);
    }
  }

  RowRanges featureRowsStorage;
  const auto featureRows =
      collectOutputRows(featureRowsStorage, decoded, ranges);
  const auto& rowType = rowVector->type()->asRow();
  const auto numFeatures = static_cast<int64_t>(elements.size());
  const auto featureIdToChild = buildFeatureIdToChild(rowType);
  const auto batchSize = featureRows.numRows;

  // The type a missing element takes, as a binding with its rules gives it:
  // each element's requested child, resolved on the first missing element.
  std::optional<std::vector<std::optional<velox::column_index_t>>> children;
  const auto missingType = [&](const encoder::FeatureValueEncoding& encoding) {
    if (!children.has_value()) {
      std::vector<int64_t> featureIds;
      featureIds.reserve(elements.size());
      for (const auto& element : elements) {
        featureIds.push_back(*element.featureId());
      }
      children = FeatureSelection::fromIds(featureIds)
                     .resolveFeatureIds(rowType)
                     .childIndices;
    }
    return missingFeatureType(
        rowType, *children, featureGroupElementRules(encoding));
  };

  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(numFeatures);

  // Hoist scratch buffers; reused across features.
  JaggedArrayInfo outerInfo;
  JaggedArrayInfo innerScratch;
  SourceArena opaqueArena;

  for (int64_t i = 0; i < numFeatures; ++i) {
    const auto& elemMeta = elements[i];
    const auto& encoding = *elemMeta.metadata()->encoding();
    auto featureId = *elemMeta.featureId();
    auto it = featureIdToChild.find(featureId);

    if (it == featureIdToChild.end()) {
      // Every row is empty, so the all-zero buffers read the same either way;
      // only the tag has to match what the element declared.
      const encoder::MetadataView values{
          *elementOuterLevel(elemMeta).valueEncoding()};
      const auto repr = boundaryRepr(*elemMeta.metadata());
      auto emptyOuterOffsets = at::zeros({batchSize}, at::kLong);
      const auto valueType = missingType(encoding);
      auto emptyValues = at::empty({0}, valueType);
      TensorPtr innerValues;
      // Mirror the per-feature dispatch of the non-missing path below so the
      // empty placeholder has the same tensor type the encoder would produce:
      // dense -> DenseMaskedTensor/DenseTensor (per nullHandling,
      // matching encodeFeatureGroupDenseInner), jagged -> JaggedTensor with the
      // same inner choice. Unsupported variants fail rather than being treated
      // as jagged.
      switch (values.kind()) {
        case encoder::FeatureValueEncoding::Type::dense:
          checkNoValueType(values.asDense(), "feature group dense encoding");
          if (values.addsMask()) {
            auto emptyMask = at::empty({0}, at::kBool);
            innerValues = std::make_shared<DenseMaskedTensor>(
                std::move(emptyValues), std::move(emptyMask), 0);
          } else {
            innerValues =
                std::make_shared<DenseTensor>(std::move(emptyValues), 0);
          }
          break;
        case encoder::FeatureValueEncoding::Type::jagged: {
          // EMBEDDING items absorb the events' level: no [0, 0] rows.
          const auto items = values.jaggedValues();
          if (items.isEmbedding()) {
            auto emptyRows = at::empty(
                {0, 0},
                missingLeafValueType(
                    items.asDense().valueType().to_optional(), valueType));
            innerValues = items.addsMask()
                ? TensorPtr(
                      std::make_shared<DenseMaskedTensor>(
                          std::move(emptyRows),
                          at::empty({0, 0}, at::kBool),
                          0))
                : TensorPtr(
                      std::make_shared<DenseTensor>(std::move(emptyRows), 0));
            break;
          }
          auto emptyInnerOffsets = at::empty({0}, at::kLong);
          checkNoValueType(items.asDense(), "feature group EVENT encoding");
          if (items.nullHandling() == encoder::NullHandling::ADD_MASK) {
            auto emptyMask = at::empty({0}, at::kBool);
            innerValues = std::make_shared<JaggedTensor>(
                std::make_shared<DenseMaskedTensor>(
                    std::move(emptyValues), std::move(emptyMask), 0),
                std::move(emptyInnerOffsets),
                repr);
          } else {
            innerValues = std::make_shared<JaggedTensor>(
                std::make_shared<DenseTensor>(std::move(emptyValues), 0),
                std::move(emptyInnerOffsets),
                repr);
          }
          break;
        }
        default:
          A11_FAIL(
              "encodeFeatureGroupRow: unsupported element values {}",
              values.toString());
      }
      entries.emplace_back(
          featureId,
          std::make_shared<JaggedTensor>(
              std::move(innerValues), std::move(emptyOuterOffsets), repr));
      continue;
    }

    auto childIdx = it->second;
    const auto& child = rowVector->childAt(childIdx);

    if (child->typeKind() == velox::TypeKind::OPAQUE) {
      if (!singleRange.has_value()) {
        A11_NYI(
            "OPAQUE feature group child '{}' over several input ranges",
            rowType.nameOf(childIdx));
      }
      const auto& elemJagged = elementOuterLevel(elemMeta);
      A11_CHECK(
          !deduplicatesIds(elemJagged),
          "OPAQUE feature group encoding does not support deduplicateFeatureIds");
      velox::DecodedVector decodedChild(*child);
      entries.emplace_back(
          featureId,
          encodeThroughOneShotSink(
              [&](JaggedFeatureSink& sink) {
                emitOpaqueFeatureInto(
                    decoded,
                    decodedChild,
                    elemJagged,
                    featureId,
                    *singleRange,
                    opaqueArena,
                    sink);
              },
              boundaryRepr(elemJagged)));
      continue;
    }

    TensorPtr entryTensor;
    const encoder::MetadataView view{encoding};
    const auto values = view.jaggedValues();
    if (isDenseOverMapEvents(view, *child->type())) {
      // Dense values per event over ARRAY<MAP>: read through the map keys.
      velox::DecodedVector decodedEvents;
      const auto valuesElements = decodeFeatureGroupOuter(child, decodedEvents);
      const auto repr = boundaryRepr(view.asJagged());
      if (decodedEvents.isIdentityMapping()) {
        encodeJaggedOffsetsInto<true>(
            decodedEvents, featureRows, outerInfo, repr);
      } else {
        encodeJaggedOffsetsInto<false>(
            decodedEvents, featureRows, outerInfo, repr);
      }
      auto innerValues = encodeFeatureGroupDenseInner(
          MapInputStream(*valuesElements),
          values.asDense(),
          FeatureSelection::fromColumn(*elemMeta.metadata()),
          valuesElements,
          outerInfo);
      entryTensor = std::make_shared<JaggedTensor>(
          std::move(innerValues), std::move(outerInfo.offsets), repr);
    } else if (values.isJagged()) {
      // EVENT: encode() builds the nested JaggedTensor through the same
      // one-shot sink and the same emit core the streaming into-path uses, so
      // the two cannot diverge. EMBEDDING items absorb the events' level: each
      // event is one embedding row.
      const auto& elemJagged = view.asJagged();
      const auto items = view.jaggedValues(2);
      if (items.isEmbedding()) {
        entryTensor = encodeEventEmbeddings(
            child, items.asDense(), boundaryRepr(elemJagged), featureRows);
        entries.emplace_back(featureId, std::move(entryTensor));
        continue;
      }
      checkItemsNotWeighted(items);
      entryTensor = encodeThroughOneShotSink(
          [&](JaggedFeatureSink& sink) {
            encodeGroupJaggedFeatureInto(
                child,
                values.asJagged(),
                featureRows,
                outerInfo,
                innerScratch,
                sink);
          },
          boundaryRepr(elemJagged));
    } else {
      // Anything else is the child's value as the element's own encoding
      // describes it: Dense over a scalar, an embedding over ARRAY<T>,
      // Jagged(Dense) over ARRAY<T>.
      entryTensor = encodeInnerValues(child, encoding, featureRows);
    }

    entries.emplace_back(featureId, std::move(entryTensor));
  }
  return std::make_shared<DictTensor<int64_t>>(
      std::move(entries), static_cast<int64_t>(batchSize));
}

} // namespace

TensorPtr encodeFeatureGroup(
    const velox::VectorPtr& vector,
    const encoder::FeatureGroupMetadata& metadata,
    VectorRange range) {
  return encodeFeatureGroup(
      vector,
      metadata,
      RowRangesView::implicitOutputRows(
          std::span<const VectorRange>{&range, 1}));
}

TensorPtr encodeFeatureGroup(
    const velox::VectorPtr& vector,
    const encoder::FeatureGroupMetadata& metadata,
    const RowRangesView& rows) {
  if (rows.outputRowIds.has_value()) {
    A11_NYI("feature group encoding over explicit-row ranges");
  }
  switch (vector->typeKind()) {
    case velox::TypeKind::MAP:
      return encodeFeatureGroupMap(vector, metadata, rows.ranges);
    case velox::TypeKind::ROW:
      return encodeFeatureGroupRow(vector, metadata, rows.ranges);
    default:
      A11_FAIL(
          "Feature group encoding requires MAP or ROW input, got: {}",
          vector->type()->toString());
  }
}

bool encodeFeatureGroupInto(
    const velox::VectorPtr& vector,
    const encoder::FeatureGroupMetadata& metadata,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  // Only the ROW EVENT (jagged-inner) shape streams; MAP falls back to
  // encode().
  if (vector->typeKind() != velox::TypeKind::ROW) {
    return false;
  }

  const auto numFeatures = static_cast<int64_t>(metadata.features()->size());
  if (static_cast<int64_t>(sinks.size()) != numFeatures) {
    return false;
  }

  if (auto jaggedEncoder = FeatureGroupRowJaggedEncoder::create(
          velox::asRowType(vector->type()), metadata)) {
    jaggedEncoder->beginInput(*vector);
    jaggedEncoder->encodeInto(range, sinks, scratch);
    return true;
  }
  return false;
}

} // namespace facebook::a11::detail
