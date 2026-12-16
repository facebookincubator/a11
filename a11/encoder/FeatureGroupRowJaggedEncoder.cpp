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

#include "a11/encoder/FeatureGroupRowJaggedEncoder.h"

#include <memory>
#include <utility>

#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/JaggedSinks.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {

void checkItemsNotWeighted(encoder::MetadataView items) {
  if (items.isWeighted()) {
    A11_NYI("WEIGHTED inner dense encoding in a feature group element");
  }
}

void encodeGroupJaggedFeatureInto(
    const velox::VectorPtr& child,
    const encoder::JaggedFeatureMetadata& innerJagged,
    const RowRangesView& rows,
    JaggedArrayInfo& outerScratch,
    JaggedArrayInfo& innerScratch,
    JaggedFeatureSink& sink) {
  velox::DecodedVector decodedEvents(*child);
  const auto* events = decodedEvents.base()->asChecked<velox::ArrayVector>();
  velox::DecodedVector decodedValues(*events->elements());

  const auto numRows = static_cast<int64_t>(rows.numRows);
  int64_t base;
  auto* offsets = sink.reserveOffsets(numRows, base);
  encodeJaggedOffsetsIntoBuffer(
      decodedEvents, rows, offsets, base, outerScratch, sink.boundaryRepr());
  sink.commitOffsets(numRows);
  sink.commitNestedRows(outerScratch.totalElements);

  auto* innerSink = sink.nestedInner();
  A11_CHECK(
      innerSink != nullptr,
      "feature group EVENT streaming requires a nested inner sink");
  const auto* innerArray =
      decodedValues.base()->asChecked<velox::ArrayVector>();
  velox::DecodedVector decodedAttributes(*innerArray->elements());
  encodeJaggedArrayInto(
      decodedValues,
      innerJagged,
      RowRangesView::implicitOutputRows(outerScratch.ranges),
      decodedAttributes,
      innerScratch,
      *innerSink);
}

std::optional<FeatureGroupRowJaggedEncoder>
FeatureGroupRowJaggedEncoder::create(
    velox::RowTypePtr rowType,
    const encoder::FeatureGroupMetadata& metadata) {
  // The elements' ids, and the child each resolves to, as the binding will.
  const auto& groupElements = *metadata.features();
  auto featureIds = std::make_unique<std::vector<int64_t>>();
  featureIds->reserve(groupElements.size());
  for (const auto& element : groupElements) {
    featureIds->push_back(*element.featureId());
  }
  const auto selection = FeatureSelection::fromIds(*featureIds);
  const auto childIndices =
      selection.resolveFeatureIds(*rowType, /*rejectNonFeatureChildren=*/true)
          .childIndices;

  // Each element's encoding. Only EVENT elements and OPAQUE children stream;
  // anything else, such as a dense element over a scalar child, falls back to
  // encode().
  std::vector<JaggedRepr> boundaryReprs;
  std::vector<Element> elements;
  boundaryReprs.reserve(groupElements.size());
  elements.reserve(groupElements.size());
  for (size_t f = 0; f < groupElements.size(); ++f) {
    const auto featureId = (*featureIds)[f];
    const auto& encoding = *groupElements[f].metadata()->encoding();
    const bool opaque = childIndices[f].has_value() &&
        rowType->childAt(*childIndices[f])->kind() == velox::TypeKind::OPAQUE;
    const encoder::MetadataView view{encoding};
    const auto items = view.jaggedValues(2);
    if (!opaque && !items.isDense()) {
      return std::nullopt;
    }

    // EMBEDDING items are [events, D] rows, which no sink holds.
    if (!opaque && items.isEmbedding()) {
      return std::nullopt;
    }

    if (!opaque) {
      checkNoValueType(items.asDense(), "feature group EVENT encoding");
    }

    // An OPAQUE child declares the jagged layout it writes.
    if (opaque) {
      A11_CHECK(
          view.isJagged(),
          "Feature group ROW OPAQUE feature {} must declare jagged metadata",
          featureId);
      A11_CHECK(
          !deduplicatesIds(view.asJagged()),
          "OPAQUE feature group encoding does not support deduplicateFeatureIds");
    }
    elements.push_back({.outerJagged = &*encoding.jagged(), .items = items});
    boundaryReprs.push_back(boundaryRepr(*encoding.jagged()));
  }

  // The binding, which checks each EVENT child is ARRAY<ARRAY<T>>.
  auto binding = bindFeatureGroupEvents(std::move(rowType), selection);
  return FeatureGroupRowJaggedEncoder{
      std::move(featureIds),
      std::move(binding),
      std::move(boundaryReprs),
      std::move(elements)};
}

void FeatureGroupRowJaggedEncoder::beginInput(const velox::BaseVector& column) {
  binding_.beginInput(column);
}

TensorPtr FeatureGroupRowJaggedEncoder::encode(
    VectorRange range,
    JaggedEncodeScratch& scratch) {
  auto entries = encodeThroughOneShotSinks(
      *featureIds_, boundaryReprs_, [&](std::span<JaggedFeatureSink*> sinks) {
        encodeInto(range, sinks, scratch);
      });
  return std::make_shared<DictTensor<int64_t>>(
      std::move(entries), static_cast<int64_t>(range.size));
}

void FeatureGroupRowJaggedEncoder::encodeInto(
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  // One sink per feature, and the slice's rows for the EVENT features.
  A11_CHECK_EQ(sinks.size(), elements_.size());
  binding_.beginSlice(range);

  for (size_t f = 0; f < elements_.size(); ++f) {
    const auto& element = elements_[f];
    A11_CHECK(sinks[f] != nullptr);
    switch (binding_.featureValues(f)) {
      // An OPAQUE child: its payloads, read by its type's registered encoder.
      case FeatureValues::kOpaque:
        emitOpaqueInto(
            binding_.childType(f),
            binding_.getView<std::shared_ptr<void>>(f, range),
            *element.outerJagged,
            binding_.featureIds().subspan(f, 1),
            range,
            sinks.subspan(f, 1));
        break;

      // An EVENT child's events, or nothing, of the type the binding gave
      // the feature, when the ROW lacks it.
      case FeatureValues::kArrays: {
        auto* events = binding_.getArrayInputStream(f);
        if (events == nullptr) {
          emitEmptyEvents(
              element.items, range.size, binding_.scalarType(f), *sinks[f]);
          break;
        }
        checkItemsNotWeighted(element.items);
        encodeJaggedEventArrayInto(
            *events,
            *element.outerJagged,
            binding_.rows(f),
            *sinks[f],
            scratch);
        break;
      }

      // The group's rules bind no scalar or ROW features.
      case FeatureValues::kScalars:
      case FeatureValues::kRows:
        A11_FAIL(
            "Feature group feature {} is not arrays or OPAQUE",
            binding_.featureId(f));
    }
  }
}

} // namespace facebook::a11::detail
