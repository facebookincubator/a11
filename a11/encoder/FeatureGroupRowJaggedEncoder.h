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

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/type/Type.h"

namespace facebook::a11 {
enum class JaggedRepr : uint8_t;
struct JaggedFeatureSink;
} // namespace facebook::a11

namespace facebook::a11::detail {

struct JaggedArrayInfo;
struct JaggedEncodeScratch;

/// Rejects WEIGHTED `items` of an EVENT feature group element, which no feature
/// group encoder writes yet.
void checkItemsNotWeighted(encoder::MetadataView items);

void encodeGroupJaggedFeatureInto(
    const velox::VectorPtr& child,
    const encoder::JaggedFeatureMetadata& innerJagged,
    const RowRangesView& rows,
    JaggedArrayInfo& outerScratch,
    JaggedArrayInfo& innerScratch,
    JaggedFeatureSink& sink);

// Encodes a feature group ROW whose features are EVENT children,
// ARRAY<ARRAY<T>>, or OPAQUE ones, which own any jagged layout they declare,
// read through a binding that decodes each input once for all of its slices.
// The same plan serves allocating and Rebatch callers; other shapes use the
// legacy allocating path.
class FeatureGroupRowJaggedEncoder final {
 public:
  // The encoder for `metadata` over `rowType`, or nullopt when an element is
  // neither EVENT nor over an OPAQUE child.
  static std::optional<FeatureGroupRowJaggedEncoder> create(
      velox::RowTypePtr rowType,
      const encoder::FeatureGroupMetadata& metadata);

  // Starts a new input, of the ROW type the encoder was created for.
  void beginInput(const velox::BaseVector& column);

  // The features of `range` of the current input, as a DictTensor.
  TensorPtr encode(VectorRange range, JaggedEncodeScratch& scratch);

  // The same into `sinks`, one per feature.
  void encodeInto(
      VectorRange range,
      std::span<JaggedFeatureSink*> sinks,
      JaggedEncodeScratch& scratch);

 private:
  // An element's encoding: its jagged metadata, and for an EVENT element its
  // items.
  struct Element {
    const encoder::JaggedFeatureMetadata* outerJagged;
    encoder::MetadataView items;
  };

  FeatureGroupRowJaggedEncoder(
      std::unique_ptr<const std::vector<int64_t>> featureIds,
      RowFeatureBinding binding,
      std::vector<JaggedRepr> boundaryReprs,
      std::vector<Element> elements)
      : featureIds_{std::move(featureIds)},
        binding_{std::move(binding)},
        boundaryReprs_{std::move(boundaryReprs)},
        elements_{std::move(elements)} {}

  // The ids the binding's selection borrows, on the heap so that moving the
  // encoder leaves them in place.
  std::unique_ptr<const std::vector<int64_t>> featureIds_;
  RowFeatureBinding binding_;
  std::vector<JaggedRepr> boundaryReprs_;
  std::vector<Element> elements_;
};

} // namespace facebook::a11::detail
