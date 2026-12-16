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

#include <optional>
#include <string>
#include <vector>

#include "a11/TensorBase.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"

namespace facebook::a11::detail {

/// The most features one bitmask group packs, one bit each in an int32.
inline constexpr int64_t kMaxPresenceBitmaskFeatures = 31;

/// The key of a flat bitmask column's one group.
inline constexpr const char* kPresenceBitmaskKey = "presence_bitmask";

/// The encoding a bitmask asks an OPAQUE feature's encoder for: the feature's
/// values, one-level jagged with LENGTHS boundaries over scalar values with a
/// mask (ADD_MASK). The bitmask reads their presence off them.
const encoder::JaggedFeatureMetadata& bitmaskOpaqueFeatureEncoding();

/// Routes an OPAQUE feature of `type` of a bitmask to its encoder, for
/// bitmaskOpaqueFeatureEncoding(): one that declines the layout throws in its
/// own words, and one that accepts it must declare INTEGER or BIGINT values.
/// Fails when the type has no encoder (OpaqueEncoderRegistry.h).
void checkBitmaskOpaqueFeature(const velox::Type& type);

/// A bitmask feature's presence over a slice, as its kernel wrote it or read
/// off its encoder's values: each row's element count, and a flag per element,
/// row after row.
struct BitmaskPresence {
  std::vector<int64_t> lengths;
  std::vector<uint8_t> present;
};

/// An OPAQUE bitmask feature's values over a slice, as its encoder wrote them
/// for bitmaskOpaqueFeatureEncoding(): of the type it declared, INTEGER or
/// BIGINT, each held in an int64 slot, and whether each is non-null.
struct BitmaskOpaqueValues {
  at::ScalarType type{at::ScalarType::Undefined};
  std::vector<int64_t> values;
  std::vector<uint8_t> mask;
};

/// A bitmask column's binding: one group of the selected features of a flat
/// ROW<ARRAY<T>...>, keyed kPresenceBitmaskKey, or one per selected child of a
/// grouped ROW<ROW<ARRAY<T>...>...>, keyed by its name, of all its features,
/// read through its group's stream. Bound to the column's type, and rebound by
/// each input as a RowFeatureBinding is (bindBitmaskGroups(),
/// bindBitmaskFeatures()). A feature may also be OPAQUE. Every feature writes
/// its elements' presence over each slice, an ARRAY's by its kernel and an
/// OPAQUE one's read off the values its encoder writes, and the masks combine
/// them.
class BitmaskBinding {
 public:
  /// `jagged` is the column's encoding, whose valueEncoding is bitmask. An
  /// OPAQUE feature is routed to its encoder (checkBitmaskOpaqueFeature()).
  BitmaskBinding(
      const velox::RowTypePtr& rowType,
      const FeatureSelection& selection,
      const encoder::JaggedFeatureMetadata& jagged);

  void beginInput(const velox::BaseVector& column);

  void beginSlice(VectorRange range);

  size_t numGroups() const {
    return features_.size();
  }

  const std::string& key(size_t g) const {
    return keys_[g];
  }

  /// Writes the slice's row lengths of group `g` into `lengths`, one per row
  /// of the slice: each row's features' shared element count, 0 for a null
  /// row, array or payload, read off feature 0's presence. Returns their sum.
  int64_t lengthsInto(size_t g, int64_t* lengths);

  /// Writes the slice's bitmasks of group `g` into `masks`, as many as
  /// lengthsInto(g) added up to and zeroed by the caller: at each position,
  /// bit f set where feature f's value is positive. Throws unless every
  /// feature has the group's lengths, which are only checked when they add up
  /// to any masks. Follows lengthsInto(g) in the same slice.
  void masksInto(size_t g, int32_t* masks);

  /// Writes group `g` of the slice into `sink`, a feature of lengths: its row
  /// lengths and its bitmasks.
  void encodeGroupInto(size_t g, JaggedFeatureSink& sink);

 private:
  // Writes feature f of group g's presence over the slice into `presence`.
  void encodePresence(size_t g, size_t f, BitmaskPresence& presence);

  // A grouped column's groups; none for a flat column.
  std::optional<RowFeatureBinding> groups_;
  // Each group's features.
  std::vector<RowFeatureBinding> features_;
  std::vector<std::string> keys_;
  VectorRange slice_{0, 0};
  // Each group's feature 0's presence in the slice, whose lengths are the
  // group's, from lengthsInto() until masksInto().
  std::vector<BitmaskPresence> firstPresence_;
  // Another feature's presence, rebuilt per feature.
  BitmaskPresence featurePresence_;
  // An OPAQUE feature's values, rebuilt per feature.
  BitmaskOpaqueValues opaqueValues_;
};

/// Encodes a jagged column whose valueEncoding is bitmask.
///
/// COMBINED format only:
///   Flat RowVector<Array<INTEGER|BIGINT>...> emits the backward-compatible
///   "presence_bitmask" key. Grouped
///   RowVector<RowVector<Array<INTEGER|BIGINT>...>...> emits one key per outer
///   child, with independent per-row lengths. Each group supports at most 31
///   features. Bit f is set when inner feature f's value exceeds zero; null
///   elements leave it clear, and null rows or arrays contribute length 0.
///
/// `jagged` is the column's encoding, whose valueEncoding is bitmask. A feature
/// may also be OPAQUE, whose encoder writes its values
/// (checkBitmaskOpaqueFeature()).
TensorPtr encodeBitmask(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range);

} // namespace facebook::a11::detail
