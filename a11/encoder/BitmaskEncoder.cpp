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

#include "a11/encoder/BitmaskEncoder.h"

#include <algorithm>

#include <folly/CppAttributes.h>
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/OpaqueEncoderRegistry.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {

namespace {

// Calls fn(outputRow, position) for each of `rows`, null or not, at its
// position in the vector of `arrays`.
template <typename Fn>
void forEachRowPosition(
    const RowRangesView& rows,
    const ArrayInputStream& arrays,
    Fn&& fn) {
  forEachPresentRow</*kIdentityMapping=*/true, /*kHasNulls=*/false>(
      rows, arrays.decoded(), std::forward<Fn>(fn));
}

// The size of the array at `position` of `arrays`; 0 where it is null.
int64_t arraySizeAt(const ArrayInputStream& arrays, vector_size_t position) {
  const auto& decoded = arrays.decoded();
  return arrays.hasNulls() && decoded.isNullAt(position)
      ? 0
      : static_cast<int64_t>(arrays.base().sizeAt(decoded.index(position)));
}

// Whether an element, null where `isNull`, is present in a bitmask: non-null
// and above zero. `readValue` returns its value and runs only for a non-null
// element, as a null one may have none to read.
template <typename TReadValue>
inline bool isPresent(bool isNull, TReadValue readValue) {
  return !isNull && readValue() > 0;
}

// Writes the presence of `arrays` over `rows`, a slice of `numRows`, into
// `sink`: each row's element count, 0 for a null array, and a flag per
// element, row after row (isPresent()).
template <typename T>
void encodeArrayPresenceInto(
    ArrayInputStream& arrays,
    const RowRangesView& rows,
    vector_size_t numRows,
    JaggedFeatureSink& sink) {
  // Each row's element count.
  int64_t base = 0;
  auto* lengths = sink.reserveOffsets(numRows, base);
  std::fill_n(lengths, numRows, 0);
  int64_t numValues = 0;
  forEachRowPosition(
      rows, arrays, [&](int64_t outputRow, vector_size_t position) {
        lengths[outputRow] = arraySizeAt(arrays, position);
        numValues += lengths[outputRow];
      });

  // Each element's flag, at the next position, as rows come in output order.
  auto* present =
      reinterpret_cast<uint8_t*>(sink.reserveValues(numValues, at::kBool));
  auto& elements = arrays.elements();
  // Definitive, and drops a flagged-but-clean buffer so the test below is a
  // register read rather than one bit test per element.
  const bool elementsHaveNulls = elements.hasNulls();
  const auto& decoded = arrays.decoded();
  int64_t next = 0;
  forEachRowPosition(
      rows, arrays, [&](int64_t outputRow, vector_size_t position) {
        const auto rowSize = lengths[outputRow];
        if (rowSize == 0) {
          return;
        }
        const auto offset = arrays.base().offsetAt(decoded.index(position));
        auto* rowPresent = present + next;
        // Hot and small: at the default 16-byte alignment it can straddle a
        // 64-byte fetch line, costing about a third of its throughput
        // depending on where unrelated code places it.
        [[FOLLY_ATTR_CLANG_CODE_ALIGN(64)]]
        for (vector_size_t j = 0; j < rowSize; ++j) {
          rowPresent[j] = isPresent(
              elementsHaveNulls && elements.isNullAt(offset + j),
              [&] { return elements.valueAt<T>(offset + j); });
        }
        next += rowSize;
      });
  sink.commit(numValues);
  sink.commitOffsets(numRows);
}

// Checks that feature `feature`, of `presence`, has the group's `lengths`, so
// that its flags line up with the masks.
void checkFeatureLengths(
    const std::string& key,
    const BitmaskPresence& presence,
    size_t feature,
    const std::vector<int64_t>& lengths) {
  const auto [actual, expected] = std::mismatch(
      presence.lengths.begin(), presence.lengths.end(), lengths.begin());
  if (actual == presence.lengths.end()) {
    return;
  }
  A11_FAIL(
      "bitmask encoding requires aligned feature lengths in group '{}'; row {} has length {} for feature 0 and {} for feature {}",
      key,
      actual - presence.lengths.begin(),
      *expected,
      *actual,
      feature);
}

// Sets feature `feature`'s bit where `presence` flags the element.
void setFeatureBits(
    const BitmaskPresence& presence,
    size_t feature,
    int32_t* masks) {
  const auto* present = presence.present.data();
  const auto numValues = presence.present.size();
  for (size_t i = 0; i < numValues; ++i) {
    masks[i] |= static_cast<int32_t>(present[i] != 0) << feature;
  }
}

// The sink an ARRAY feature's kernel writes its presence to: element counts as
// lengths, and a bool flag per element.
class PresenceSink final : public JaggedFeatureSink {
 public:
  explicit PresenceSink(BitmaskPresence& presence) : presence_{presence} {
    presence_.lengths.clear();
    presence_.present.clear();
  }

  char* reserveValues(int64_t count, at::ScalarType dtype) override {
    A11_CHECK(
        dtype == at::kBool,
        "a bitmask feature's values are bool, not {}",
        c10::toString(dtype));
    A11_CHECK_GE(count, 0);
    presence_.present.resize(count);
    return reinterpret_cast<char*>(presence_.present.data());
  }

  char* reserveWeights(int64_t /*count*/, at::ScalarType /*dtype*/) override {
    A11_FAIL("a bitmask feature takes no weights");
  }

  bool* reserveMask(int64_t /*count*/) override {
    A11_FAIL("a bitmask feature takes no mask");
  }

  int64_t* reserveOffsets(int64_t numRows, int64_t& outBase) override {
    A11_CHECK_GE(numRows, 0);
    presence_.lengths.resize(numRows);
    outBase = 0;
    return presence_.lengths.data();
  }

  void commit(int64_t numValues) override {
    A11_CHECK_EQ(numValues, static_cast<int64_t>(presence_.present.size()));
  }

  void commitOffsets(int64_t numRows) override {
    A11_CHECK_EQ(numRows, static_cast<int64_t>(presence_.lengths.size()));
  }

  JaggedRepr boundaryRepr() const override {
    return JaggedRepr::Lengths;
  }

 private:
  BitmaskPresence& presence_;
};

// The sink an OPAQUE feature's encoder writes its values to, as
// bitmaskOpaqueFeatureEncoding() asks: element counts as lengths, into the
// feature's presence, and the values and their mask, into `values`, which
// flagPresence() reads the presence off.
class OpaqueValuesSink final : public JaggedFeatureSink {
 public:
  OpaqueValuesSink(BitmaskPresence& presence, BitmaskOpaqueValues& values)
      : presence_{presence}, values_{values} {
    presence_.lengths.clear();
    presence_.present.clear();
    values_.values.clear();
    values_.mask.clear();
  }

  char* reserveValues(int64_t count, at::ScalarType dtype) override {
    A11_CHECK(
        dtype == at::kInt || dtype == at::kLong,
        "a bitmask's OPAQUE feature's values are INTEGER or BIGINT, not {}",
        c10::toString(dtype));
    A11_CHECK_GE(count, 0);
    values_.type = dtype;
    values_.values.resize(count);
    return reinterpret_cast<char*>(values_.values.data());
  }

  char* reserveWeights(int64_t /*count*/, at::ScalarType /*dtype*/) override {
    A11_FAIL("a bitmask feature takes no weights");
  }

  bool* reserveMask(int64_t count) override {
    A11_CHECK_GE(count, 0);
    values_.mask.resize(count);
    return reinterpret_cast<bool*>(values_.mask.data());
  }

  int64_t* reserveOffsets(int64_t numRows, int64_t& outBase) override {
    A11_CHECK_GE(numRows, 0);
    presence_.lengths.resize(numRows);
    outBase = 0;
    return presence_.lengths.data();
  }

  void commit(int64_t numValues) override {
    A11_CHECK_EQ(numValues, static_cast<int64_t>(values_.values.size()));
  }

  void commitOffsets(int64_t numRows) override {
    A11_CHECK_EQ(numRows, static_cast<int64_t>(presence_.lengths.size()));
  }

  JaggedRepr boundaryRepr() const override {
    return JaggedRepr::Lengths;
  }

 private:
  BitmaskPresence& presence_;
  BitmaskOpaqueValues& values_;
};

// Flags each of `values`' elements in `presence` (isPresent()).
template <typename T>
void flagPresence(
    const BitmaskOpaqueValues& values,
    BitmaskPresence& presence) {
  const auto* data = reinterpret_cast<const T*>(values.values.data());
  const auto* mask = values.mask.data();
  auto* present = presence.present.data();
  for (size_t i = 0; i < presence.present.size(); ++i) {
    present[i] = isPresent(mask[i] == 0, [&] { return data[i]; });
  }
}

// Flags each of `values`' elements in `presence`, of the type its encoder
// declared.
void flagPresence(
    const BitmaskOpaqueValues& values,
    BitmaskPresence& presence) {
  A11_CHECK_EQ(values.mask.size(), values.values.size());
  presence.present.resize(values.values.size());
  if (values.type == at::kInt) {
    flagPresence<int32_t>(values, presence);
  } else {
    flagPresence<int64_t>(values, presence);
  }
}

// Checks that `features`, group `key`'s, can be packed: at most
// kMaxPresenceBitmaskFeatures of them, ARRAYs of INTEGER or BIGINT elements
// alike and OPAQUE ones whose encoder writes their values
// (checkBitmaskOpaqueFeature()).
void checkBitmaskGroup(
    const std::string& key,
    const RowFeatureBinding& features) {
  const auto numFeatures = static_cast<int64_t>(features.numFeatures());
  A11_CHECK_LE(
      numFeatures,
      kMaxPresenceBitmaskFeatures,
      "bitmask encoding supports at most {} features per group, got {} in group '{}'",
      kMaxPresenceBitmaskFeatures,
      numFeatures,
      key);
  std::optional<size_t> firstArray;
  for (size_t f = 0; f < features.numFeatures(); ++f) {
    // An OPAQUE feature, through its encoder.
    if (features.featureValues(f) == FeatureValues::kOpaque) {
      checkBitmaskOpaqueFeature(features.childType(f));
      continue;
    }

    // An ARRAY feature, of the integer type the first one has.
    const auto type = features.scalarType(f);
    A11_CHECK(
        type == at::kInt || type == at::kLong,
        "bitmask encoding only supports INTEGER and BIGINT values, got {} in group '{}'",
        c10::toString(type),
        key);
    if (!firstArray.has_value()) {
      firstArray = f;
      continue;
    }
    A11_CHECK(
        type == features.scalarType(*firstArray),
        "bitmask encoding requires uniform element types within group '{}', but feature {} has {} and feature {} has {}",
        key,
        *firstArray,
        c10::toString(features.scalarType(*firstArray)),
        f,
        c10::toString(type));
  }
}

} // namespace

BitmaskBinding::BitmaskBinding(
    const velox::RowTypePtr& rowType,
    const FeatureSelection& selection,
    const encoder::JaggedFeatureMetadata& jagged) {
  checkKeyedJaggedLengths(jagged);

  // Grouped: a group per selected ROW child, keyed by its name, of all its
  // features.
  const bool grouped = rowType->size() > 0 &&
      rowType->childAt(0)->kind() == velox::TypeKind::ROW;
  if (grouped) {
    groups_.emplace(bindBitmaskGroups(rowType, selection));
    auto resolved = selection.resolveFeatureNames(*rowType);
    keys_ = std::move(resolved.names);
    features_.reserve(keys_.size());
    for (const auto childIdx : resolved.childIndices) {
      features_.push_back(bindBitmaskFeatures(
          velox::asRowType(rowType->childAt(childIdx)), FeatureSelection{}));
    }
  } else {
    // Flat: one group of the selected features.
    keys_.emplace_back(kPresenceBitmaskKey);
    features_.push_back(bindBitmaskFeatures(rowType, selection));
  }

  // Each group packable.
  for (size_t g = 0; g < features_.size(); ++g) {
    checkBitmaskGroup(keys_[g], features_[g]);
  }
  firstPresence_.resize(features_.size());
}

void BitmaskBinding::beginInput(const velox::BaseVector& column) {
  // Flat: the one group reads the column.
  if (!groups_.has_value()) {
    features_[0].beginInput(column);
    return;
  }

  // Grouped: each group's features read their group's stream.
  groups_->beginInput(column);
  for (size_t g = 0; g < features_.size(); ++g) {
    auto* group = groups_->getRowInputStream(g);
    A11_CHECK(group != nullptr, "bitmask group '{}' is missing", keys_[g]);
    features_[g].beginInput(*group);
  }
}

void BitmaskBinding::beginSlice(VectorRange range) {
  slice_ = range;
  if (groups_.has_value()) {
    groups_->beginSlice(range);
  } else {
    features_[0].beginSlice(range);
  }
}

int64_t BitmaskBinding::lengthsInto(size_t g, int64_t* lengths) {
  // No features: every row empty.
  if (features_[g].numFeatures() == 0) {
    std::fill_n(lengths, slice_.size, 0);
    return 0;
  }

  // Feature 0's presence, whose element counts are the group's.
  auto& first = firstPresence_[g];
  encodePresence(g, 0, first);
  std::copy(first.lengths.begin(), first.lengths.end(), lengths);
  return static_cast<int64_t>(first.present.size());
}

void BitmaskBinding::masksInto(size_t g, int32_t* masks) {
  // No masks, no bits to set or features to check.
  auto& features = features_[g];
  const auto& first = firstPresence_[g];
  if (features.numFeatures() == 0 || first.present.empty()) {
    return;
  }

  // Feature 0's bit, as lengthsInto() encoded it; each other feature's, of
  // the same lengths.
  setFeatureBits(first, 0, masks);
  for (size_t f = 1; f < features.numFeatures(); ++f) {
    encodePresence(g, f, featurePresence_);
    checkFeatureLengths(keys_[g], featurePresence_, f, first.lengths);
    setFeatureBits(featurePresence_, f, masks);
  }
}

void BitmaskBinding::encodeGroupInto(size_t g, JaggedFeatureSink& sink) {
  A11_CHECK(
      sink.boundaryRepr() == JaggedRepr::Lengths,
      "a bitmask group writes lengths");

  // The rows' lengths.
  int64_t base = 0;
  auto* lengths = sink.reserveOffsets(slice_.size, base);
  const auto numValues = lengthsInto(g, lengths);

  // Their bitmasks.
  auto* masks =
      reinterpret_cast<int32_t*>(sink.reserveValues(numValues, at::kInt));
  std::fill_n(masks, numValues, 0);
  masksInto(g, masks);
  sink.commit(numValues);
  sink.commitOffsets(slice_.size);
}

void BitmaskBinding::encodePresence(
    size_t g,
    size_t f,
    BitmaskPresence& presence) {
  auto& features = features_[g];
  switch (features.featureValues(f)) {
    // An ARRAY feature: its elements' presence, of its rows.
    case FeatureValues::kArrays: {
      PresenceSink sink(presence);
      auto& arrays = *features.getArrayInputStream(f);
      if (features.scalarType(f) == at::kInt) {
        encodeArrayPresenceInto<int32_t>(
            arrays, features.rows(f), slice_.size, sink);
      } else {
        encodeArrayPresenceInto<int64_t>(
            arrays, features.rows(f), slice_.size, sink);
      }
      return;
    }

    // An OPAQUE feature: its values, as its encoder writes them, a row of
    // the slice each, for a feature the column names no id for; then their
    // presence.
    case FeatureValues::kOpaque: {
      OpaqueValuesSink sink(presence, opaqueValues_);
      JaggedFeatureSink* sinks[] = {&sink};
      const int64_t featureIds[] = {encoder::kNoFeatureId};
      emitOpaqueInto(
          features.childType(f),
          features.getView<std::shared_ptr<void>>(f, slice_),
          bitmaskOpaqueFeatureEncoding(),
          featureIds,
          slice_,
          sinks);
      flagPresence(opaqueValues_, presence);
      return;
    }

    // The bitmask's rules bind no scalar or ROW features.
    case FeatureValues::kScalars:
    case FeatureValues::kRows:
      A11_FAIL(
          "bitmask feature {} is not arrays or OPAQUE", features.featureId(f));
  }
}

const encoder::JaggedFeatureMetadata& bitmaskOpaqueFeatureEncoding() {
  static const auto jagged =
      *encoder::JaggedFeature()
           .lengths()
           .valueEncoding(encoder::DenseFeature().addMask())
           .build()
           .encoding()
           ->jagged();
  return jagged;
}

void checkBitmaskOpaqueFeature(const velox::Type& type) {
  // One that declines the layout throws here.
  encoder::FeatureValueEncoding encoding;
  encoding.set_jagged(bitmaskOpaqueFeatureEncoding());
  const auto values = encoder::routeOpaqueInput(
                          type.as<velox::TypeKind::OPAQUE>().typeIndex(),
                          type.toString(),
                          encoding,
                          encoder::kNoFeatureId)
                          .values;

  // One that accepts it writes integers, as an ARRAY feature holds.
  A11_CHECK(
      values == at::kInt || values == at::kLong,
      "{}'s encoder declares {} values for a presence bitmask's feature, which "
      "takes INTEGER or BIGINT values",
      type.toString(),
      c10::toString(values));
}

TensorPtr encodeBitmask(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  A11_CHECK(
      outputFormat == encoder::FeatureOutputFormat::COMBINED,
      "bitmask valueEncoding requires COMBINED output, got: {}",
      static_cast<int>(outputFormat));
  A11_CHECK(
      vector->typeKind() == velox::TypeKind::ROW,
      "bitmask encoding requires flat ROW<ARRAY<T>...> or grouped ROW<ROW<ARRAY<T>...>...> input, got: {}",
      vector->type()->toString());
  BitmaskBinding input(velox::asRowType(vector->type()), featureIds, jagged);
  input.beginInput(*vector);
  input.beginSlice(range);

  // Every group's lengths, a row of [groups, rows].
  const auto numGroups = static_cast<int64_t>(input.numGroups());
  const auto batchSize = static_cast<int64_t>(range.size);
  auto lengths = at::empty({numGroups * batchSize}, at::kLong);
  auto* lengthsData = lengths.data_ptr<int64_t>();
  std::vector<int64_t> valuesPerGroup(numGroups);
  int64_t totalValues = 0;
  for (int64_t g = 0; g < numGroups; ++g) {
    valuesPerGroup[g] = input.lengthsInto(g, lengthsData + g * batchSize);
    totalValues += valuesPerGroup[g];
  }

  // Their bitmasks, group after group.
  auto masks = at::zeros({totalValues}, at::kInt);
  auto* masksData = masks.data_ptr<int32_t>();
  int64_t valueOffset = 0;
  for (int64_t g = 0; g < numGroups; ++g) {
    input.masksInto(g, masksData + valueOffset);
    valueOffset += valuesPerGroup[g];
  }

  std::vector<std::string> keys;
  keys.reserve(numGroups);
  for (int64_t g = 0; g < numGroups; ++g) {
    keys.push_back(input.key(g));
  }
  auto innerValues = std::make_shared<DenseTensor>(std::move(masks), 0);
  return std::make_shared<KeyedJaggedTensor>(
      std::move(keys), std::move(lengths), std::move(innerValues));
}

} // namespace facebook::a11::detail
