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

#include "a11/encoder/JaggedEncoder.h"

#include <algorithm>
#include <functional>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include <c10/util/hash.h>
#include <folly/Conv.h>

#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/BitmaskEncoder.h"
#include "a11/encoder/BufferPopulate.h"
#include "a11/encoder/DenseEncoder.h"
#include "a11/encoder/Dispatch.h"
#include "a11/encoder/EmbeddingEncoder.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/EventCandidates.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/FeatureGroupEncoder.h"
#include "a11/encoder/JaggedSinks.h"
#include "a11/encoder/MetadataToString.h"
#include "a11/encoder/MetadataView.h"
#include "a11/encoder/OpaqueEncoderRegistry.h"
#include "a11/encoder/SourceViewAdapter.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/WeightedStringEncoder.h"
#include "velox/common/base/Nulls.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::a11::detail {

namespace {

// Resolves which ROW children to encode and in what order for COMBINED
// output formats. If featureIds is set, maps each ID to the corresponding
// ROW child index. If not set, returns all children in positional order.

// Appends the source span [start, start + size) to `ranges`, merging it into
// the last range when the two spans are source-adjacent. A contiguous run thus
// collapses to a single range (one downstream memcpy); interleaved/strided
// spans never merge, so this is a cheap no-op check for them.
void appendCoalescedRange(
    std::vector<VectorRange>& ranges,
    vector_size_t start,
    vector_size_t size) {
  if (!ranges.empty() && ranges.back().offset + ranges.back().size == start) {
    ranges.back().size += size;
  } else {
    ranges.push_back({start, size});
  }
}

// Range null-counter tag asserting the range is null-free, so the count is
// always 0 -- the count-all fast path. Passed to the offset builders so
// `- rangeNullCount(...)` folds to `- 0` at compile time, mirroring the
// NeverNull tag used by flattenDecodedVector.
struct RangeNotNull {
  int64_t operator()(vector_size_t, vector_size_t) const {
    return 0;
  }
};

// Positions between gap checks in writeIfBackToBack: bounds what it writes
// before it finds a gap.
constexpr vector_size_t kGapBlock = 64;

// Writes boundaryOf(pos) to out[pos - begin] for each pos in [begin, end),
// provided the spans [offsets[pos], offsets[pos] + sizes[pos]) are
// back-to-back, each ending where the next starts. The check folds into the
// write loop so the two vectorize as one pass; it runs every kGapBlock
// positions and returns false at the first block with a gap, leaving `out`
// partly written. Requires begin < end.
template <typename TBoundaryOf>
bool writeIfBackToBack(
    const vector_size_t* offsets,
    const vector_size_t* sizes,
    vector_size_t begin,
    vector_size_t end,
    int64_t* out,
    TBoundaryOf boundaryOf) {
  // Fold each span's gap to the next into `gaps`. Sums are unsigned so they
  // cannot overflow.
  const auto last = end - 1;
  for (auto block = begin; block < last; block += kGapBlock) {
    const auto blockEnd = block + std::min(last - block, kGapBlock);
    uint32_t gaps = 0;
    for (auto pos = block; pos < blockEnd; ++pos) {
      const auto spanEnd = static_cast<uint32_t>(offsets[pos]) +
          static_cast<uint32_t>(sizes[pos]);
      gaps |= spanEnd ^ static_cast<uint32_t>(offsets[pos + 1]);
      out[pos - begin] = boundaryOf(pos);
    }
    if (gaps != 0) {
      return false;
    }
  }

  // The last span has no next one to check against.
  out[last - begin] = boundaryOf(last);
  return true;
}

} // namespace

namespace {

TensorPtr encodeFlatKeyedJaggedTensor(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    const FeatureSelection& featureIds,
    VectorRange range);

bool denseRowsEqual(
    const at::Tensor& values,
    int64_t leftStart,
    int64_t leftLength,
    int64_t rightStart,
    int64_t rightLength) {
  return leftLength == rightLength &&
      at::equal(
             values.narrow(0, leftStart, leftLength),
             values.narrow(0, rightStart, rightLength));
}

bool weightedRowsEqual(
    const at::Tensor& keys,
    const at::Tensor& weights,
    int64_t leftStart,
    int64_t leftLength,
    int64_t rightStart,
    int64_t rightLength) {
  return denseRowsEqual(keys, leftStart, leftLength, rightStart, rightLength) &&
      denseRowsEqual(weights, leftStart, leftLength, rightStart, rightLength);
}

size_t hashTensorRow(const at::Tensor& tensor, int64_t start, int64_t length) {
  A11_CHECK(
      tensor.device().is_cpu(),
      "hashTensorRow: expected a CPU tensor, got {}",
      tensor.device().str());
  A11_CHECK(
      tensor.is_contiguous(), "hashTensorRow: expected a contiguous tensor");
  A11_CHECK(
      tensor.dim() == 1,
      "hashTensorRow: expected a 1-D tensor, got {}D",
      tensor.dim());

  return A11_DISPATCH_ALL_TYPES(tensor.scalar_type(), "hashTensorRow", [&] {
    const auto data = tensor.accessor<scalar_t, 1>();
    size_t hash = std::hash<int64_t>{}(length);
    for (int64_t i = 0; i < length; ++i) {
      hash = c10::hash_combine(hash, std::hash<scalar_t>{}(data[start + i]));
    }
    return hash;
  });
}

size_t hashWeightedRow(
    const at::Tensor& keys,
    const at::Tensor& weights,
    int64_t start,
    int64_t length) {
  return c10::hash_combine(
      hashTensorRow(keys, start, length),
      hashTensorRow(weights, start, length));
}

struct RowFingerprint {
  int64_t length;
  size_t hash;

  bool operator==(const RowFingerprint& other) const {
    return length == other.length && hash == other.hash;
  }
};

struct RowFingerprintHasher {
  size_t operator()(const RowFingerprint& fingerprint) const {
    return c10::hash_combine(
        std::hash<int64_t>{}(fingerprint.length), fingerprint.hash);
  }
};

struct DeduplicatedJaggedRow {
  int64_t start;
  int64_t length;
};

struct DeduplicationResult {
  std::vector<DeduplicatedJaggedRow> uniqueRows;
  at::Tensor compactOffsets;
  at::Tensor inverseLookup;
};

// A source row stays as Velox element ranges while we deduplicate. We only
// flatten the unique rows after the inverse lookup is complete, so duplicate
// rows never force us to materialize duplicate tensor values.
struct SourceJaggedRow {
  std::vector<VectorRange> ranges;
  int64_t length;
};

// Build the Long tensors used for Jagged offsets and Dedup indices without
// going through at::tensor(initializer), which keeps dtype and empty-vector
// handling explicit.
at::Tensor longTensorFromVector(const std::vector<int64_t>& values) {
  auto tensor = at::empty({static_cast<int64_t>(values.size())}, at::kLong);
  if (!values.empty()) {
    std::copy(values.begin(), values.end(), tensor.data_ptr<int64_t>());
  }
  return tensor;
}

template <typename IsNullAt>
int64_t countNonNullElements(
    std::span<const VectorRange> ranges,
    const IsNullAt& isNullAt) {
  int64_t count = 0;
  for (const auto& range : ranges) {
    for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
      if (!isNullAt(i)) {
        ++count;
      }
    }
  }
  return count;
}

int64_t countPhysicalElements(std::span<const VectorRange> ranges) {
  int64_t count = 0;
  for (const auto& range : ranges) {
    count += range.size;
  }
  return count;
}

template <typename scalar_t, typename IsNullAt>
size_t hashSourceJaggedRowSkipNulls(
    const velox::DecodedVector& decoded,
    std::span<const VectorRange> ranges,
    int64_t length,
    const IsNullAt& isNullAt) {
  size_t hash = std::hash<int64_t>{}(length);
  for (const auto& range : ranges) {
    for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
      if (!isNullAt(i)) {
        hash = c10::hash_combine(
            hash, std::hash<scalar_t>{}(decoded.valueAt<scalar_t>(i)));
      }
    }
  }
  return hash;
}

template <typename IsNullAt>
bool nextNonNullIndex(
    std::span<const VectorRange> ranges,
    size_t& rangeIdx,
    vector_size_t& pos,
    const IsNullAt& isNullAt,
    vector_size_t& index) {
  while (rangeIdx < ranges.size()) {
    const auto& range = ranges[rangeIdx];
    const auto end = range.offset + range.size;
    while (pos < end) {
      const auto current = pos++;
      if (!isNullAt(current)) {
        index = current;
        return true;
      }
    }
    ++rangeIdx;
    if (rangeIdx < ranges.size()) {
      pos = ranges[rangeIdx].offset;
    }
  }
  return false;
}

template <typename scalar_t, typename IsNullAt>
bool nextNonNullValue(
    const velox::DecodedVector& decoded,
    std::span<const VectorRange> ranges,
    size_t& rangeIdx,
    vector_size_t& pos,
    const IsNullAt& isNullAt,
    scalar_t& value) {
  vector_size_t index = 0;
  if (!nextNonNullIndex(ranges, rangeIdx, pos, isNullAt, index)) {
    return false;
  }
  value = decoded.valueAt<scalar_t>(index);
  return true;
}

template <typename scalar_t, typename IsNullAt>
bool sourceJaggedRowsEqualSkipNulls(
    const velox::DecodedVector& decoded,
    std::span<const VectorRange> leftRanges,
    std::span<const VectorRange> rightRanges,
    const IsNullAt& isNullAt) {
  // Exact check after the fingerprint match. Compare the logical jagged
  // payload, not the physical ranges: skipped nulls are omitted, so a missing
  // feature row and an all-null feature row are both the same empty row.
  size_t leftRangeIdx = 0;
  size_t rightRangeIdx = 0;
  vector_size_t leftPos = leftRanges.empty() ? 0 : leftRanges.front().offset;
  vector_size_t rightPos = rightRanges.empty() ? 0 : rightRanges.front().offset;
  while (true) {
    scalar_t leftValue{};
    scalar_t rightValue{};
    const bool hasLeft = nextNonNullValue<scalar_t>(
        decoded, leftRanges, leftRangeIdx, leftPos, isNullAt, leftValue);
    const bool hasRight = nextNonNullValue<scalar_t>(
        decoded, rightRanges, rightRangeIdx, rightPos, isNullAt, rightValue);
    if (hasLeft != hasRight) {
      return false;
    }
    if (!hasLeft) {
      return true;
    }
    if (leftValue != rightValue) {
      return false;
    }
  }
}

bool nextElementIndex(
    std::span<const VectorRange> ranges,
    size_t& rangeIdx,
    vector_size_t& pos,
    vector_size_t& index) {
  while (rangeIdx < ranges.size()) {
    const auto& range = ranges[rangeIdx];
    const auto end = range.offset + range.size;
    if (pos < end) {
      index = pos++;
      return true;
    }
    ++rangeIdx;
    if (rangeIdx < ranges.size()) {
      pos = ranges[rangeIdx].offset;
    }
  }
  return false;
}

template <typename EqualAt>
bool sourceJaggedRowsEqualPhysical(
    std::span<const VectorRange> leftRanges,
    std::span<const VectorRange> rightRanges,
    const EqualAt& equalAt) {
  size_t leftRangeIdx = 0;
  size_t rightRangeIdx = 0;
  vector_size_t leftPos = leftRanges.empty() ? 0 : leftRanges.front().offset;
  vector_size_t rightPos = rightRanges.empty() ? 0 : rightRanges.front().offset;
  while (true) {
    vector_size_t leftIndex = 0;
    vector_size_t rightIndex = 0;
    const bool hasLeft =
        nextElementIndex(leftRanges, leftRangeIdx, leftPos, leftIndex);
    const bool hasRight =
        nextElementIndex(rightRanges, rightRangeIdx, rightPos, rightIndex);
    if (hasLeft != hasRight) {
      return false;
    }
    if (!hasLeft) {
      return true;
    }
    if (!equalAt(leftIndex, rightIndex)) {
      return false;
    }
  }
}

template <typename scalar_t, typename IsNullAt>
struct SkipNullJaggedArrayDedupPolicy {
  explicit SkipNullJaggedArrayDedupPolicy(const IsNullAt& isNullAt)
      : isNullAt_(isNullAt) {}

  int64_t rowLength(std::span<const VectorRange> ranges) const {
    return countNonNullElements(ranges, isNullAt_);
  }

  size_t hashRow(
      const velox::DecodedVector& decoded,
      std::span<const VectorRange> ranges,
      int64_t length) const {
    return hashSourceJaggedRowSkipNulls<scalar_t>(
        decoded, ranges, length, isNullAt_);
  }

  bool rowsEqual(
      const velox::DecodedVector& decoded,
      std::span<const VectorRange> leftRanges,
      std::span<const VectorRange> rightRanges) const {
    return sourceJaggedRowsEqualSkipNulls<scalar_t>(
        decoded, leftRanges, rightRanges, isNullAt_);
  }

  TensorPtr materializeValues(
      velox::DecodedVector& decoded,
      int64_t totalValues,
      std::span<const VectorRange> ranges) const {
    auto values =
        flattenDecodedVector({totalValues}, ranges, isNullAt_, decoded);
    return std::make_shared<DenseTensor>(std::move(values), 0);
  }

  const IsNullAt& isNullAt_;
};

template <typename scalar_t, typename IsNullAt>
struct NoMaskJaggedArrayDedupPolicy {
  explicit NoMaskJaggedArrayDedupPolicy(const IsNullAt& isNullAt)
      : isNullAt_(isNullAt) {}

  int64_t rowLength(std::span<const VectorRange> ranges) const {
    return countPhysicalElements(ranges);
  }

  size_t hashRow(
      const velox::DecodedVector& decoded,
      std::span<const VectorRange> ranges,
      int64_t length) const {
    size_t hash = std::hash<int64_t>{}(length);
    for (const auto& range : ranges) {
      for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
        const auto value =
            isNullAt_(i) ? scalar_t{} : decoded.valueAt<scalar_t>(i);
        hash = c10::hash_combine(hash, std::hash<scalar_t>{}(value));
      }
    }
    return hash;
  }

  bool rowsEqual(
      const velox::DecodedVector& decoded,
      std::span<const VectorRange> leftRanges,
      std::span<const VectorRange> rightRanges) const {
    return sourceJaggedRowsEqualPhysical(
        leftRanges, rightRanges, [&](vector_size_t left, vector_size_t right) {
          const auto leftValue =
              isNullAt_(left) ? scalar_t{} : decoded.valueAt<scalar_t>(left);
          const auto rightValue =
              isNullAt_(right) ? scalar_t{} : decoded.valueAt<scalar_t>(right);
          return leftValue == rightValue;
        });
  }

  TensorPtr materializeValues(
      velox::DecodedVector& decoded,
      int64_t /*totalValues*/,
      std::span<const VectorRange> ranges) const {
    return encodeDensePrimitive(
        encoder::NullHandling::NO_MASK,
        decoded,
        RowRangesView::implicitOutputRows(ranges));
  }

  const IsNullAt& isNullAt_;
};

template <typename scalar_t, typename IsNullAt>
struct AddMaskJaggedArrayDedupPolicy {
  explicit AddMaskJaggedArrayDedupPolicy(const IsNullAt& isNullAt)
      : isNullAt_(isNullAt) {}

  int64_t rowLength(std::span<const VectorRange> ranges) const {
    return countPhysicalElements(ranges);
  }

  size_t hashRow(
      const velox::DecodedVector& decoded,
      std::span<const VectorRange> ranges,
      int64_t length) const {
    size_t hash = std::hash<int64_t>{}(length);
    for (const auto& range : ranges) {
      for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
        const bool valid = !isNullAt_(i);
        const auto value = valid ? decoded.valueAt<scalar_t>(i) : scalar_t{};
        hash = c10::hash_combine(hash, std::hash<bool>{}(valid));
        hash = c10::hash_combine(hash, std::hash<scalar_t>{}(value));
      }
    }
    return hash;
  }

  bool rowsEqual(
      const velox::DecodedVector& decoded,
      std::span<const VectorRange> leftRanges,
      std::span<const VectorRange> rightRanges) const {
    return sourceJaggedRowsEqualPhysical(
        leftRanges, rightRanges, [&](vector_size_t left, vector_size_t right) {
          const bool leftValid = !isNullAt_(left);
          const bool rightValid = !isNullAt_(right);
          if (leftValid != rightValid) {
            return false;
          }
          return !leftValid ||
              decoded.valueAt<scalar_t>(left) ==
              decoded.valueAt<scalar_t>(right);
        });
  }

  TensorPtr materializeValues(
      velox::DecodedVector& decoded,
      int64_t /*totalValues*/,
      std::span<const VectorRange> ranges) const {
    return encodeDensePrimitive(
        encoder::NullHandling::ADD_MASK,
        decoded,
        RowRangesView::implicitOutputRows(ranges));
  }

  const IsNullAt& isNullAt_;
};

template <bool kIdentityMapping, typename scalar_t, typename NullPolicy>
TensorPtr encodeDeduplicatedJaggedArrayTyped(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    vector_size_t totalBatchRows,
    velox::DecodedVector& decodedElems,
    const NullPolicy& nullPolicy) {
  // Fused MAP<feature_id, ARRAY<T>> dedup. The normal jagged path first
  // materializes every row as a JaggedTensor and then compacts duplicates. This
  // path hashes/compares source ranges first and only flattens unique rows.
  const auto* arrayVector = decoded.base()->asChecked<velox::ArrayVectorBase>();
  const auto* arraySizes = arrayVector->rawSizes();
  const auto* arrayOffsets = arrayVector->rawOffsets();

  std::vector<SourceJaggedRow> uniqueRows;
  std::vector<int64_t> compactOffsets;
  std::vector<int64_t> inverseLookup;
  std::unordered_map<RowFingerprint, std::vector<int64_t>, RowFingerprintHasher>
      uniqueRowsByFingerprint;

  uniqueRows.reserve(totalBatchRows);
  compactOffsets.reserve(totalBatchRows);
  inverseLookup.reserve(totalBatchRows);
  uniqueRowsByFingerprint.reserve(totalBatchRows);

  int64_t compactValueOffset = 0;
  // rows.outputRowIds is parallel to rows.ranges and sorted ascending; a single
  // cursor advances across the per-row loop, consuming each row's entries in
  // turn. Dedup requires the explicit-row form (checked).
  const auto outputRowIds = rows.explicitOutputRowIds();
  size_t entry = 0;
  for (vector_size_t row = 0; row < totalBatchRows; ++row) {
    // A missing feature contributes no ranges for this row; each null policy
    // defines whether null inner elements contribute to the logical row
    // payload.
    std::vector<VectorRange> currentRanges;
    while (entry < outputRowIds.size() && outputRowIds[entry] == row) {
      const auto pos = rows.ranges[entry].offset;
      const bool isNull = decoded.isNullAt(pos);
      vector_size_t baseIdx;
      if constexpr (kIdentityMapping) {
        baseIdx = pos;
      } else {
        baseIdx = decoded.index(pos);
      }
      if (!isNull && arraySizes[baseIdx] > 0) {
        currentRanges.push_back({arrayOffsets[baseIdx], arraySizes[baseIdx]});
      }
      ++entry;
    }

    const auto currentRangesSpan = std::span<const VectorRange>{currentRanges};
    const int64_t length = nullPolicy.rowLength(currentRangesSpan);
    // Length is part of the fingerprint so rows with different logical jagged
    // lengths cannot collide into the same candidate bucket solely by hash.
    const auto fingerprintHash =
        nullPolicy.hashRow(decodedElems, currentRangesSpan, length);
    const RowFingerprint fingerprint{length, fingerprintHash};

    auto& candidateRows = uniqueRowsByFingerprint[fingerprint];
    std::optional<int64_t> existingIndex;
    for (const auto candidateIndex : candidateRows) {
      const auto& candidate = uniqueRows.at(candidateIndex);
      if (nullPolicy.rowsEqual(
              decodedElems,
              currentRangesSpan,
              std::span<const VectorRange>{candidate.ranges})) {
        existingIndex = candidateIndex;
        break;
      }
    }

    if (existingIndex.has_value()) {
      inverseLookup.push_back(*existingIndex);
      continue;
    }

    const auto uniqueIndex = static_cast<int64_t>(uniqueRows.size());
    inverseLookup.push_back(uniqueIndex);
    candidateRows.push_back(uniqueIndex);
    uniqueRows.push_back({std::move(currentRanges), length});
    compactOffsets.push_back(compactValueOffset);
    // compactValueOffset tracks stored values for unique rows. The final
    // inverseLookup length is the original batch row count and does not decide
    // the compact value tensor size.
    compactValueOffset += length;
  }

  size_t compactRangeCount = 0;
  for (const auto& row : uniqueRows) {
    compactRangeCount += row.ranges.size();
  }
  std::vector<VectorRange> compactRanges;
  compactRanges.reserve(compactRangeCount);
  for (const auto& row : uniqueRows) {
    compactRanges.insert(
        compactRanges.end(), row.ranges.begin(), row.ranges.end());
  }

  // Materialize only the unique-row ranges. compactOffsets indexes these
  // compact values; inverseLookup maps every original batch row to one compact
  // row in the DedupTensor.
  auto values = nullPolicy.materializeValues(
      decodedElems,
      compactValueOffset,
      std::span<const VectorRange>{compactRanges});
  auto compactJagged = std::make_shared<JaggedTensor>(
      std::move(values), longTensorFromVector(compactOffsets));
  return std::make_shared<DedupTensor>(
      std::move(compactJagged), longTensorFromVector(inverseLookup));
}

template <bool kIdentityMapping, typename IsNullAt>
TensorPtr encodeDeduplicatedJaggedArrayImpl(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    vector_size_t totalBatchRows,
    velox::DecodedVector& decodedElems,
    encoder::NullHandling nullHandling,
    const IsNullAt& isNullAt) {
  return A11_DISPATCH_ALL_TYPES(
      toScalarType(decodedElems.base()->typeKind()),
      "encodeDeduplicatedJaggedArray",
      [&]() -> TensorPtr {
        switch (nullHandling) {
          case encoder::NullHandling::SKIP: {
            SkipNullJaggedArrayDedupPolicy<scalar_t, IsNullAt> policy(isNullAt);
            return encodeDeduplicatedJaggedArrayTyped<
                kIdentityMapping,
                scalar_t>(decoded, rows, totalBatchRows, decodedElems, policy);
          }
          case encoder::NullHandling::NO_MASK: {
            NoMaskJaggedArrayDedupPolicy<scalar_t, IsNullAt> policy(isNullAt);
            return encodeDeduplicatedJaggedArrayTyped<
                kIdentityMapping,
                scalar_t>(decoded, rows, totalBatchRows, decodedElems, policy);
          }
          case encoder::NullHandling::ADD_MASK: {
            AddMaskJaggedArrayDedupPolicy<scalar_t, IsNullAt> policy(isNullAt);
            return encodeDeduplicatedJaggedArrayTyped<
                kIdentityMapping,
                scalar_t>(decoded, rows, totalBatchRows, decodedElems, policy);
          }
        }
        A11_FAIL(
            "encodeDeduplicatedJaggedArray: unsupported NullHandling {}",
            static_cast<int>(nullHandling));
      });
}

template <bool kIdentityMapping>
TensorPtr encodeDeduplicatedJaggedArray(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    vector_size_t totalBatchRows,
    velox::DecodedVector& decodedElems,
    encoder::NullHandling nullHandling) {
  if (decodedElems.hasNulls()) {
    return encodeDeduplicatedJaggedArrayImpl<kIdentityMapping>(
        decoded,
        rows,
        totalBatchRows,
        decodedElems,
        nullHandling,
        [&](vector_size_t i) { return decodedElems.isNullAt(i); });
  }
  return encodeDeduplicatedJaggedArrayImpl<kIdentityMapping>(
      decoded, rows, totalBatchRows, decodedElems, nullHandling, NeverNull{});
}

template <typename key_t, typename weight_t, typename IsNullAt>
size_t hashSourceWeightedJaggedRow(
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedWeights,
    std::span<const VectorRange> ranges,
    int64_t length,
    const IsNullAt& isNullAt) {
  size_t hash = std::hash<int64_t>{}(length);
  for (const auto& range : ranges) {
    for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
      if (!isNullAt(i)) {
        hash = c10::hash_combine(
            hash, std::hash<key_t>{}(decodedKeys.valueAt<key_t>(i)));
        hash = c10::hash_combine(
            hash, std::hash<weight_t>{}(decodedWeights.valueAt<weight_t>(i)));
      }
    }
  }
  return hash;
}

template <typename key_t, typename weight_t, typename IsNullAt>
bool sourceWeightedJaggedRowsEqual(
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedWeights,
    std::span<const VectorRange> leftRanges,
    std::span<const VectorRange> rightRanges,
    const IsNullAt& isNullAt) {
  size_t leftRangeIdx = 0;
  size_t rightRangeIdx = 0;
  vector_size_t leftPos = leftRanges.empty() ? 0 : leftRanges.front().offset;
  vector_size_t rightPos = rightRanges.empty() ? 0 : rightRanges.front().offset;
  while (true) {
    vector_size_t leftIndex = 0;
    vector_size_t rightIndex = 0;
    const bool hasLeft = nextNonNullIndex(
        leftRanges, leftRangeIdx, leftPos, isNullAt, leftIndex);
    const bool hasRight = nextNonNullIndex(
        rightRanges, rightRangeIdx, rightPos, isNullAt, rightIndex);
    if (hasLeft != hasRight) {
      return false;
    }
    if (!hasLeft) {
      return true;
    }
    if (decodedKeys.valueAt<key_t>(leftIndex) !=
            decodedKeys.valueAt<key_t>(rightIndex) ||
        decodedWeights.valueAt<weight_t>(leftIndex) !=
            decodedWeights.valueAt<weight_t>(rightIndex)) {
      return false;
    }
  }
}

template <
    bool kIdentityMapping,
    typename IsNullAt,
    typename HashRow,
    typename RowsEqual>
TensorPtr encodeDeduplicatedWeightedJaggedMapWithRowOps(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    vector_size_t totalBatchRows,
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedWeights,
    const IsNullAt& isNullAt,
    HashRow&& hashRow,
    RowsEqual&& rowsEqual) {
  // Shared fused MAP<feature_id, MAP<key, weight>> dedup core. HashRow and
  // RowsEqual are supplied by the key/weight typed wrapper; all paths produce
  // DedupTensor(JaggedTensor(DenseWeightedTensor)).
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  const auto* mapSizes = mapVector->rawSizes();
  const auto* mapOffsets = mapVector->rawOffsets();

  std::vector<SourceJaggedRow> uniqueRows;
  std::vector<int64_t> compactOffsets;
  std::vector<int64_t> inverseLookup;
  std::unordered_map<RowFingerprint, std::vector<int64_t>, RowFingerprintHasher>
      uniqueRowsByFingerprint;

  uniqueRows.reserve(totalBatchRows);
  compactOffsets.reserve(totalBatchRows);
  inverseLookup.reserve(totalBatchRows);
  uniqueRowsByFingerprint.reserve(totalBatchRows);

  int64_t compactValueOffset = 0;
  // rows.outputRowIds is parallel to rows.ranges and sorted ascending; a single
  // cursor advances across the per-row loop, consuming each row's entries in
  // turn. Dedup requires the explicit-row form (checked).
  const auto outputRowIds = rows.explicitOutputRowIds();
  size_t entry = 0;
  for (vector_size_t row = 0; row < totalBatchRows; ++row) {
    // As in the unweighted path, currentRanges describes the source inner-map
    // entries for this feature and row. Null keys or weights are skipped by
    // isNullAt, so all-null maps deduplicate with missing feature rows.
    std::vector<VectorRange> currentRanges;
    while (entry < outputRowIds.size() && outputRowIds[entry] == row) {
      const auto pos = rows.ranges[entry].offset;
      const bool isNull = decoded.isNullAt(pos);
      vector_size_t baseIdx;
      if constexpr (kIdentityMapping) {
        baseIdx = pos;
      } else {
        baseIdx = decoded.index(pos);
      }
      if (!isNull && mapSizes[baseIdx] > 0) {
        currentRanges.push_back({mapOffsets[baseIdx], mapSizes[baseIdx]});
      }
      ++entry;
    }

    const auto currentRangesSpan = std::span<const VectorRange>{currentRanges};
    const int64_t length = countNonNullElements(currentRangesSpan, isNullAt);
    const RowFingerprint fingerprint{
        length, hashRow(currentRangesSpan, length)};

    auto& candidateRows = uniqueRowsByFingerprint[fingerprint];
    std::optional<int64_t> existingIndex;
    for (const auto candidateIndex : candidateRows) {
      const auto& candidate = uniqueRows.at(candidateIndex);
      if (rowsEqual(
              currentRangesSpan,
              std::span<const VectorRange>{candidate.ranges})) {
        existingIndex = candidateIndex;
        break;
      }
    }

    if (existingIndex.has_value()) {
      inverseLookup.push_back(*existingIndex);
      continue;
    }

    const auto uniqueIndex = static_cast<int64_t>(uniqueRows.size());
    inverseLookup.push_back(uniqueIndex);
    candidateRows.push_back(uniqueIndex);
    uniqueRows.push_back({std::move(currentRanges), length});
    compactOffsets.push_back(compactValueOffset);
    compactValueOffset += length;
  }

  size_t compactRangeCount = 0;
  for (const auto& row : uniqueRows) {
    compactRangeCount += row.ranges.size();
  }
  std::vector<VectorRange> compactRanges;
  compactRanges.reserve(compactRangeCount);
  for (const auto& row : uniqueRows) {
    compactRanges.insert(
        compactRanges.end(), row.ranges.begin(), row.ranges.end());
  }

  // Flatten compact keys and weights in lockstep from the same unique source
  // ranges. Both tensors have compactValueOffset elements.
  auto compactRangesSpan = std::span<const VectorRange>{compactRanges};
  auto keyTensor = flattenDecodedVector(
      {compactValueOffset}, compactRangesSpan, isNullAt, decodedKeys);
  auto weightTensor = flattenDecodedVector(
      {compactValueOffset}, compactRangesSpan, isNullAt, decodedWeights);
  auto compactJagged = std::make_shared<JaggedTensor>(
      std::make_shared<DenseWeightedTensor>(
          std::move(keyTensor), std::move(weightTensor), 0),
      longTensorFromVector(compactOffsets));
  return std::make_shared<DedupTensor>(
      std::move(compactJagged), longTensorFromVector(inverseLookup));
}

template <
    bool kIdentityMapping,
    typename key_t,
    typename weight_t,
    typename IsNullAt>
TensorPtr encodeDeduplicatedWeightedJaggedMapTyped(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    vector_size_t totalBatchRows,
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedWeights,
    const IsNullAt& isNullAt) {
  return encodeDeduplicatedWeightedJaggedMapWithRowOps<kIdentityMapping>(
      decoded,
      rows,
      totalBatchRows,
      decodedKeys,
      decodedWeights,
      isNullAt,
      [&](std::span<const VectorRange> ranges, int64_t length) {
        return hashSourceWeightedJaggedRow<key_t, weight_t>(
            decodedKeys, decodedWeights, ranges, length, isNullAt);
      },
      [&](std::span<const VectorRange> leftRanges,
          std::span<const VectorRange> rightRanges) {
        return sourceWeightedJaggedRowsEqual<key_t, weight_t>(
            decodedKeys, decodedWeights, leftRanges, rightRanges, isNullAt);
      });
}

template <bool kIdentityMapping, typename IsNullAt>
TensorPtr encodeDeduplicatedWeightedJaggedMapImpl(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    vector_size_t totalBatchRows,
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedWeights,
    const IsNullAt& isNullAt) {
  return A11_DISPATCH_ALL_TYPES(
      toScalarType(decodedKeys.base()->typeKind()),
      "encodeDeduplicatedWeightedJaggedMapKeys",
      [&] {
        using key_t = scalar_t;
        return A11_DISPATCH_ALL_TYPES(
            toScalarType(decodedWeights.base()->typeKind()),
            "encodeDeduplicatedWeightedJaggedMapWeights",
            [&] {
              using weight_t = scalar_t;
              return encodeDeduplicatedWeightedJaggedMapTyped<
                  kIdentityMapping,
                  key_t,
                  weight_t>(
                  decoded,
                  rows,
                  totalBatchRows,
                  decodedKeys,
                  decodedWeights,
                  isNullAt);
            });
      });
}

template <bool kIdentityMapping>
TensorPtr encodeDeduplicatedWeightedJaggedMap(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    vector_size_t totalBatchRows) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  velox::DecodedVector decodedKeys(*mapVector->mapKeys());
  velox::DecodedVector decodedWeights(*mapVector->mapValues());

  if (decodedKeys.hasNulls() || decodedWeights.hasNulls()) {
    return encodeDeduplicatedWeightedJaggedMapImpl<kIdentityMapping>(
        decoded,
        rows,
        totalBatchRows,
        decodedKeys,
        decodedWeights,
        [&](vector_size_t i) {
          return decodedKeys.isNullAt(i) || decodedWeights.isNullAt(i);
        });
  }
  return encodeDeduplicatedWeightedJaggedMapImpl<kIdentityMapping>(
      decoded, rows, totalBatchRows, decodedKeys, decodedWeights, NeverNull{});
}

template <typename EqualFn, typename HashFn>
DeduplicationResult deduplicateJaggedOffsets(
    const JaggedTensor& jagged,
    const at::Tensor& valueTensor,
    EqualFn&& equalFn,
    HashFn&& hashFn) {
  const auto offsets = jagged.offsets().to(at::kLong);
  A11_CHECK(
      offsets.dim() == 1,
      "deduplicateJaggedOffsets expects 1-D per-feature offsets, got {}D",
      offsets.dim());
  A11_CHECK(
      offsets.device().is_cpu(),
      "deduplicateJaggedOffsets expects CPU offsets, got {}",
      offsets.device().str());
  const auto offsetsAccessor = offsets.accessor<int64_t, 1>();
  const auto batchSize = offsets.size(0);
  const auto totalValues = valueTensor.size(0);

  std::vector<DeduplicatedJaggedRow> uniqueRows;
  std::vector<int64_t> compactOffsets;
  std::vector<int64_t> inverseLookup;
  std::unordered_map<RowFingerprint, std::vector<int64_t>, RowFingerprintHasher>
      uniqueRowsByFingerprint;

  uniqueRows.reserve(batchSize);
  compactOffsets.reserve(batchSize);
  inverseLookup.reserve(batchSize);
  uniqueRowsByFingerprint.reserve(batchSize);

  int64_t compactValueOffset = 0;
  for (int64_t row = 0; row < batchSize; ++row) {
    const int64_t start = offsetsAccessor[row];
    const int64_t end =
        row + 1 < batchSize ? offsetsAccessor[row + 1] : totalValues;
    const int64_t length = end - start;

    const RowFingerprint fingerprint{length, hashFn(start, length)};
    auto& candidateRows = uniqueRowsByFingerprint[fingerprint];
    std::optional<int64_t> existingIndex;
    for (const auto candidateIndex : candidateRows) {
      const auto& candidate = uniqueRows.at(candidateIndex);
      if (equalFn(start, length, candidate.start, candidate.length)) {
        existingIndex = candidateIndex;
        break;
      }
    }

    if (existingIndex.has_value()) {
      inverseLookup.push_back(*existingIndex);
      continue;
    }

    inverseLookup.push_back(uniqueRows.size());
    candidateRows.push_back(static_cast<int64_t>(uniqueRows.size()));
    uniqueRows.push_back({start, length});
    compactOffsets.push_back(compactValueOffset);
    compactValueOffset += length;
  }

  return {
      std::move(uniqueRows),
      at::tensor(compactOffsets, offsets.options()),
      at::tensor(inverseLookup, offsets.options())};
}

at::Tensor compactRows(
    const at::Tensor& tensor,
    const std::vector<DeduplicatedJaggedRow>& rows) {
  std::vector<at::Tensor> slices;
  slices.reserve(rows.size());
  for (const auto& row : rows) {
    slices.push_back(tensor.narrow(0, row.start, row.length));
  }
  return slices.empty() ? tensor.narrow(0, 0, 0) : at::cat(slices, 0);
}

TensorPtr deduplicateJaggedTensor(const TensorPtr& tensor) {
  const auto* jagged = as<const JaggedTensor>(tensor.get());
  if (auto* values = try_as<DenseTensor>(jagged->values().get())) {
    const auto valueTensor = values->tensor().contiguous();
    auto dedup = deduplicateJaggedOffsets(
        *jagged,
        valueTensor,
        [&](int64_t leftStart,
            int64_t leftLength,
            int64_t rightStart,
            int64_t rightLength) {
          return denseRowsEqual(
              valueTensor, leftStart, leftLength, rightStart, rightLength);
        },
        [&](int64_t start, int64_t length) {
          return hashTensorRow(valueTensor, start, length);
        });
    auto compactValues = compactRows(valueTensor, dedup.uniqueRows);
    auto compactJagged = std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(std::move(compactValues), 0),
        std::move(dedup.compactOffsets));
    return std::make_shared<DedupTensor>(
        std::move(compactJagged), std::move(dedup.inverseLookup));
  }

  if (auto* values = try_as<DenseWeightedTensor>(jagged->values().get())) {
    const auto keyTensor = values->tensor().contiguous();
    const auto weightTensor = values->weights().contiguous();
    auto dedup = deduplicateJaggedOffsets(
        *jagged,
        keyTensor,
        [&](int64_t leftStart,
            int64_t leftLength,
            int64_t rightStart,
            int64_t rightLength) {
          return weightedRowsEqual(
              keyTensor,
              weightTensor,
              leftStart,
              leftLength,
              rightStart,
              rightLength);
        },
        [&](int64_t start, int64_t length) {
          return hashWeightedRow(keyTensor, weightTensor, start, length);
        });
    auto compactKeys = compactRows(keyTensor, dedup.uniqueRows);
    auto compactWeights = compactRows(weightTensor, dedup.uniqueRows);
    auto compactJagged = std::make_shared<JaggedTensor>(
        std::make_shared<DenseWeightedTensor>(
            std::move(compactKeys), std::move(compactWeights), 0),
        std::move(dedup.compactOffsets));
    return std::make_shared<DedupTensor>(
        std::move(compactJagged), std::move(dedup.inverseLookup));
  }

  A11_FAIL("deduplicateJaggedTensor: unsupported jagged value type");
}

std::unordered_set<int64_t> deduplicateFeatureIdSet(
    const encoder::JaggedFeatureMetadata& jagged) {
  std::unordered_set<int64_t> ids;
  if (jagged.deduplicateFeatureIds().has_value()) {
    ids.insert(
        jagged.deduplicateFeatureIds()->begin(),
        jagged.deduplicateFeatureIds()->end());
  }
  return ids;
}

// A WEIGHTED encoding carries key/weight pairs, and only SKIP null handling is
// defined for them: a masked or zero-filled pair has no meaning.
bool weightedNullHandlingSupported(
    const encoder::JaggedFeatureMetadata& jagged) {
  const encoder::MetadataView values{*jagged.valueEncoding()};
  return !values.isWeighted() || values.skipsNulls();
}

void deduplicateJaggedEntries(
    std::vector<DictTensor<int64_t>::TEntry>& entries,
    const std::unordered_set<int64_t>& deduplicateFeatureIds) {
  if (deduplicateFeatureIds.empty()) {
    return;
  }
  for (auto& [featureId, tensor] : entries) {
    if (deduplicateFeatureIds.contains(featureId) &&
        try_as<DedupTensor>(tensor.get()) == nullptr) {
      tensor = deduplicateJaggedTensor(tensor);
    }
  }
}

// Picks the per-span null counter for an array's elements once (out of the hot
// loop) and hands it to `fn` as a branch-free callable. The identity branch is
// where an absent base null buffer legitimately means "no nulls"; the
// dictionary/constant case must consult isNullAt regardless of the base buffer,
// since its nulls may live at the decode level rather than in
// base()->rawNulls().
template <typename TFunc>
void withArrayNullCounter(
    const velox::DecodedVector& decodedElems,
    TFunc&& fn) {
  if (decodedElems.isIdentityMapping()) {
    const uint64_t* const elemNulls = decodedElems.base()->rawNulls();
    if (elemNulls == nullptr) {
      // Identity with no base null buffer: no nulls, so every span counts 0.
      fn(RangeNotNull{});
    } else {
      // Identity with a base null buffer: word-parallel count over the span.
      fn([elemNulls](vector_size_t start, vector_size_t end) -> int64_t {
        return static_cast<int64_t>(velox::bits::countNulls(
            elemNulls,
            static_cast<uint32_t>(start),
            static_cast<uint32_t>(end)));
      });
    }
  } else {
    // Dictionary/constant wrapping: nulls may live at the decode level, not in
    // the base buffer, so consult isNullAt per element (an absent base buffer
    // does NOT imply no nulls here).
    fn([&decodedElems](vector_size_t start, vector_size_t end) -> int64_t {
      int64_t nulls = 0;
      for (vector_size_t j = start; j < end; ++j) {
        if (decodedElems.isNullAt(j)) {
          ++nulls;
        }
      }
      return nulls;
    });
  }
}

// Defined later (near encodeJaggedArray); forward-declared so the map/weighted
// paths below can build boundaries via RowRangesView before the definition.
// Writes `repr`'s boundaries -- REBASED cumulative offsets (cumulative + base)
// or per-row lengths -- into `offsetsDst` (rows.numRows int64 slots) and fills
// out.ranges + out.totalElements.
template <bool kIdentityMapping, typename TRangeNullCount>
void encodeJaggedOffsetsImpl(
    const velox::DecodedVector& decoded,
    TRangeNullCount rangeNullCount,
    const RowRangesView& rows,
    int64_t* offsetsDst,
    int64_t base,
    JaggedArrayInfo& out,
    JaggedRepr repr);

// Map analogue of withArrayNullCounter: picks the per-span (key-or-value) null
// counter for a MAP's entries and hands it to `fn`. The single-buffer
// word-parallel shortcuts require BOTH sides identity (only then does an absent
// base buffer mean that side is null-free, and does countNulls over the base
// buffer align with the entry span; for dictionary wrapping, decode-level nulls
// are not in base()->rawNulls()); otherwise it falls back to a per-element
// key-or-value isNullAt scan.
template <typename TFunc>
void withMapNullCounter(
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedValues,
    TFunc&& fn) {
  if (decodedKeys.isIdentityMapping() && decodedValues.isIdentityMapping()) {
    const uint64_t* const keyNulls = decodedKeys.base()->rawNulls();
    const uint64_t* const valueNulls = decodedValues.base()->rawNulls();
    if (keyNulls == nullptr && valueNulls == nullptr) {
      // No nulls on either side.
      fn(RangeNotNull{});
      return;
    }
    if (keyNulls == nullptr) {
      // Clean keys: only value nulls drop entries -> count values
      // word-parallel.
      fn([valueNulls](vector_size_t start, vector_size_t end) -> int64_t {
        return static_cast<int64_t>(velox::bits::countNulls(
            valueNulls,
            static_cast<uint32_t>(start),
            static_cast<uint32_t>(end)));
      });
      return;
    }
    if (valueNulls == nullptr) {
      // Clean values: only key nulls drop entries -> count keys word-parallel.
      fn([keyNulls](vector_size_t start, vector_size_t end) -> int64_t {
        return static_cast<int64_t>(velox::bits::countNulls(
            keyNulls,
            static_cast<uint32_t>(start),
            static_cast<uint32_t>(end)));
      });
      return;
    }
    // Both sides carry a null buffer: fall through to the per-element OR (the
    // key-or-value combine has no single-buffer word-parallel form).
  }
  // Non-identity wrapping, or both buffers present: consult isNullAt per
  // element.
  fn([&decodedKeys, &decodedValues](
         vector_size_t start, vector_size_t end) -> int64_t {
    int64_t nulls = 0;
    for (vector_size_t j = start; j < end; ++j) {
      if (decodedKeys.isNullAt(j) || decodedValues.isNullAt(j)) {
        ++nulls;
      }
    }
    return nulls;
  });
}

// Defined later in this TU's anonymous namespace (near emitWeightedInto);
// forward-declared so the allocating encodeWeightedJaggedMapImpl below can
// route through the shared weighted offset+flatten core via a one-shot
// TensorSink.
template <bool kIdentityMapping>
void emitWeightedInto(
    const velox::DecodedVector& decoded,
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedValues,
    bool anyNulls,
    const RowRangesView& rows,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink);

// Allocating peer of the precomputed-keys emitWeightedInto core: drives a
// one-shot TensorSink through that shared core and returns the JaggedTensor it
// assembles.  Uses `scratch.ranges` across per-feature calls.
//
// Takes the map's key/value DecodedVectors and their combined null state
// precomputed by the caller. In the combined multi-feature path these are
// derived once from the shared inner map, so the (definitive, full-buffer) null
// scan and the key/value decode are not repeated per feature -- otherwise the
// cost is O(numFeatures x innerEntries).
template <bool kIdentityMapping>
TensorPtr encodeWeightedJaggedMapImpl(
    const velox::DecodedVector& decoded,
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedValues,
    bool anyNulls,
    const RowRangesView& rows,
    JaggedArrayInfo& scratch,
    JaggedRepr repr) {
  TensorSink sink(repr);
  emitWeightedInto<kIdentityMapping>(
      decoded, decodedKeys, decodedValues, anyNulls, rows, scratch, sink);
  return std::move(sink).takeResult();
}

// Decodes the map's keys/values and computes their combined null state, then
// delegates. For callers whose `decoded` differs per call (single-feature and
// ROW-of-maps paths), where the null scan is not redundant.
template <bool kIdentityMapping>
TensorPtr encodeWeightedJaggedMapImpl(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    JaggedArrayInfo& scratch,
    JaggedRepr repr) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  velox::DecodedVector decodedKeys(*mapVector->mapKeys());
  velox::DecodedVector decodedValues(*mapVector->mapValues());
  // hasNulls() is definitive (unlike mayHaveNulls()) and normalizes away a
  // flagged-but-clean null buffer, so a run with a null key or weight takes the
  // gather path and a clean run takes the NeverNull bulk copy. Values (weights)
  // are more likely to carry nulls than keys, so scan values first: `||`
  // short-circuits past the key scan whenever a value null is found.
  const bool anyNulls = decodedValues.hasNulls() || decodedKeys.hasNulls();
  return encodeWeightedJaggedMapImpl<kIdentityMapping>(
      decoded, decodedKeys, decodedValues, anyNulls, rows, scratch, repr);
}

// Convenience wrapper for one-shot single-feature MAP<K, V> encoding.
// Allocates a local scratch and delegates to encodeWeightedJaggedMapImpl.
template <bool kIdentityMapping>
TensorPtr encodeWeightedJaggedMapImpl(
    const velox::DecodedVector& decoded,
    std::optional<std::span<const VectorRange>> ranges,
    JaggedRepr repr) {
  VectorRange defaultRange{0, decoded.size()};
  auto effectiveRanges =
      ranges.has_value() ? *ranges : std::span{&defaultRange, 1};
  JaggedArrayInfo scratch;
  return encodeWeightedJaggedMapImpl<kIdentityMapping>(
      decoded,
      RowRangesView::implicitOutputRows(effectiveRanges),
      scratch,
      repr);
}

TensorPtr encodeWeightedJaggedMap(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& metadata,
    std::optional<std::span<const VectorRange>> ranges) {
  A11_CHECK(
      encoder::MetadataView{*metadata.valueEncoding()}.skipsNulls(),
      "FLAT_WEIGHTED requires NullHandling::SKIP");
  velox::DecodedVector decoded(*vector);

  const auto repr = boundaryRepr(metadata);
  if (decoded.isIdentityMapping()) {
    return encodeWeightedJaggedMapImpl<true>(decoded, ranges, repr);
  }
  return encodeWeightedJaggedMapImpl<false>(decoded, ranges, repr);
}

template <typename TKey, bool kIdentityMapping>
std::vector<DictTensor<int64_t>::TEntry> encodeJaggedFlatWeightedMapImpl(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const std::vector<int64_t>& featureIds,
    std::optional<std::span<const VectorRange>> inputRanges) {
  A11_CHECK(
      encoder::MetadataView{*metadata.valueEncoding()}.skipsNulls(),
      "FLAT_WEIGHTED requires NullHandling::SKIP");

  const auto* outerMap = decoded.base()->asChecked<velox::MapVector>();
  auto numFeatures = static_cast<int64_t>(featureIds.size());

  const FeatureKeyIndex featureIdToIdx(featureIds);

  const auto& mapValues = outerMap->mapValues();
  velox::DecodedVector decodedVals(*mapValues);

  // Hoist the inner map's key/value decode and (definitive, full-buffer) null
  // scan out of the per-feature loop below: decodedVals is shared across all
  // features, so its null state is identical for every one -- rescanning it per
  // feature would be O(numFeatures x innerEntries).
  const auto* innerMap = decodedVals.base()->asChecked<velox::MapVector>();
  velox::DecodedVector decodedInnerKeys(*innerMap->mapKeys());
  velox::DecodedVector decodedInnerValues(*innerMap->mapValues());
  // Values first: they are more likely to carry nulls than keys, so `||`
  // short-circuits past the key scan when a value null is present.
  const bool innerAnyNulls =
      decodedInnerValues.hasNulls() || decodedInnerKeys.hasNulls();

  // Thread-local scratch reused across batches so the per-feature range/rowId
  // buffers keep their capacity instead of being reallocated every call.
  thread_local std::vector<RowRanges> perFeatureScratch;
  collectPerFeatureRangesInto<TKey>(
      decoded, featureIdToIdx, numFeatures, inputRanges, perFeatureScratch);
  const auto& perFeatureRanges = perFeatureScratch;
  auto batchRows = totalBatchRows(inputRanges, decoded.size());
  // Only feature IDs listed in metadata.deduplicateFeatureIds are wrapped in a
  // DedupTensor. Other features keep the existing weighted jagged encoding.
  const auto deduplicateIds = deduplicateFeatureIdSet(metadata);

  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(numFeatures);

  // Hoist scratch across features.
  JaggedArrayInfo scratch;
  auto encodeFeature = [&]<bool kValuesIdentity>(int64_t i) -> TensorPtr {
    const auto& owned = perFeatureRanges[i];
    if (deduplicateIds.contains(featureIds[i])) {
      return encodeDeduplicatedWeightedJaggedMap<kValuesIdentity>(
          decodedVals, owned, batchRows);
    }
    return encodeWeightedJaggedMapImpl<kValuesIdentity>(
        decodedVals,
        decodedInnerKeys,
        decodedInnerValues,
        innerAnyNulls,
        owned,
        scratch,
        boundaryRepr(metadata));
  };

  if (decodedVals.isIdentityMapping()) {
    for (int64_t i = 0; i < numFeatures; ++i) {
      entries.emplace_back(
          featureIds[i], encodeFeature.template operator()<true>(i));
    }
  } else {
    for (int64_t i = 0; i < numFeatures; ++i) {
      entries.emplace_back(
          featureIds[i], encodeFeature.template operator()<false>(i));
    }
  }

  return entries;
}

template <typename TKey>
std::vector<DictTensor<int64_t>::TEntry> encodeJaggedFlatWeightedMapImpl(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const std::vector<int64_t>& featureIds,
    std::optional<std::span<const VectorRange>> inputRanges) {
  if (decoded.isIdentityMapping()) {
    return encodeJaggedFlatWeightedMapImpl<TKey, true>(
        decoded, metadata, featureIds, inputRanges);
  }
  return encodeJaggedFlatWeightedMapImpl<TKey, false>(
      decoded, metadata, featureIds, inputRanges);
}

std::vector<DictTensor<int64_t>::TEntry> encodeJaggedFlatWeightedMapEntries(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& metadata,
    const std::vector<int64_t>& featureIds,
    std::optional<std::span<const VectorRange>> ranges) {
  velox::DecodedVector decoded(*vector);
  const velox::MapVector* mapVector =
      decoded.base()->asChecked<velox::MapVector>();

  auto keyKind = mapVector->mapKeys()->typeKind();
  switch (keyKind) {
    case velox::TypeKind::INTEGER:
      return encodeJaggedFlatWeightedMapImpl<int32_t>(
          decoded, metadata, featureIds, ranges);
    case velox::TypeKind::BIGINT:
      return encodeJaggedFlatWeightedMapImpl<int64_t>(
          decoded, metadata, featureIds, ranges);
    default:
      A11_FAIL(
          "encodeJaggedFlatWeightedMapEntries: unsupported map key type {}",
          static_cast<int>(keyKind));
  }
}

template <typename TKey, bool kIdentityMapping>
std::vector<DictTensor<int64_t>::TEntry> encodeJaggedFlatMapImpl(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const std::vector<int64_t>& featureIds,
    std::optional<std::span<const VectorRange>> inputRanges) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  auto numFeatures = static_cast<int64_t>(featureIds.size());
  const FeatureKeyIndex featureIdToIdx(featureIds);

  const auto& mapValues = mapVector->mapValues();
  velox::DecodedVector decodedVals(*mapValues);

  // Thread-local scratch reused across batches so the per-feature range/rowId
  // buffers keep their capacity instead of being reallocated every call.
  thread_local std::vector<RowRanges> perFeatureScratch;
  collectPerFeatureRangesInto<TKey>(
      decoded, featureIdToIdx, numFeatures, inputRanges, perFeatureScratch);
  const auto& perFeatureRanges = perFeatureScratch;
  auto batchRows = totalBatchRows(inputRanges, decoded.size());

  const velox::ArrayVector* innerArray =
      decodedVals.base()->asChecked<velox::ArrayVector>();
  const auto& innerElements = innerArray->elements();
  velox::DecodedVector decodedInnerElems(*innerElements);

  const auto deduplicateIds = deduplicateFeatureIdSet(metadata);
  const auto nullHandling =
      encoder::MetadataView{*metadata.valueEncoding()}.nullHandling();

  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(numFeatures);

  // Hoist scratch across features.
  JaggedArrayInfo scratch;
  auto encodeFeature = [&]<bool kValuesIdentity>(int64_t i) -> TensorPtr {
    const auto& owned = perFeatureRanges[i];
    if (deduplicateIds.contains(featureIds[i])) {
      return encodeDeduplicatedJaggedArray<kValuesIdentity>(
          decodedVals, owned, batchRows, decodedInnerElems, nullHandling);
    }
    return encodeJaggedArray<kValuesIdentity>(
        decodedVals, metadata, owned, decodedInnerElems, scratch);
  };

  if (decodedVals.isIdentityMapping()) {
    for (int64_t i = 0; i < numFeatures; ++i) {
      entries.emplace_back(
          featureIds[i], encodeFeature.template operator()<true>(i));
    }
  } else {
    for (int64_t i = 0; i < numFeatures; ++i) {
      entries.emplace_back(
          featureIds[i], encodeFeature.template operator()<false>(i));
    }
  }

  return entries;
}

template <typename TKey>
std::vector<DictTensor<int64_t>::TEntry> encodeJaggedFlatMapImpl(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const std::vector<int64_t>& featureIds,
    std::optional<std::span<const VectorRange>> inputRanges) {
  if (decoded.isIdentityMapping()) {
    return encodeJaggedFlatMapImpl<TKey, true>(
        decoded, metadata, featureIds, inputRanges);
  }
  return encodeJaggedFlatMapImpl<TKey, false>(
      decoded, metadata, featureIds, inputRanges);
}

std::vector<DictTensor<int64_t>::TEntry> encodeJaggedFlatMapEntries(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& metadata,
    const std::vector<int64_t>& featureIds,
    std::optional<std::span<const VectorRange>> ranges) {
  velox::DecodedVector decoded(*vector);
  const velox::MapVector* mapVector =
      decoded.base()->asChecked<velox::MapVector>();

  auto keyKind = mapVector->mapKeys()->typeKind();
  switch (keyKind) {
    case velox::TypeKind::INTEGER:
      return encodeJaggedFlatMapImpl<int32_t>(
          decoded, metadata, featureIds, ranges);
    case velox::TypeKind::BIGINT:
      return encodeJaggedFlatMapImpl<int64_t>(
          decoded, metadata, featureIds, ranges);
    default:
      A11_FAIL(
          "encodeJaggedFlatMapEntries: unsupported map key type {}",
          static_cast<int>(keyKind));
  }
}

// Drives a streaming ROW-into pass with one one-shot TensorSink per resolved
// feature, then collects each sink's JaggedTensor paired with its feature id
// (resolveFeatures order, matching the DictTensor/ListTensor key order). Lets
// the allocating ROW dispatchers share the streaming emit core instead of
// keeping a parallel allocating loop.
template <typename EmitInto>
std::vector<DictTensor<int64_t>::TEntry> collectRowEntriesVia(
    std::span<const int64_t> featureIds,
    const EmitInto& emitInto,
    JaggedRepr repr) {
  std::vector<TensorSink> sinks;
  sinks.reserve(featureIds.size());
  for (size_t i = 0; i < featureIds.size(); ++i) {
    sinks.emplace_back(repr);
  }
  std::vector<JaggedFeatureSink*> sinkPtrs;
  sinkPtrs.reserve(sinks.size());
  for (auto& sink : sinks) {
    sinkPtrs.push_back(&sink);
  }
  emitInto(std::span<JaggedFeatureSink*>{sinkPtrs});

  std::vector<DictTensor<int64_t>::TEntry> entries;
  entries.reserve(featureIds.size());
  for (size_t i = 0; i < featureIds.size(); ++i) {
    auto result = std::move(sinks[i]).takeResult();
    A11_CHECK(
        result != nullptr,
        "encoder produced no output for feature {}; every requested feature "
        "must drive its sink exactly once",
        featureIds[i]);
    entries.emplace_back(featureIds[i], std::move(result));
  }
  return entries;
}

std::vector<DictTensor<int64_t>::TEntry> encodeJaggedFlatRowEntries(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    VectorRange range) {
  auto binding =
      bindJaggedFeatures(velox::asRowType(vector->type()), featureIds);
  A11_CHECK(
      binding.numFeatures() != 0,
      "FLAT ROW encoding requires at least one feature");
  binding.beginInput(*vector);
  JaggedEncodeScratch scratch;
  return collectRowEntriesVia(
      binding.featureIds(),
      [&](std::span<JaggedFeatureSink*> sinks) {
        encodeJaggedFlatInto(binding, metadata, range, sinks, scratch);
      },
      boundaryRepr(metadata));
}

std::vector<DictTensor<int64_t>::TEntry> encodeJaggedFlatWeightedRowEntries(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    VectorRange range) {
  A11_CHECK(
      weightedNullHandlingSupported(metadata),
      "FLAT_WEIGHTED requires NullHandling::SKIP");
  auto binding =
      bindJaggedWeightedFeatures(velox::asRowType(vector->type()), featureIds);
  A11_CHECK(
      binding.numFeatures() != 0,
      "FLAT_WEIGHTED ROW encoding requires at least one feature");
  binding.beginInput(*vector);
  JaggedEncodeScratch scratch;
  return collectRowEntriesVia(
      binding.featureIds(),
      [&](std::span<JaggedFeatureSink*> sinks) {
        encodeJaggedFlatInto(binding, metadata, range, sinks, scratch);
      },
      boundaryRepr(metadata));
}

} // namespace

// Drives the registered encoder for an OPAQUE column over one positional sink
// per output feature. The payload is itself a container that expands into the
// column's features, so -- unlike the ROW/MAP paths, where the framework maps
// child/key to feature -- the encoder owns which feature each sink receives and
// must drive every one of them -- a feature it has no data for is simply zero
// values across the batch's rows. It reports how many rows it wrote, which is
// checked against the batch so a mishandled row window fails loudly.
//
// `source` is the column's opaque cells as a resolved stream, plus the type the
// registry is keyed on. It already carries whatever indirection the input had,
// so the encoder addresses positions rather than resolving anything itself. The
// stream is the whole column, unsliced; the batch's rows come from `range`.
void emitOpaqueInto(
    const velox::Type& columnType,
    const detail::SourceView<std::shared_ptr<void>>& source,
    const encoder::JaggedFeatureMetadata& metadata,
    std::span<const int64_t> featureIds,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks) {
  const auto typeIndex = columnType.as<velox::TypeKind::OPAQUE>().typeIndex();

  // Present the jagged spec as the generic FeatureValueEncoding so the encoder
  // API stays layout-agnostic (a future dense/group opaque path hands the
  // same encoder its own encoding variant).
  encoder::FeatureValueEncoding encoding;
  encoding.set_jagged(metadata);

  // Sinks take 1-D values, so an encoder cannot write an EMBEDDING leaf's
  // [rows, D] values, and the opaque encoder decides its own value types.
  // Every slice reaches this, so the column type is formatted only to refuse a
  // declared one.
  const auto leaf = encoder::MetadataView{encoding}.jaggedLeaf();
  if (leaf.isDense() && leaf.asDense().valueType().has_value()) {
    checkNoValueType(
        leaf.asDense(),
        fmt::format("OPAQUE column type {}", columnType.toString()));
  }
  A11_CHECK(
      !leaf.isEmbedding(),
      "OPAQUE encoding does not support EMBEDDING values (column type {})",
      columnType.toString());

  // Every caller funnels through here, so wrapping the sinks once covers the
  // allocating and streaming paths alike.
  A11_CHECK_EQ(featureIds.size(), sinks.size());
  std::vector<ValidatingOpaqueSink> validators;
  validators.reserve(sinks.size());
  std::vector<JaggedFeatureSink*> validatingSinks;
  validatingSinks.reserve(sinks.size());
  const auto declaredRepr = boundaryRepr(metadata);
  for (size_t index = 0; index < sinks.size(); ++index) {
    A11_CHECK(
        sinks[index] != nullptr, "null sink for feature {}", featureIds[index]);

    // The encoder may read the boundary representation off the encoding or
    // the sink, so they must agree.
    A11_CHECK(
        sinks[index]->boundaryRepr() == declaredRepr,
        "sink for feature {} does not take the {} boundaries its encoding "
        "declares",
        featureIds[index],
        toString(declaredRepr));
    validators.emplace_back(
        *sinks[index],
        featureIds[index],
        encoder::routeOpaqueInput(
            typeIndex, columnType.toString(), encoding, featureIds[index]));
    validatingSinks.push_back(&validators[index]);
  }

  // Registered whenever a feature was routed.
  const auto opaqueEncoderHook = encoder::getOpaqueEncoder(typeIndex);
  A11_CHECK(
      opaqueEncoderHook,
      "no A11 opaque encoder registered for column type {} (type id {})",
      columnType.toString(),
      typeIndex.name());

  const auto encodedRows = opaqueEncoderHook(
      source, encoding, featureIds, range.offset, range.size, validatingSinks);
  A11_CHECK_EQ(
      encodedRows,
      range.size,
      "opaque encoder for column type {} reported the wrong row count",
      columnType.toString());

  // The reported count is the encoder's own claim; this is what it actually
  // wrote.
  for (const auto& validator : validators) {
    validator.validate(range.size, metadata);
  }
}

namespace {

// Whether an OPAQUE payload is involved anywhere in this column -- the column
// itself, or any of its ROW children.
//
// This answers "does this column involve OPAQUE at all", which is what the
// restrictions care about. It is NOT the question the dispatchers ask, which is
// "is this column itself an OPAQUE payload" -- a ROW carrying OPAQUE children
// is not one, and routing it to the whole-column path would hand the ROW to an
// opaque encoder. Those sites test the type kind directly, on purpose.
bool containsOpaque(const velox::Type& type) {
  if (type.kind() == velox::TypeKind::OPAQUE) {
    return true;
  }
  if (type.kind() != velox::TypeKind::ROW) {
    return false;
  }
  const auto& rowType = type.asRow();
  for (velox::column_index_t c = 0; c < rowType.size(); ++c) {
    if (rowType.childAt(c)->kind() == velox::TypeKind::OPAQUE) {
      return true;
    }
  }
  return false;
}

// Runs a whole OPAQUE column through its registered encoder, one feature per
// sink. The allocating and streaming paths differ only in where the arena
// comes from, so this is the single place the column is decoded and composed
// into the view the encoder reads.
//
// Rewound per call for the same reason emitOpaqueFeatureInto is: a rebatching
// caller reuses its scratch across slices, and emitOpaqueInto consumes the
// view before returning.
void encodeOpaqueInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& metadata,
    std::span<const int64_t> featureIds,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    SourceArena& arena) {
  velox::DecodedVector decoded(*vector);
  arena.reset();
  const auto source = detail::sourceViewFromDecoded<std::shared_ptr<void>>(
      decoded, decoded.size(), arena);
  // The column's own type, not the decoded base's: a dictionary or constant
  // wrapper preserves it, and the registry is keyed on it either way.
  emitOpaqueInto(*vector->type(), source, metadata, featureIds, range, sinks);
}

// Mirrors encodeJaggedFlatRowEntries for an OPAQUE column.
std::vector<DictTensor<int64_t>::TEntry> encodeJaggedOpaqueEntries(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    VectorRange range) {
  // The declared id order is collectRowEntriesVia's drain order, so the
  // encoder is handed those ids directly.
  auto resolved = featureIds.resolveFeatureIds(*vector->type());
  A11_CHECK(
      !resolved.childIndices.empty(),
      "OPAQUE encoding requires at least one feature");
  // Dedup rewrites the feature-id space after the fact, which an encoder that
  // has already written straight into per-feature sinks cannot participate in.
  // Both jagged levels funnel through here, so one check covers them.
  A11_CHECK(
      !deduplicatesIds(metadata),
      "OPAQUE encoding does not support deduplicateFeatureIds");
  SourceArena arena;
  auto entries = collectRowEntriesVia(
      resolved.featureIds,
      [&](std::span<JaggedFeatureSink*> sinks) {
        encodeOpaqueInto(
            vector, metadata, featureIds.ids(), range, sinks, arena);
      },
      boundaryRepr(metadata));

  // Validate the whole tensor against the whole jagged encoding. Loop-
  // invariant, so it is built once rather than per feature.
  encoder::FeatureValueEncoding featureEncoding;
  featureEncoding.set_jagged(metadata);

  for (const auto& [featureId, tensor] : entries) {
    // The encoder owns the value layout, so the only thing the framework can
    // check is that what it produced is what the metadata declared: a payload
    // that ignores WEIGHTED or ADD_MASK otherwise yields a tensor whose type
    // quietly disagrees with the encoding.
    try {
      validateFeatureFormat(tensor, featureEncoding);
    } catch (const Error& error) {
      A11_FAIL(
          "opaque encoder output for feature {}: {}", featureId, error.what());
    }
  }
  return entries;
}

// Fills `offsetsData` with the combined encoding's per-row boundaries in
// `repr` and returns the total element count. A combined row is as wide as the
// widest array any feature holds for it: a max-reduce across features, which is
// the row's LENGTH outright, then a prefix sum for OFFSETS.
int64_t buildCombinedJaggedOffsets(
    const velox::DecodedVector& decoded,
    const std::vector<velox::DecodedVector>& childDecoded,
    const std::vector<const velox::ArrayVector*>& childArrays,
    int64_t numFeatures,
    VectorRange range,
    int64_t* offsetsData,
    JaggedRepr repr) {
  // The span is contiguous in `decoded`'s own top-level row space, so
  // forEachNotNull needs no precondition on the ROW's encoding.
  struct LiveRow {
    vector_size_t outputRow;
    vector_size_t baseRow;
  };
  std::vector<LiveRow> liveRows;
  liveRows.reserve(range.size);
  decoded.forEachNotNull(
      range.offset, range.offset + range.size, [&](vector_size_t outerRow) {
        liveRows.push_back(
            {static_cast<vector_size_t>(outerRow - range.offset),
             decoded.index(outerRow)});
      });

  // Feature-outer / row-inner: a row-outer walk re-reaches every child on every
  // row, touching a distinct DecodedVector, ArrayVector and sizes buffer per
  // step.
  std::vector<int64_t> rowWidths(range.size, 0);
  for (int64_t f = 0; f < numFeatures; ++f) {
    const auto& featureDecoded = childDecoded.at(f);
    const auto* featureArray = childArrays.at(f);
    for (const auto& live : liveRows) {
      if (featureDecoded.isNullAt(live.baseRow)) {
        continue;
      }
      const auto arrayIdx = featureDecoded.index(live.baseRow);
      rowWidths[live.outputRow] = std::max(
          rowWidths[live.outputRow],
          static_cast<int64_t>(featureArray->sizeAt(arrayIdx)));
    }
  }

  const bool emitLengths = repr == JaggedRepr::Lengths;
  int64_t totalElements = 0;
  for (vector_size_t i = 0; i < range.size; ++i) {
    offsetsData[i] = emitLengths ? rowWidths[i] : totalElements;
    totalElements += rowWidths[i];
  }

  return totalElements;
}

TensorPtr encodeJaggedFlatCombined(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    const FeatureSelection& featureIds,
    VectorRange range) {
  const auto nullHandling =
      encoder::MetadataView{*jagged.valueEncoding()}.nullHandling();
  const auto repr = boundaryRepr(jagged);

  // A KeyedJaggedTensor's values are one feature-major buffer, so laying it out
  // needs every feature's total value count before the first value is written.
  // A fused (streaming) encoder never holds the whole batch, so those totals do
  // not exist when the buffer has to be allocated -- producing a KJT there
  // would mean accumulating per feature and concatenating, a second full pass
  // over every value. Opaque columns emit DICT instead, which has no such
  // constraint.
  if (containsOpaque(*vector->type())) {
    A11_NYI(
        "OPAQUE columns and OPAQUE ROW children do not support COMBINED "
        "output; use DICT or LIST");
  }

  A11_CHECK(
      vector->typeKind() == velox::TypeKind::ROW,
      "FLAT COMBINED encoding requires ROW<ARRAY<T>...> input, got: {}",
      vector->type()->toString());

  // SKIP nulls without deduplicated features: a KeyedJaggedTensor.
  if (nullHandling == encoder::NullHandling::SKIP && !deduplicatesIds(jagged)) {
    return encodeFlatKeyedJaggedTensor(vector, jagged, featureIds, range);
  }

  velox::DecodedVector decoded(*vector);
  const auto* row = decoded.base()->asChecked<velox::RowVector>();
  const auto& rowType = row->type()->asRow();

  auto resolved = featureIds.resolveFeatures(*row->type());
  const auto& childIndices = resolved.childIndices;
  const auto numFeatures = static_cast<int64_t>(childIndices.size());
  A11_CHECK(
      numFeatures > 0, "FLAT COMBINED encoding requires at least one child");

  std::vector<velox::DecodedVector> childDecoded;
  std::vector<const velox::ArrayVector*> childArrays;
  childDecoded.reserve(numFeatures);
  childArrays.reserve(numFeatures);

  for (auto childIdx : childIndices) {
    const auto& child = row->childAt(childIdx);
    A11_CHECK(
        child->typeKind() == velox::TypeKind::ARRAY,
        "FLAT COMBINED encoding requires ARRAY children, "
        "but child '{}' has type {}",
        rowType.nameOf(childIdx),
        child->type()->toString());
    childDecoded.emplace_back(*child);
    // asUnchecked, not asChecked: the A11_CHECK above already proves ARRAY, so
    // the dynamic_cast is redundant here and this runs numFeatures times per
    // encode. Still DCHECKed in dev builds.
    childArrays.push_back(
        childDecoded.back().base()->asUnchecked<velox::ArrayVector>());
  }

  auto elemTypeKind = row->childAt(childIndices[0])->type()->childAt(0)->kind();
  auto scalarType = toScalarType(elemTypeKind);

  // at::empty: buildCombinedJaggedOffsets writes every slot below.
  auto offsets = at::empty({static_cast<int64_t>(range.size)}, at::kLong);
  auto* offsetsData = offsets.data_ptr<int64_t>();

  const int64_t totalElements = buildCombinedJaggedOffsets(
      decoded,
      childDecoded,
      childArrays,
      numFeatures,
      range,
      offsetsData,
      repr);

  auto values = at::zeros({totalElements, numFeatures}, scalarType);
  bool addMask = nullHandling == encoder::NullHandling::ADD_MASK;
  bool maskShortFeatures = addMask && *jagged.maskShortFeatures();
  auto masks = addMask ? at::zeros({totalElements, numFeatures}, at::kBool)
                       : at::Tensor();
  auto* masksData = addMask ? masks.data_ptr<bool>() : nullptr;

  if (totalElements > 0) {
    AT_DISPATCH_ALL_TYPES(scalarType, "encodeJaggedFlatCombined", [&]() {
      auto* valuesData = values.data_ptr<scalar_t>();

      for (int64_t f = 0; f < numFeatures; ++f) {
        velox::DecodedVector elemDecoded(*childArrays[f]->elements());
        // Definitive, and drops a flagged-but-clean buffer so the test below
        // is a register read rather than one bit test per element.
        const bool elemsHaveNulls = elemDecoded.hasNulls();

        // Values stay laid out cumulatively whatever offsetsData holds, so a
        // lengths buffer is summed as we go.  Both statements sit above the
        // skip-checks, which must not desynchronize the running start.
        int64_t runningStart = 0;
        for (vector_size_t i = 0; i < range.size; ++i) {
          int64_t candidateStart = offsetsData[i];
          int64_t numCandidatesForRow = offsetsData[i];
          if (repr == JaggedRepr::Lengths) {
            candidateStart =
                std::exchange(runningStart, runningStart + offsetsData[i]);
          } else {
            numCandidatesForRow =
                (i + 1 < range.size ? offsetsData[i + 1] : totalElements) -
                candidateStart;
          }

          auto outerIdx = range.offset + i;
          if (decoded.isNullAt(outerIdx)) {
            continue;
          }
          auto rowIdx = decoded.index(outerIdx);
          if (childDecoded[f].isNullAt(rowIdx)) {
            continue;
          }
          auto arrayIdx = childDecoded[f].index(rowIdx);
          auto offset = childArrays[f]->offsetAt(arrayIdx);
          auto size = childArrays[f]->sizeAt(arrayIdx);

          // When maskShortFeatures is set, skip the feature for this row
          // if its array is shorter than the row's element count (max across
          // all features). All positions get value=0, mask=false.
          if (maskShortFeatures && size < numCandidatesForRow) {
            continue;
          }

          for (vector_size_t j = 0; j < size; ++j) {
            if (elemsHaveNulls && elemDecoded.isNullAt(offset + j)) {
              continue;
            }
            auto idx = (candidateStart + j) * numFeatures + f;
            valuesData[idx] = elemDecoded.valueAt<scalar_t>(offset + j);
            if (masksData) {
              masksData[idx] = true;
            }
          }
        }
      }
    });
  }

  TensorPtr innerTensor;
  if (addMask) {
    innerTensor = std::make_shared<DenseMaskedTensor>(
        std::move(values), std::move(masks), 0);
  } else {
    innerTensor = std::make_shared<DenseTensor>(std::move(values), 0);
  }
  return std::make_shared<JaggedTensor>(
      std::move(innerTensor), std::move(offsets), repr);
}

TensorPtr encodeJaggedFlatSingle(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    const FeatureSelection& /*featureIds*/,
    VectorRange range) {
  if (vector->typeKind() == velox::TypeKind::ARRAY) {
    velox::DecodedVector decoded(*vector);
    const auto* baseArray = decoded.base()->asChecked<velox::ArrayVector>();

    const auto& valueEncoding = *jagged.valueEncoding();
    const bool useInnerDispatch =
        !encoder::MetadataView{valueEncoding}.isScalar();

    RowRangesView rows = RowRangesView::implicitOutputRows(
        std::span<const VectorRange>{&range, 1});
    if (useInnerDispatch) {
      const auto repr = boundaryRepr(jagged);
      JaggedArrayInfo info;
      if (decoded.isIdentityMapping()) {
        encodeJaggedOffsetsInto<true>(decoded, rows, info, repr);
      } else {
        encodeJaggedOffsetsInto<false>(decoded, rows, info, repr);
      }
      auto values = encodeInnerValues(
          baseArray->elements(),
          valueEncoding,
          RowRangesView::implicitOutputRows(info.ranges));
      return std::make_shared<JaggedTensor>(
          std::move(values), std::move(info.offsets), repr);
    }

    velox::DecodedVector decodedElems(*baseArray->elements());
    JaggedArrayInfo scratch;
    if (decoded.isIdentityMapping()) {
      return encodeJaggedArray<true>(
          decoded, jagged, rows, decodedElems, scratch);
    }
    return encodeJaggedArray<false>(
        decoded, jagged, rows, decodedElems, scratch);
  }

  A11_FAIL(
      "FLAT SINGLE requires ARRAY input, got: {}", vector->type()->toString());
}

} // namespace

TensorPtr wrapEntries(
    std::vector<DictTensor<int64_t>::TEntry> entries,
    encoder::FeatureOutputFormat outputFormat,
    int64_t batchSize) {
  switch (outputFormat) {
    case encoder::FeatureOutputFormat::DICT:
      return std::make_shared<DictTensor<int64_t>>(
          std::move(entries), batchSize);
    case encoder::FeatureOutputFormat::LIST: {
      std::vector<TensorPtr> elements;
      elements.reserve(entries.size());
      for (auto& [id, tensor] : entries) {
        elements.push_back(std::move(tensor));
      }
      return std::make_shared<ListTensor>(std::move(elements), batchSize);
    }
    case encoder::FeatureOutputFormat::SINGLE:
      return unwrapSingleFeature(
          std::make_shared<DictTensor<int64_t>>(std::move(entries), batchSize),
          "FLAT");
    default:
      A11_FAIL(
          "wrapEntries: unsupported output format: {}",
          static_cast<int>(outputFormat));
  }
}

namespace {

// The shared tail of encodeJaggedFlat()'s multi-feature paths: dedup the
// requested ids, then wrap the per-feature entries into the output format.
TensorPtr wrapJaggedEntries(
    std::vector<DictTensor<int64_t>::TEntry> entries,
    const std::unordered_set<int64_t>& deduplicateIds,
    encoder::FeatureOutputFormat outputFormat,
    int64_t batchSize) {
  deduplicateJaggedEntries(entries, deduplicateIds);
  return wrapEntries(std::move(entries), outputFormat, batchSize);
}

// MAP<int, ARRAY<T>> (FLAT) / MAP<int, MAP<K, V>> (WEIGHTED) -> one feature per
// requested id, plus the weighted SINGLE MAP<K, V> shape that carries a single
// feature with no inner map.
TensorPtr encodeJaggedFlatMap(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range,
    const std::unordered_set<int64_t>& deduplicateIds) {
  const bool isWeighted =
      encoder::MetadataView{*jagged.valueEncoding()}.isWeighted();

  if (isWeighted && outputFormat == encoder::FeatureOutputFormat::SINGLE &&
      vector->type()->asMap().valueType()->kind() != velox::TypeKind::MAP) {
    A11_CHECK(
        deduplicateIds.empty(),
        "FLAT_WEIGHTED SINGLE encoding does not support deduplicateFeatureIds");
    return encodeWeightedJaggedMap(vector, jagged, {{&range, 1}});
  }

  A11_CHECK(featureIds.hasIds(), "FLAT MAP encoding requires featureIds");
  if (featureIds.ids().empty()) {
    A11_CHECK(
        outputFormat != encoder::FeatureOutputFormat::SINGLE,
        "FLAT MAP SINGLE encoding requires exactly one featureId");
    return wrapEntries({}, outputFormat, static_cast<int64_t>(range.size));
  }
  return wrapJaggedEntries(
      isWeighted ? encodeJaggedFlatWeightedMapEntries(
                       vector, jagged, featureIds.ids(), {{&range, 1}})
                 : encodeJaggedFlatMapEntries(
                       vector, jagged, featureIds.ids(), {{&range, 1}}),
      deduplicateIds,
      outputFormat,
      static_cast<int64_t>(range.size));
}

TensorPtr encodeJaggedFlat(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  auto deduplicateIds = deduplicateFeatureIdSet(jagged);

  // A masked or zero-filled key/weight pair has no meaning, so only SKIP is
  // defined for WEIGHTED. That holds for every input shape, including OPAQUE,
  // whose encoder drives the sink itself and so reaches none of the weighted
  // encoders that re-check this downstream.
  A11_CHECK(
      weightedNullHandlingSupported(jagged),
      "FLAT_WEIGHTED requires NullHandling::SKIP");

  if (*jagged.valueEncoding()->dense()->featureType() !=
      encoder::DenseFeatureType::EMBEDDING) {
    checkNoValueType(*jagged.valueEncoding()->dense(), "jagged encoding");
  }

  if (outputFormat == encoder::FeatureOutputFormat::COMBINED) {
    A11_CHECK(
        deduplicateIds.empty(),
        "FLAT COMBINED encoding does not support deduplicateFeatureIds");
    return encodeJaggedFlatCombined(vector, jagged, featureIds, range);
  }

  // Input-type dispatch: ROW / MAP / OPAQUE each expand a column into
  // per-feature entries sharing the same dedup + wrap tail; ARRAY is
  // single-feature and produces its tensor directly.
  switch (vector->typeKind()) {
    case velox::TypeKind::ARRAY:
      A11_CHECK(
          deduplicateIds.empty(),
          "FLAT ARRAY encoding does not support deduplicateFeatureIds");
      return encodeJaggedFlatSingle(vector, jagged, featureIds, range);

    case velox::TypeKind::ROW:
      return wrapJaggedEntries(
          encoder::MetadataView{*jagged.valueEncoding()}.isWeighted()
              ? encodeJaggedFlatWeightedRowEntries(
                    vector, jagged, featureIds, range)
              : encodeJaggedFlatRowEntries(vector, jagged, featureIds, range),
          deduplicateIds,
          outputFormat,
          static_cast<int64_t>(range.size));

    case velox::TypeKind::MAP:
      return encodeJaggedFlatMap(
          vector, jagged, outputFormat, featureIds, range, deduplicateIds);

    case velox::TypeKind::OPAQUE:
      return wrapJaggedEntries(
          encodeJaggedOpaqueEntries(vector, jagged, featureIds, range),
          deduplicateIds,
          outputFormat,
          static_cast<int64_t>(range.size));

    default:
      A11_FAIL(
          "FLAT requires ARRAY, ROW, MAP or OPAQUE input, got: {}",
          vector->type()->toString());
  }
}

// Copies map keys into the output tensor. Keys of IndexT's own width are copied
// as they are; INTEGER (int32) keys widen into an int64 output.
template <typename IndexT, typename IsNullAt>
int64_t flattenMapKeysInto(
    IndexT* dst,
    int64_t writePos,
    VectorRange entryRange,
    const IsNullAt& isNull,
    velox::DecodedVector& mapKeysDecoded) {
  auto keyKind = mapKeysDecoded.base()->typeKind();
  if (toScalarType(keyKind) == c10::CppTypeToScalarType<IndexT>::value) {
    return flattenDecodedVectorInto(
        reinterpret_cast<char*>(dst + writePos),
        static_cast<int64_t>(sizeof(IndexT)),
        entryRange,
        isNull,
        mapKeysDecoded);
  }
  // resolveKjtIndexType only narrows the output to the keys' own type, so the
  // only conversion left is widening INTEGER keys into int64.
  A11_CHECK(
      (std::is_same_v<IndexT, int64_t> && keyKind == velox::TypeKind::INTEGER),
      "WEIGHTED keys of type {} cannot be written as {}",
      mapKeysDecoded.base()->type()->toString(),
      c10::toString(c10::CppTypeToScalarType<IndexT>::value));
  int64_t count = 0;
  for (vector_size_t i = entryRange.offset;
       i < entryRange.offset + entryRange.size;
       ++i) {
    if (!isNull(i)) {
      dst[writePos + count] =
          static_cast<IndexT>(mapKeysDecoded.valueAt<int32_t>(i));
      ++count;
    }
  }
  return count;
}

// Flattens scalar values from an ArrayVector using row ranges, reading each
// feature's elements through a SourceView of the values' type.
//
// A feature with nulls drops them: each row's non-null elements are written
// back to back, and with `skipNulls` the row's length becomes the count
// written. A null-free feature writes every element, merging rows whose source
// ranges abut into one copy, and leaves the lengths as the caller set them.
template <typename IndexT>
TensorPtr flattenKjtScalarValues(
    const std::vector<velox::DecodedVector>& featureDecoded,
    const std::vector<const velox::ArrayVectorBase*>& featureArrays,
    const std::vector<RowRanges>& perFeatureRanges,
    int64_t totalSlots,
    int64_t totalValues,
    IndexT* lengthsData,
    bool skipNulls) {
  auto numFeatures = static_cast<int64_t>(featureArrays.size());
  auto scalarType = toScalarType(
      static_cast<const velox::ArrayVector*>(featureArrays[0])
          ->elements()
          ->typeKind());

  auto values = at::empty({totalValues}, scalarType);
  int64_t writePos = 0;
  SourceArena arena;
  A11_DISPATCH_ALL_TYPES(scalarType, "flattenKjtScalarValues", [&] {
    auto* dst = values.data_ptr<scalar_t>();
    for (int64_t f = 0; f < numFeatures; ++f) {
      const auto* array =
          static_cast<const velox::ArrayVector*>(featureArrays[f]);

      // View the feature's elements as the values' type.
      velox::DecodedVector elemDecoded(*array->elements());
      arena.reset();
      const auto elements = sourceViewFromDecoded<scalar_t>(
          elemDecoded, array->elements()->size(), arena);

      if (elements.hasNulls()) {
        // Not worth coalescing: dropping nulls makes this a per-element gather,
        // not a memcpy, so merging rows saves no per-copy cost. Per-row calls
        // also give skipNulls the written count it needs.
        forEachPresentRow<false, true>(
            perFeatureRanges[f],
            featureDecoded[f],
            [&](int64_t row, vector_size_t arrayIdx) {
              const int64_t written = copyRunSkippingNulls(
                  elements,
                  dst + writePos,
                  {array->offsetAt(arrayIdx), array->sizeAt(arrayIdx)});
              writePos += written;
              if (skipNulls) {
                lengthsData[f * totalSlots + row] =
                    static_cast<IndexT>(written);
              }
            });
        continue;
      }

      // Null-free copies are memcpys, whose fixed per-call cost dominates at
      // these sizes, so merge rows whose source ranges abut. The destination
      // is already contiguous in row order and written == size, so the
      // caller's lengths still hold.
      const auto copyRun = [&](vector_size_t offset, vector_size_t size) {
        copyRunContiguous<scalar_t, false>(
            elements, dst + writePos, nullptr, {offset, size});
        writePos += size;
      };
      vector_size_t runStart = -1;
      vector_size_t runLen = 0;
      forEachPresentRow<false, true>(
          perFeatureRanges[f],
          featureDecoded[f],
          [&](int64_t /*row*/, vector_size_t arrayIdx) {
            const auto offset = array->offsetAt(arrayIdx);
            const auto size = array->sizeAt(arrayIdx);
            // An empty array contributes nothing and must not break a run:
            // the rows on either side of it can still be source-adjacent.
            if (size == 0) {
              return;
            }
            if (runLen > 0 && offset == runStart + runLen) {
              runLen += size;
              return;
            }
            if (runLen > 0) {
              copyRun(runStart, runLen);
            }
            runStart = offset;
            runLen = size;
          });
      if (runLen > 0) {
        copyRun(runStart, runLen);
      }
    }
  });

  values = values.narrow(0, 0, writePos);
  return std::make_shared<DenseTensor>(std::move(values), 0);
}

// Flattens weighted values from MAP<K,V> or ROW<K,V> elements using row ranges.
// MAP elements use mapKeys()/mapValues(); ROW elements use
// childAt(0)/childAt(1). The ids are written as IndexT, the column's resolved
// index type (see resolveKjtIndexType). `skipNullPairs` drops a null ROW
// element, as the legacy candidate converter does; otherwise its children are
// read like any other pair's, as the legacy flat converter reads them.
template <typename IndexT>
TensorPtr flattenKjtWeightedValues(
    const std::vector<velox::DecodedVector>& featureDecoded,
    const std::vector<const velox::ArrayVectorBase*>& featureArrays,
    const std::vector<RowRanges>& perFeatureRanges,
    int64_t totalSlots,
    int64_t totalValues,
    IndexT* lengthsData,
    bool skipNullPairs) {
  auto numFeatures = static_cast<int64_t>(featureArrays.size());
  at::Tensor keysTensor =
      at::empty({totalValues}, c10::CppTypeToScalarType<IndexT>::value);
  auto* keysData = keysTensor.data_ptr<IndexT>();
  auto weightsTensor = at::empty({totalValues}, at::kFloat);
  auto weightsElemSize = static_cast<int64_t>(sizeof(float));
  int64_t writePos = 0;

  for (int64_t f = 0; f < numFeatures; ++f) {
    const velox::VectorPtr* keysVec;
    const velox::VectorPtr* valsVec;

    velox::VectorPtr rowKeysHolder;
    velox::VectorPtr rowValsHolder;
    // The pairs' own nulls, when null pairs are dropped.
    const velox::RowVector* nullablePairs = nullptr;

    if (featureArrays[f]->typeKind() == velox::TypeKind::MAP) {
      const auto* mapVector =
          static_cast<const velox::MapVector*>(featureArrays[f]);
      keysVec = &mapVector->mapKeys();
      valsVec = &mapVector->mapValues();
    } else {
      A11_CHECK(
          featureArrays[f]->typeKind() == velox::TypeKind::ARRAY,
          "WEIGHTED encoding requires MAP or ARRAY<ROW<K,V>> elements, got: {}",
          featureArrays[f]->type()->toString());
      const auto* arrayVector =
          static_cast<const velox::ArrayVector*>(featureArrays[f]);
      const auto* rowElements =
          arrayVector->elements()->asChecked<velox::RowVector>();
      rowKeysHolder = rowElements->childAt(0);
      rowValsHolder = rowElements->childAt(1);
      keysVec = &rowKeysHolder;
      valsVec = &rowValsHolder;
      if (skipNullPairs && rowElements->mayHaveNulls()) {
        nullablePairs = rowElements;
      }
    }

    velox::DecodedVector keysDecoded(**keysVec);
    velox::DecodedVector valsDecoded(**valsVec);

    A11_CHECK(
        isIdKind(keysDecoded.base()->typeKind()),
        "WEIGHTED encoding requires INTEGER or BIGINT keys, got: {}",
        (*keysVec)->type()->toString());
    A11_CHECK(
        valsDecoded.base()->typeKind() == velox::TypeKind::REAL,
        "WEIGHTED encoding requires REAL weights, got: {}",
        (*valsVec)->type()->toString());

    bool hasNullEntries = keysDecoded.hasNulls() || valsDecoded.hasNulls() ||
        nullablePairs != nullptr;
    auto isNull = [&](vector_size_t j) {
      return (nullablePairs != nullptr && nullablePairs->isNullAt(j)) ||
          keysDecoded.isNullAt(j) || valsDecoded.isNullAt(j);
    };

    forEachPresentRow<false, true>(
        perFeatureRanges[f],
        featureDecoded[f],
        [&](int64_t row, vector_size_t arrayIdx) {
          VectorRange entryRange{
              featureArrays[f]->offsetAt(arrayIdx),
              featureArrays[f]->sizeAt(arrayIdx)};

          int64_t written;
          if (hasNullEntries) {
            written = flattenMapKeysInto(
                keysData, writePos, entryRange, isNull, keysDecoded);
            flattenDecodedVectorInto(
                reinterpret_cast<char*>(weightsTensor.data_ptr<float>()) +
                    writePos * weightsElemSize,
                weightsElemSize,
                entryRange,
                isNull,
                valsDecoded);
          } else {
            written = flattenMapKeysInto(
                keysData, writePos, entryRange, NeverNull{}, keysDecoded);
            flattenDecodedVectorInto(
                reinterpret_cast<char*>(weightsTensor.data_ptr<float>()) +
                    writePos * weightsElemSize,
                weightsElemSize,
                entryRange,
                NeverNull{},
                valsDecoded);
          }
          lengthsData[f * totalSlots + row] = static_cast<IndexT>(written);
          writePos += written;
        });
  }

  keysTensor = keysTensor.narrow(0, 0, writePos);
  weightsTensor = weightsTensor.narrow(0, 0, writePos);
  return std::make_shared<DenseWeightedTensor>(
      std::move(keysTensor), std::move(weightsTensor), 0);
}

// Builds a KeyedJaggedTensor from per-feature array-like vectors and row
// ranges.
//
// Each feature provides a decoded ArrayVectorBase and a per-feature
// RowRanges. For each source position, the element at that position
// contributes one length (the array/map size) to its output row and its
// elements are flattened into the values tensor.
//
// For scalar features, elements are ARRAY<T> (flattened via
// flattenDecodedVectorInto). For weighted features, elements are MAP<K,V>
// (keys and weights flattened separately).
//
// Used by both FLAT KJT (ranges = one per row) and EVENT KJT (ranges = one
// per candidate, after peeling the outer nesting). IndexT is the type of the
// lengths and of any weighted ids (see resolveKjtIndexType).
template <typename IndexT>
TensorPtr encodeKeyedJaggedTensor(
    std::vector<std::string> keys,
    const std::vector<velox::DecodedVector>& featureDecoded,
    const std::vector<const velox::ArrayVectorBase*>& featureArrays,
    const std::vector<RowRanges>& perFeatureRanges,
    int64_t numRows,
    bool isWeighted,
    bool skipNulls,
    bool skipNullPairs) {
  const auto numFeatures = static_cast<int64_t>(keys.size());

  // Lengths [F, numRows], so that a column without features still has its
  // rows.
  at::Tensor lengths = at::zeros(
      {numFeatures, numRows}, c10::CppTypeToScalarType<IndexT>::value);
  auto* lengthsData = lengths.data_ptr<IndexT>();
  int64_t totalValues = 0;
  for (int64_t f = 0; f < numFeatures; ++f) {
    forEachPresentRow<false, true>(
        perFeatureRanges[f],
        featureDecoded[f],
        [&](int64_t row, vector_size_t arrayIdx) {
          auto len = static_cast<int64_t>(featureArrays[f]->sizeAt(arrayIdx));
          lengthsData[f * numRows + row] = static_cast<IndexT>(len);
          totalValues += len;
        });
  }

  // Values.
  TensorPtr innerValues;
  if (isWeighted) {
    innerValues = flattenKjtWeightedValues<IndexT>(
        featureDecoded,
        featureArrays,
        perFeatureRanges,
        numRows,
        totalValues,
        lengthsData,
        skipNullPairs);
  } else {
    innerValues = flattenKjtScalarValues<IndexT>(
        featureDecoded,
        featureArrays,
        perFeatureRanges,
        numRows,
        totalValues,
        lengthsData,
        skipNulls);
  }

  return std::make_shared<KeyedJaggedTensor>(
      std::move(keys), std::move(lengths), std::move(innerValues));
}

// The kind of the ids one flat KeyedJaggedTensor feature carries: the element
// of ARRAY<T>, or the key of a WEIGHTED ARRAY<ROW<K, V>> or MAP<K, V>.
velox::TypeKind kjtIdKind(const velox::Type& featureType) {
  if (featureType.kind() == velox::TypeKind::MAP) {
    return featureType.asMap().keyType()->kind();
  }
  A11_CHECK(
      featureType.kind() == velox::TypeKind::ARRAY,
      "FLAT KJT feature must be ARRAY or MAP, got: {}",
      featureType.toString());
  const auto& element = featureType.asArray().elementType();
  if (element->kind() != velox::TypeKind::ROW) {
    return element->kind();
  }
  A11_CHECK(
      element->size() > 0,
      "WEIGHTED FLAT KJT feature needs ROW<K, V> elements, got: {}",
      featureType.toString());
  return element->childAt(0)->kind();
}

} // namespace

at::ScalarType resolveKjtIndexType(
    const encoder::JaggedFeatureMetadata& jagged,
    const velox::RowType& rowType,
    const std::vector<velox::column_index_t>& childIndices) {
  if (*jagged.indexType() == encoder::KjtIndexType::INT64 ||
      childIndices.empty()) {
    return at::kLong;
  }
  const auto first = childIndices.front();
  const auto idKind = kjtIdKind(*rowType.childAt(first));
  for (auto childIndex : childIndices) {
    A11_CHECK(
        kjtIdKind(*rowType.childAt(childIndex)) == idKind,
        "indexType=SCHEMA needs one id type across a column's features, but "
        "'{}' is {} and '{}' is {}",
        rowType.nameOf(first),
        rowType.childAt(first)->toString(),
        rowType.nameOf(childIndex),
        rowType.childAt(childIndex)->toString());
  }
  return idKind == velox::TypeKind::INTEGER ? at::kInt : at::kLong;
}

namespace {

// FLAT KJT: ROW<ARRAY<T>...> → KeyedJaggedTensor.
// Each feature's ARRAY provides variable-length per-row values.
TensorPtr encodeFlatKeyedJaggedTensor(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    const FeatureSelection& featureIds,
    VectorRange range) {
  checkKeyedJaggedLengths(jagged);
  A11_CHECK(
      vector->typeKind() == velox::TypeKind::ROW,
      "FLAT KJT encoding requires ROW<ARRAY<T>...> input, got: {}",
      vector->type()->toString());

  velox::DecodedVector decoded(*vector);
  const auto* row = decoded.base()->asChecked<velox::RowVector>();
  const auto& rowType = row->type()->asRow();
  auto resolved = featureIds.resolveFeatureNames(rowType);
  auto numFeatures = static_cast<int64_t>(resolved.childIndices.size());
  const auto indexType =
      resolveKjtIndexType(jagged, rowType, resolved.childIndices);

  const encoder::MetadataView values{*jagged.valueEncoding()};
  const bool skipNulls = values.skipsNulls();
  const bool isWeighted = values.isWeighted();

  // No features: a KeyedJaggedTensor without keys, whose [0, rows] lengths
  // keep the batch's rows, as the legacy converter gives a ROW without
  // children. encodeKeyedJaggedTensor would read featureArrays[0]; the
  // weighted path needs no guard. Such a column has no id type, so indexType
  // is int64 here, and the legacy converter's values are int64 too. A batch
  // without rows still has its features and does not get here.
  if (numFeatures == 0 && !isWeighted) {
    return std::make_shared<KeyedJaggedTensor>(
        std::vector<std::string>{},
        at::zeros({0, range.size}, indexType),
        std::make_shared<DenseTensor>(at::empty({0}, at::kLong), 0));
  }

  std::vector<velox::DecodedVector> featureDecoded;
  std::vector<const velox::ArrayVectorBase*> featureArrays;
  // Allocated fresh per call. Unlike the MAP scatter in
  // collectPerFeatureRangesInto -- a measured hot path that reuses thread-local
  // scratch -- this ROW path showed no benchmark benefit from buffer reuse, so
  // it is left as a plain local.
  std::vector<RowRanges> perFeatureRanges(numFeatures);

  featureDecoded.reserve(numFeatures);
  featureArrays.reserve(numFeatures);

  for (int64_t f = 0; f < numFeatures; ++f) {
    featureDecoded.emplace_back(*row->childAt(resolved.childIndices[f]));
    featureArrays.push_back(
        featureDecoded.back().base()->asChecked<velox::ArrayVectorBase>());

    collectRowRangesInto(perFeatureRanges[f], decoded, range);
  }

  // These three are parallel and indexed together by feature below; state the
  // invariant so the indexing is provably in bounds.
  A11_CHECK_EQ(static_cast<int64_t>(featureDecoded.size()), numFeatures);
  A11_CHECK_EQ(static_cast<int64_t>(featureArrays.size()), numFeatures);
  A11_CHECK_EQ(static_cast<int64_t>(perFeatureRanges.size()), numFeatures);

  // Build with the lengths' index type.
  const auto build = [&](auto index) {
    return encodeKeyedJaggedTensor<decltype(index)>(
        std::move(resolved.names),
        featureDecoded,
        featureArrays,
        perFeatureRanges,
        range.size,
        isWeighted,
        skipNulls,
        /*skipNullPairs=*/false);
  };
  return indexType == at::kInt ? build(int32_t{}) : build(int64_t{});
}

// Common preamble for EVENT multi-tensor encoders (COMBINED and DICT).
// Validates ROW<ARRAY<ARRAY<T>>...> input, resolves child indices, decodes
// outer arrays, and computes combined offsets (max array length per row
// across features).
struct EventMultiFeatureContext {
  RowInputStream input;
  ResolvedFeatureNames resolved;
  // Each feature's candidate lists, and the ArrayVector under them.
  std::vector<const ArrayInputStream*> lists;
  std::vector<const velox::ArrayVector*> childArrays;
  at::Tensor offsets;
  // Each row's candidate count, whatever `offsets` holds, and their total.
  std::vector<int64_t> candidateCounts;
  int64_t totalCandidates;

  // Every feature of an EVENT column shares this one candidate-count buffer
  // (embedding candidates are the motivating shape), so it is built once here
  // in the column's declared representation -- there is no second producer that
  // could rewrite it a second time.
  EventMultiFeatureContext(
      const velox::VectorPtr& vector,
      const FeatureSelection& featureIds,
      VectorRange range,
      JaggedRepr repr)
      : totalCandidates(0) {
    A11_CHECK(
        vector->typeKind() == velox::TypeKind::ROW,
        "EVENT multi-tensor encoding requires ROW<ARRAY<ARRAY<T>>...> "
        "input, got: {}",
        vector->type()->toString());

    // Read the ROW as one slice.
    input.reset(*vector);
    input.beginSlice(range);
    resolved = featureIds.resolveFeatureNames(input.rowType());
    const auto numFeatures = static_cast<int64_t>(resolved.childIndices.size());
    A11_CHECK(
        numFeatures > 0,
        "EVENT multi-tensor encoding requires at least one child");

    // Each feature's candidate lists.
    lists.reserve(numFeatures);
    childArrays.reserve(numFeatures);
    for (auto childIdx : resolved.childIndices) {
      const auto& childType = input.rowType().childAt(childIdx);
      A11_CHECK(
          childType->kind() == velox::TypeKind::ARRAY,
          "EVENT multi-tensor encoding requires ARRAY children, got: {}",
          childType->toString());
      const auto& childLists = input.getChildArrays(childIdx);
      lists.push_back(&childLists);
      childArrays.push_back(childLists.base().asChecked<velox::ArrayVector>());
    }

    // Each row's candidates, as the column's boundaries hold them. at::empty,
    // not at::zeros: every slot is written.
    totalCandidates =
        countEventCandidates(input.rows(), lists, candidateCounts);
    offsets = at::empty({static_cast<int64_t>(range.size)}, at::kLong);
    writeEventBoundaries(
        candidateCounts,
        /*firstCandidate=*/0,
        repr,
        offsets.data_ptr<int64_t>());
  }
};

TensorPtr encodeJaggedEventCombined(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    const FeatureSelection& featureIds,
    VectorRange range) {
  // Same constraint as the flat path: a KeyedJaggedTensor's feature-major
  // values buffer needs every feature's total before the first write, which a
  // fused opaque encoder never has. Rejected here rather than in the dispatcher
  // so both COMBINED paths refuse it in the same place, the same way.
  if (containsOpaque(*vector->type())) {
    A11_NYI(
        "OPAQUE columns and OPAQUE ROW children do not support COMBINED "
        "output; use DICT or LIST");
  }

  const auto items =
      encoder::MetadataView{*jagged.valueEncoding()}.jaggedValues();
  A11_CHECK(
      items, "EVENT COMBINED: inner jagged requires valueEncoding to be set");

  const auto repr = boundaryRepr(jagged);
  EventMultiFeatureContext ctx(vector, featureIds, range, repr);
  auto numFeatures = static_cast<int64_t>(ctx.resolved.childIndices.size());

  std::vector<velox::DecodedVector> innerDecoded;
  std::vector<const velox::ArrayVectorBase*> innerArrays;
  // Allocated fresh per call (see the FLAT KJT path): this ROW/EVENT path is
  // not a measured hot path, so it does not reuse thread-local scratch the way
  // collectPerFeatureRangesInto does.
  std::vector<RowRanges> perFeatureRanges(numFeatures);

  innerDecoded.reserve(numFeatures);
  innerArrays.reserve(numFeatures);

  for (int64_t f = 0; f < numFeatures; ++f) {
    innerDecoded.emplace_back(*ctx.childArrays[f]->elements());
    innerArrays.push_back(
        innerDecoded.back().base()->asChecked<velox::ArrayVectorBase>());

    mapEventCandidates(
        ctx.input.rows(),
        *ctx.lists[f],
        ctx.candidateCounts,
        ctx.totalCandidates,
        perFeatureRanges[f]);
  }

  // The event KeyedJaggedTensor ignores indexType and keeps int64 lengths
  // whatever the ids are: the legacy converter's candidate formats fail on
  // INTEGER ids.
  auto innerKeyedJaggedTensor = encodeKeyedJaggedTensor<int64_t>(
      std::move(ctx.resolved.names),
      innerDecoded,
      innerArrays,
      perFeatureRanges,
      ctx.totalCandidates,
      // A WEIGHTED leaf's events can also be ARRAY<ROW<K, V>>, whose type
      // kind is ARRAY, like that of unweighted events.
      /*isWeighted=*/
      items.isWeighted() || innerArrays[0]->typeKind() == velox::TypeKind::MAP,
      /*skipNulls=*/true,
      /*skipNullPairs=*/true);

  return std::make_shared<JaggedTensor>(
      std::move(innerKeyedJaggedTensor), std::move(ctx.offsets), repr);
}

// Encodes ROW<ARRAY<ARRAY<T>>...> as DictTensor<int64> of JaggedTensors,
// where each feature's inner arrays are encoded as a dense [N, D_f] tensor
// (D_f = max inner array length for that feature, zero-padded).
//
// Used for embedding features where each candidate carries a fixed-width
// float vector per feature.
//
// Output:
//   DictTensor<int64>({
//     featureId_0: JaggedTensor(DenseTensor([N, D_0]), offsets),
//     featureId_1: JaggedTensor(DenseTensor([N, D_1]), offsets),
//     ...
//   })
//
// All JaggedTensors share the same offsets tensor (candidates per row),
// since the combined dimension is common across features.
using ResolvedEventFeatures = std::vector<std::pair<int64_t, TensorPtr>>;

// Every row is empty, so the all-zero boundary buffer reads the same either
// way; only the tag has to match what the column declared.
TensorPtr makeEmptyEventCombined(VectorRange range, JaggedRepr repr) {
  auto values = std::make_shared<DenseTensor>(at::empty({0}, at::kLong), 0);
  auto keyedJagged = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{}, at::empty({0, 0}, at::kLong), values);
  return std::make_shared<JaggedTensor>(
      std::move(keyedJagged),
      at::zeros({static_cast<int64_t>(range.size)}, at::kLong),
      repr);
}

ResolvedEventFeatures encodeJaggedEventFeatures(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    const FeatureSelection& featureIds,
    VectorRange range) {
  // An opaque payload resolves its own features, so it yields the same entries
  // the ROW path builds below and flows out through the caller's wrapEntries.
  if (vector->typeKind() == velox::TypeKind::OPAQUE) {
    return encodeJaggedOpaqueEntries(vector, jagged, featureIds, range);
  }

  const auto repr = boundaryRepr(jagged);
  EventMultiFeatureContext ctx(vector, featureIds, range, repr);

  const auto items =
      encoder::MetadataView{*jagged.valueEncoding()}.jaggedValues();
  A11_CHECK(
      items,
      "EVENT multi-feature: inner jagged requires valueEncoding to be set");

  const auto numFeatures =
      static_cast<int64_t>(ctx.resolved.childIndices.size());
  ResolvedEventFeatures results;
  results.reserve(numFeatures);

  for (int64_t f = 0; f < numFeatures; ++f) {
    const auto& innerElements = ctx.childArrays[f]->elements();

    // Each present candidate maps to its own output row, and a missing one
    // stays an empty row.
    RowRanges elemRows;
    mapEventCandidates(
        ctx.input.rows(),
        *ctx.lists[f],
        ctx.candidateCounts,
        ctx.totalCandidates,
        elemRows);

    // Descriptor-named children (e.g. embedding candidates) may have no
    // feature_mapping and are not integer-parseable; they take their position
    // (discarded for LIST output, resolved from the map for DICT output).
    const auto featureId = featureIds.resolveChildIdOrPosition(
        ctx.resolved.names[f], ctx.resolved.childIndices[f]);
    results.emplace_back(
        featureId,
        std::make_shared<JaggedTensor>(
            encodeInnerValues(innerElements, items.encoding(), elemRows),
            ctx.offsets,
            repr));
  }

  return results;
}

// Defined later in this TU's anonymous namespace (after emitJaggedArrayInto);
// forward-declared so encodeJaggedEventArray can route the non-fused encode()
// through the same streaming core via a one-shot TensorSink.
void emitJaggedEventArrayInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    VectorRange range,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch);

// Encodes a bare ARRAY<ARRAY<T>> column as JaggedTensor(JaggedTensor). The
// outer JaggedTensor provides per-row offsets, and the inner one per-element
// offsets for the nested arrays. Named for its input rather than for SINGLE
// output: a bare ARRAY column carries no feature keying, so it is the input
// shape, not the output format, that selects this path.
TensorPtr encodeJaggedEventArray(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    VectorRange range) {
  TensorSink sink(boundaryRepr(jagged));
  JaggedEncodeScratch scratch;
  emitJaggedEventArrayInto(vector, jagged, range, sink, scratch);
  return std::move(sink).takeResult();
}

// Encodes ARRAY<ROW<f1, f2, ...>> as JaggedTensor(DictTensor): the arrays'
// elements (the candidates of each row) are encoded as one feature group, so
// every feature holds one row per candidate and they all share the arrays'
// boundaries.
TensorPtr encodeJaggedGroup(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    VectorRange range) {
  // The group names its own features, so the column is one jagged tensor.
  if (outputFormat != encoder::FeatureOutputFormat::SINGLE) {
    A11_NYI(
        "Jagged feature group with output format {}",
        static_cast<int>(outputFormat));
  }
  A11_CHECK_EQ(
      vector->typeKind(),
      velox::TypeKind::ARRAY,
      "Jagged feature group requires ARRAY input, got {}",
      vector->type()->toString());

  // The boundaries per row, and the runs of elements the rows cover.
  const auto repr = boundaryRepr(jagged);
  velox::DecodedVector decoded(*vector);
  const auto* arrays = decoded.base()->asChecked<velox::ArrayVector>();
  const auto rows = RowRangesView::implicitOutputRows(
      std::span<const VectorRange>{&range, 1});
  JaggedArrayInfo info;
  if (decoded.isIdentityMapping()) {
    encodeJaggedOffsetsInto<true>(decoded, rows, info, repr);
  } else {
    encodeJaggedOffsetsInto<false>(decoded, rows, info, repr);
  }

  // The elements, laid end to end, are the group's rows: one per candidate.
  auto candidates = encodeFeatureGroup(
      arrays->elements(),
      *jagged.valueEncoding()->group(),
      RowRangesView::implicitOutputRows(info.ranges));
  A11_CHECK_EQ(
      candidates->batchSize(),
      info.totalElements,
      "Jagged feature group: every feature holds one row per element");
  return std::make_shared<JaggedTensor>(
      std::move(candidates), std::move(info.offsets), repr);
}

TensorPtr encodeJaggedEvent(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  // Only an EMBEDDING leaf converts its values to a declared value type.
  if (const auto items =
          encoder::MetadataView{*jagged.valueEncoding()}.jaggedValues();
      items.isDense() && !items.isEmbedding()) {
    checkNoValueType(items.asDense(), "jagged EVENT encoding");
  }

  if (featureIds.hasIds() && featureIds.ids().empty()) {
    // Empty featureIds means metadata projected every feature away. Return an
    // empty result before multi-feature EVENT encoders try to resolve IDs.
    if (outputFormat == encoder::FeatureOutputFormat::COMBINED) {
      return makeEmptyEventCombined(range, boundaryRepr(jagged));
    }
    if (outputFormat != encoder::FeatureOutputFormat::SINGLE) {
      return wrapEntries(
          ResolvedEventFeatures{},
          outputFormat,
          static_cast<int64_t>(range.size));
    }
  }

  if (outputFormat == encoder::FeatureOutputFormat::COMBINED) {
    return encodeJaggedEventCombined(vector, jagged, featureIds, range);
  }

  // An ARRAY column is a single feature and produces its tensor directly.
  // Everything else -- ROW children, or an opaque payload that resolves its own
  // features -- yields per-feature entries and shares the wrap tail below,
  // which unwraps the lone feature for SINGLE.
  if (outputFormat == encoder::FeatureOutputFormat::SINGLE &&
      vector->typeKind() != velox::TypeKind::OPAQUE) {
    if (const auto leaf =
            encoder::MetadataView{*jagged.valueEncoding()}.jaggedValues();
        leaf.isEmbedding()) {
      return encodeEventEmbeddings(
          vector,
          leaf.asDense(),
          boundaryRepr(jagged),
          RowRangesView::implicitOutputRows(
              std::span<const VectorRange>{&range, 1}));
    }
    return encodeJaggedEventArray(vector, jagged, range);
  }
  return wrapEntries(
      encodeJaggedEventFeatures(vector, jagged, featureIds, range),
      outputFormat,
      static_cast<int64_t>(range.size));
}

} // namespace

TensorPtr encodeInnerDenseValues(
    const velox::VectorPtr& elements,
    const encoder::DenseFeatureMetadata& dense,
    const RowRangesView& rows) {
  switch (*dense.featureType()) {
    case encoder::DenseFeatureType::EMBEDDING: {
      // Row addressing comes from the caller: a dense fan-out passes the
      // implicit-row view over its coalesced ranges, while a caller with
      // absent slots passes the explicit-row form so those stay zero rows.
      return encodeEmbeddingChild(
          elements,
          rows,
          *dense.nullHandling(),
          dense.valueType().to_optional());
    }
    case encoder::DenseFeatureType::SCALAR: {
      checkNoValueType(dense, "inner dense SCALAR encoding");
      velox::DecodedVector decoded(*elements);
      return encodeDensePrimitive(*dense.nullHandling(), decoded, rows);
    }
    case encoder::DenseFeatureType::WEIGHTED:
      A11_NYI("WEIGHTED inner dense encoding via encodeInnerDenseValues");
  }
}

TensorPtr encodeInnerJaggedValues(
    const velox::VectorPtr& elements,
    encoder::MetadataView level,
    const RowRangesView& rows) {
  A11_CHECK(
      level.jaggedValues().isDense(),
      "inner jagged valueEncoding must have dense inner encoding, got {}",
      level.toString());
  const auto& jaggedMeta = level.asJagged();

  velox::DecodedVector decoded(*elements);
  const auto* arrayBase = decoded.base()->asChecked<velox::ArrayVector>();
  velox::DecodedVector decodedElems(*arrayBase->elements());

  JaggedArrayInfo scratch;
  if (decoded.isIdentityMapping()) {
    return encodeJaggedArray<true>(
        decoded, jaggedMeta, rows, decodedElems, scratch);
  }
  return encodeJaggedArray<false>(
      decoded, jaggedMeta, rows, decodedElems, scratch);
}

TensorPtr encodeEventEmbeddings(
    const velox::VectorPtr& events,
    const encoder::DenseFeatureMetadata& leaf,
    JaggedRepr repr,
    const RowRangesView& rows) {
  // Each row's events.
  velox::DecodedVector decoded(*events);
  const auto* eventArrays = decoded.base()->asChecked<velox::ArrayVector>();
  JaggedArrayInfo info;
  if (decoded.isIdentityMapping()) {
    encodeJaggedOffsetsInto<true>(decoded, rows, info, repr);
  } else {
    encodeJaggedOffsetsInto<false>(decoded, rows, info, repr);
  }

  // Each event's inner array, one embedding row.
  auto embeddings = encodeInnerDenseValues(
      eventArrays->elements(),
      leaf,
      RowRangesView::implicitOutputRows(info.ranges));
  return std::make_shared<JaggedTensor>(
      std::move(embeddings), std::move(info.offsets), repr);
}

TensorPtr encodeInnerValues(
    const velox::VectorPtr& elements,
    const encoder::FeatureValueEncoding& valueEncoding,
    const RowRangesView& rows) {
  switch (valueEncoding.getType()) {
    case encoder::FeatureValueEncoding::Type::dense:
      return encodeInnerDenseValues(elements, *valueEncoding.dense(), rows);
    case encoder::FeatureValueEncoding::Type::jagged:
      return encodeInnerJaggedValues(elements, valueEncoding, rows);
    case encoder::FeatureValueEncoding::Type::group:
      A11_NYI("valueEncoding with feature group inner encoding");
    case encoder::FeatureValueEncoding::Type::generic_non_tensor:
      A11_NYI("generic_non_tensor valueEncoding as inner values");
    case encoder::FeatureValueEncoding::Type::passthrough:
      A11_NYI("passthrough valueEncoding as inner values");
    case encoder::FeatureValueEncoding::Type::bitmask:
      A11_NYI("bitmask valueEncoding as inner values");
    case encoder::FeatureValueEncoding::Type::weighted_string:
      A11_NYI("weighted_string valueEncoding as inner values");
    default:
      A11_FAIL(
          "Unknown valueEncoding type: {}",
          static_cast<int>(valueEncoding.getType()));
  }
}

namespace {

// Builds the per-row boundaries and the coalesced element ranges for one jagged
// offset build. One instance per build: it walks source array positions,
// filling `offsetsData` (per `repr`: rebased output-row starts, or per-row
// lengths) and `ranges` (the source spans the value gather copies) while
// tracking the running offset. The two public drivers match the two
// RowRangesView forms. Purely organizational -- every method inlines, so
// codegen matches the equivalent flat loops.
template <bool kIdentityMapping, typename TRangeNullCount>
class JaggedOffsetBuilder {
 public:
  JaggedOffsetBuilder(
      const velox::DecodedVector& decoded,
      TRangeNullCount rangeNullCount,
      int64_t* offsetsData,
      int64_t base,
      JaggedRepr repr,
      std::vector<VectorRange>& ranges)
      : decoded_(decoded),
        arrayVector_(decoded.base()->asChecked<velox::ArrayVectorBase>()),
        arrayOffsets_(arrayVector_->rawOffsets()),
        arraySizes_(arrayVector_->rawSizes()),
        rangeNullCount_(rangeNullCount),
        offsetsData_(offsetsData),
        base_(base),
        emitLengths_(repr == JaggedRepr::Lengths),
        ranges_(ranges) {}

  int64_t totalElements() const {
    return cumulativeOffset_;
  }

  // Explicit-row form: outputRowIds[i] is range[i]'s output row (sorted
  // ascending; gaps are empty rows, repeats are grouped rows). Each range is a
  // single container position, fed straight to addPosition -- no per-position
  // loop.
  void buildExplicitRows(const RowRangesView& rows) {
    const auto& outputRowIds = *rows.outputRowIds;
    size_t entry = 0;
    for (vector_size_t r = 0; r < rows.numRows; ++r) {
      beginRow(r);
      while (entry < outputRowIds.size() && outputRowIds[entry] == r) {
        addPosition(rows.ranges[entry].offset);
        ++entry;
      }
      endRow(r);
    }
  }

  // Implicit-row form: each covered container position fans out to the next
  // output row, consuming the coalesced ranges directly.
  void buildImplicitRows(std::span<const VectorRange> ranges) {
    if constexpr (kIdentityMapping) {
      // Identity mapping guarantees the decoded view's nulls alias the base
      // vector's own bitmap, so we can range-scan it by output position: a
      // null-free range takes the fast path, one containing a null array falls
      // back to the per-position checked path.
      const uint64_t* arrayNulls = arrayVector_->rawNulls();
      for (const auto& range : ranges) {
        const bool clean = arrayNulls == nullptr ||
            velox::bits::countNulls(
                arrayNulls, range.offset, range.offset + range.size) == 0;
        if (clean) {
          emitCleanRange(range);
        } else {
          emitCheckedRange(range);
        }
      }
    } else {
      // Dictionary-wrapped: can't range-scan the base bitmap by output
      // position, so every position takes the checked path.
      for (const auto& range : ranges) {
        emitCheckedRange(range);
      }
    }
  }

 private:
  // Row `row` begins.  OFFSETS knows the row's boundary now -- its rebased
  // start -- while LENGTHS only knows it once the row's elements have been
  // counted, so that write waits for endRow().  Lengths are
  // position-independent, so base_ has no part in them.
  void beginRow(vector_size_t row) {
    if (emitLengths_) {
      rowStart_ = cumulativeOffset_;
    } else {
      offsetsData_[row] = cumulativeOffset_ + base_;
    }
  }

  void endRow(vector_size_t row) {
    if (emitLengths_) {
      offsetsData_[row] = cumulativeOffset_ - rowStart_;
    }
  }

  // Null-free kernel: append array `baseIdx`'s coalesced element range and
  // advance the running offset by its non-null element count.
  void accumulate(vector_size_t baseIdx) {
    if (arraySizes_[baseIdx] > 0) {
      const auto start = arrayOffsets_[baseIdx];
      const auto size = arraySizes_[baseIdx];
      appendCoalescedRange(ranges_, start, size);
      cumulativeOffset_ += size - rangeNullCount_(start, start + size);
    }
  }

  // One source position: skip a null array, else resolve the base index and
  // accumulate.
  void addPosition(vector_size_t pos) {
    if (decoded_.isNullAt(pos)) {
      return;
    }
    if constexpr (kIdentityMapping) {
      accumulate(pos);
    } else {
      accumulate(decoded_.index(pos));
    }
  }

  // Fan-out a range via the per-position checked path (a range that may hold a
  // null array, or a dictionary-wrapped container).
  void emitCheckedRange(const VectorRange& range) {
    const auto end = range.offset + range.size;
    for (vector_size_t pos = range.offset; pos < end; ++pos) {
      const auto row = row_++;
      beginRow(row);
      addPosition(pos);
      endRow(row);
    }
  }

  // Positions per contiguity check: bounds the boundaries a failed check
  // rewrites, and lets the contiguous chunks of a range keep the fast path.
  static constexpr vector_size_t kContiguousChunk = 1024;

  // Fan-out a null-free range chunk by chunk: the contiguous fast path for each
  // chunk it applies to, else the per-position accumulate.
  void emitCleanRange(const VectorRange& range) {
    const auto end = range.offset + range.size;
    for (auto begin = range.offset; begin < end;) {
      const auto chunkEnd = begin + std::min(end - begin, kContiguousChunk);
      if (!tryEmitContiguous(begin, chunkEnd)) {
        for (vector_size_t pos = begin; pos < chunkEnd; ++pos) {
          const auto row = row_++;
          beginRow(row);
          accumulate(pos);
          endRow(row);
        }
      }
      begin = chunkEnd;
    }
  }

  // Fast path for a contiguous, count-all, non-empty chunk [begin, end): the
  // output boundaries are a shifted copy of the ArrayVector's own rawOffsets --
  // or, for LENGTHS, of its rawSizes -- and the chunk is a single coalesced
  // element range. Returns false if the arrays are not back-to-back, leaving
  // row_ alone so emitCleanRange's fallback overwrites the boundaries written
  // here. Count-all only (RangeNotNull) -- with skipped nulls the boundaries
  // diverge from the ArrayVector's own.
  bool tryEmitContiguous(vector_size_t begin, vector_size_t end) {
    if constexpr (!std::is_same_v<TRangeNullCount, RangeNotNull>) {
      return false;
    } else {
      // Write the boundaries if the arrays are back-to-back: LENGTHS copies
      // the sizes, OFFSETS rebases the starts.
      const auto* offsets = arrayOffsets_;
      const auto* sizes = arraySizes_;
      int64_t* out = offsetsData_ + row_;
      const auto chunkStart = offsets[begin];
      const int64_t shift = cumulativeOffset_ + base_ - chunkStart;
      const auto lengthOf = [&](vector_size_t pos) -> int64_t {
        return sizes[pos];
      };
      const auto startOf = [&](vector_size_t pos) {
        return offsets[pos] + shift;
      };
      const bool backToBack = emitLengths_
          ? writeIfBackToBack(offsets, sizes, begin, end, out, lengthOf)
          : writeIfBackToBack(offsets, sizes, begin, end, out, startOf);
      if (!backToBack) {
        return false;
      }

      // Back-to-back: keep the rows, and the chunk's elements are one range.
      row_ += end - begin;
      const auto total = offsets[end - 1] + sizes[end - 1] - chunkStart;
      if (total > 0) {
        appendCoalescedRange(ranges_, chunkStart, total);
        cumulativeOffset_ += total;
      }
      return true;
    }
  }

  const velox::DecodedVector& decoded_;
  const velox::ArrayVectorBase* arrayVector_;
  const vector_size_t* arrayOffsets_;
  const vector_size_t* arraySizes_;
  TRangeNullCount rangeNullCount_;
  int64_t* offsetsData_;
  int64_t base_;
  bool emitLengths_;
  std::vector<VectorRange>& ranges_;
  int64_t cumulativeOffset_ = 0;
  // LENGTHS only: where the row beginRow() opened started.
  int64_t rowStart_ = 0;
  vector_size_t row_ = 0;
};

// The single boundary builder for all jagged encoding: writes `rows.numRows`
// int64 boundaries into the caller-owned `offsetsDst` (a sink's persistent
// offset buffer or a one-shot tensor) in the representation `repr` names --
// OFFSETS = the REBASED per-row cumulative starts (cumulative + base), LENGTHS
// = the per-row element counts, which are position-independent and so ignore
// `base` -- and fills `out.ranges` (coalesced source spans for the value
// gather) and `out.totalElements`, driven by the RowRangesView. rows.numRows is
// the output-row count; the form is selected by whether rows.outputRowIds is
// present (explicit-row) or absent (implicit-row fan-out). The count-all path
// passes RangeNotNull so `- rangeNullCount(...)` folds to `- 0`. See
// JaggedOffsetBuilder for the per-form logic.
template <bool kIdentityMapping, typename TRangeNullCount>
void encodeJaggedOffsetsImpl(
    const velox::DecodedVector& decoded,
    TRangeNullCount rangeNullCount,
    const RowRangesView& rows,
    int64_t* offsetsDst,
    int64_t base,
    JaggedArrayInfo& out,
    JaggedRepr repr) {
  // Localize the scratch so appendCoalescedRange keeps _M_finish in a register
  // across iterations (see encodeJaggedOffsetsInto).
  auto ranges = std::move(out.ranges);
  ranges.clear();
  ranges.reserve(rows.ranges.size());

  JaggedOffsetBuilder<kIdentityMapping, TRangeNullCount> builder(
      decoded, rangeNullCount, offsetsDst, base, repr, ranges);
  if (rows.outputRowIds.has_value()) {
    builder.buildExplicitRows(rows);
  } else {
    builder.buildImplicitRows(rows.ranges);
  }

  out.ranges = std::move(ranges);
  out.totalElements = builder.totalElements();
}

// Defined later in this TU's anonymous namespace; forward-declared so
// encodeJaggedArray can route through the single shared offset+flatten core.
template <bool kIdentityMapping>
void emitJaggedArrayInto(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const RowRangesView& rows,
    velox::DecodedVector& decodedElems,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink);

} // namespace

// Addresses output rows via RowRangesView (implicit-row when rows.outputRowIds
// is absent, explicit-row grouping/empties otherwise). Consumes the ranges the
// caller produced directly. Used by the feature group inner path, dense array
// callers, and the MAP/DICT jagged path.
template <bool kIdentityMapping>
TensorPtr encodeJaggedArray(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const RowRangesView& rows,
    velox::DecodedVector& decodedElems,
    JaggedArrayInfo& scratch) {
  TensorSink sink(boundaryRepr(metadata));
  emitJaggedArrayInto<kIdentityMapping>(
      decoded, metadata, rows, decodedElems, scratch, sink);
  return std::move(sink).takeResult();
}

// Explicit instantiations.
template TensorPtr encodeJaggedArray<true>(
    const velox::DecodedVector&,
    const encoder::JaggedFeatureMetadata&,
    const RowRangesView&,
    velox::DecodedVector&,
    JaggedArrayInfo&);
template TensorPtr encodeJaggedArray<false>(
    const velox::DecodedVector&,
    const encoder::JaggedFeatureMetadata&,
    const RowRangesView&,
    velox::DecodedVector&,
    JaggedArrayInfo&);

void encodeJaggedArrayInto(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const RowRangesView& rows,
    velox::DecodedVector& decodedElems,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink) {
  if (decoded.isIdentityMapping()) {
    emitJaggedArrayInto<true>(
        decoded, metadata, rows, decodedElems, scratch, sink);
  } else {
    emitJaggedArrayInto<false>(
        decoded, metadata, rows, decodedElems, scratch, sink);
  }
}

TensorPtr encodeThroughOneShotSink(
    folly::FunctionRef<void(JaggedFeatureSink&)> emit,
    JaggedRepr repr) {
  TensorSink sink(repr);
  emit(sink);
  return std::move(sink).takeResult();
}

std::vector<std::pair<int64_t, TensorPtr>> encodeThroughOneShotSinks(
    std::span<const int64_t> featureIds,
    std::span<const JaggedRepr> representations,
    folly::FunctionRef<void(std::span<JaggedFeatureSink*>)> emit) {
  A11_CHECK_EQ(featureIds.size(), representations.size());
  std::vector<TensorSink> sinks;
  sinks.reserve(representations.size());
  for (const auto representation : representations) {
    sinks.emplace_back(representation);
  }
  std::vector<JaggedFeatureSink*> sinkPtrs;
  sinkPtrs.reserve(sinks.size());
  for (auto& sink : sinks) {
    sinkPtrs.push_back(&sink);
  }
  emit(sinkPtrs);

  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(featureIds.size());
  for (size_t i = 0; i < featureIds.size(); ++i) {
    auto result = std::move(sinks[i]).takeResult();
    A11_CHECK(
        result != nullptr,
        "encoder produced no output for feature {}; every requested feature "
        "must drive its sink exactly once",
        featureIds[i]);
    entries.emplace_back(featureIds[i], std::move(result));
  }
  return entries;
}

template <bool kIdentityMapping>
void encodeJaggedOffsetsInto(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    JaggedArrayInfo& out,
    JaggedRepr repr) {
  // Non-streaming callers still want an owned boundary tensor: allocate it and
  // build into it via the shared core.  A single slice, so base = 0.
  out.offsets = at::empty({rows.numRows}, at::kLong);
  encodeJaggedOffsetsImpl<kIdentityMapping>(
      decoded,
      RangeNotNull{},
      rows,
      out.offsets.data_ptr<int64_t>(),
      0,
      out,
      repr);
}

template void encodeJaggedOffsetsInto<true>(
    const velox::DecodedVector&,
    const RowRangesView&,
    JaggedArrayInfo&,
    JaggedRepr);
template void encodeJaggedOffsetsInto<false>(
    const velox::DecodedVector&,
    const RowRangesView&,
    JaggedArrayInfo&,
    JaggedRepr);

void encodeJaggedOffsetsIntoBuffer(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    int64_t* offsetsDst,
    int64_t base,
    JaggedArrayInfo& out,
    JaggedRepr repr) {
  if (decoded.isIdentityMapping()) {
    encodeJaggedOffsetsImpl<true>(
        decoded, RangeNotNull{}, rows, offsetsDst, base, out, repr);
  } else {
    encodeJaggedOffsetsImpl<false>(
        decoded, RangeNotNull{}, rows, offsetsDst, base, out, repr);
  }
}

TensorPtr encodeJagged(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  A11_CHECK(
      jagged.valueEncoding().has_value(),
      "jagged encoding requires valueEncoding to be set");
  const auto& valueEncoding = *jagged.valueEncoding();

  switch (valueEncoding.getType()) {
    case encoder::FeatureValueEncoding::Type::dense:
      return encodeJaggedFlat(vector, jagged, outputFormat, featureIds, range);
    case encoder::FeatureValueEncoding::Type::jagged:
      return encodeJaggedEvent(vector, jagged, outputFormat, featureIds, range);
    case encoder::FeatureValueEncoding::Type::bitmask:
      return encodeBitmask(vector, jagged, outputFormat, featureIds, range);
    case encoder::FeatureValueEncoding::Type::group:
      return encodeJaggedGroup(vector, jagged, outputFormat, range);
    case encoder::FeatureValueEncoding::Type::weighted_string:
      return encodeJaggedWeightedString(
          vector, jagged, outputFormat, featureIds, range);
    default:
      A11_NYI("Jagged encoding for valueEncoding type: {}", toString(jagged));
  }
}

namespace {

// ---- Streaming sink cores --------------------------------------------------
//
// emitJaggedArrayInto / emitWeightedInto are the single offset+flatten cores
// for the FLAT / FLAT_WEIGHTED jagged paths -- the offset builders
// (encodeJaggedOffsetsImpl + with*NullCounter / RangeNotNull) and the flatten
// helpers (flattenDecodedVectorInto + patchNulls) writing into a
// caller-provided JaggedFeatureSink.  The allocating encode() path drives them
// with a one-shot TensorSink (encodeJaggedArray / encodeWeightedJaggedMapImpl
// above), while a rebatching caller drives them with a JaggedStream to flatten
// many input slices straight into the batch it is assembling, skipping the
// per-slice values tensor
// + cat.

// Streams one ARRAY<T> feature into `sink`: builds offsets then gathers element
// values (via flattenDecodedVectorInto + patchNulls, the same primitives
// encodeDensePrimitive uses) directly into the sink's reserved buffers.
template <bool kIdentityMapping>
void emitJaggedArrayInto(
    const velox::DecodedVector& decoded,
    const encoder::JaggedFeatureMetadata& metadata,
    const RowRangesView& rows,
    velox::DecodedVector& decodedElems,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink) {
  checkNoValueType(
      *metadata.valueEncoding()->dense(), "jagged SCALAR encoding");
  auto nullHandling =
      encoder::MetadataView{*metadata.valueEncoding()}.nullHandling();
  const auto scalarType = toScalarType(decodedElems.base()->typeKind());
  const auto elemSize = static_cast<int64_t>(c10::elementSize(scalarType));

  // Reserve the offset slots and capture the rebase base (the running value
  // count, pre-commit) up front: the builder writes rebased offsets straight
  // into the sink's buffer, and commit(numValues) below advances that count.
  const int64_t numRows = rows.numRows;
  int64_t base;
  int64_t* offDst = sink.reserveOffsets(numRows, base);

  // SKIP with nulls present: offsets count only non-null elements and values
  // are gathered null-compacted into a DenseTensor, with no mask.
  if (nullHandling == encoder::NullHandling::SKIP) {
    if (decodedElems.hasNulls()) {
      withArrayNullCounter(decodedElems, [&](auto rangeNullCount) {
        encodeJaggedOffsetsImpl<kIdentityMapping>(
            decoded,
            rangeNullCount,
            rows,
            offDst,
            base,
            scratch,
            sink.boundaryRepr());
      });
      const int64_t numValues = scratch.totalElements;
      char* dst = sink.reserveValues(numValues, scalarType);
      flattenDecodedVectorInto(
          dst,
          elemSize,
          scratch.ranges,
          [&](vector_size_t j) { return decodedElems.isNullAt(j); },
          decodedElems);
      sink.commit(numValues);
      sink.commitOffsets(numRows);
      return;
    }
    // No nulls: SKIP collapses to the NO_MASK count-all fast path.
    nullHandling = encoder::NullHandling::NO_MASK;
  }

  // NO_MASK / ADD_MASK: count-all offsets, NeverNull bulk flatten, then
  // patchNulls zeros null positions (and clears the mask, for ADD_MASK).
  encodeJaggedOffsetsImpl<kIdentityMapping>(
      decoded,
      RangeNotNull{},
      rows,
      offDst,
      base,
      scratch,
      sink.boundaryRepr());
  const int64_t numValues = scratch.totalElements;
  char* dst = sink.reserveValues(numValues, scalarType);
  flattenDecodedVectorInto(
      dst, elemSize, scratch.ranges, NeverNull{}, decodedElems);
  bool* mask = nullHandling == encoder::NullHandling::ADD_MASK
      ? sink.reserveMask(numValues)
      : nullptr;
  patchNulls(dst, elemSize, mask, numValues, decodedElems, scratch.ranges);
  sink.commit(numValues);
  sink.commitOffsets(numRows);
}

// Writes `numRows` empty rows' boundaries into `sink`: every row's where the
// values stand.
void reserveEmptyRows(int64_t numRows, JaggedFeatureSink& sink) {
  int64_t base;
  int64_t* boundaries = sink.reserveOffsets(numRows, base);
  std::fill_n(
      boundaries,
      numRows,
      sink.boundaryRepr() == JaggedRepr::Lengths ? int64_t{0} : base);
}

// Streams `numRows` empty rows of element type `scalarType` into `sink`: what
// a feature the input lacks contributes. The same calls an ARRAY with no
// entries makes, so the output is the same: no values, a mask only under
// ADD_MASK, and every row's boundary where the values stand.
void emitEmptyJaggedFeatureInto(
    at::ScalarType scalarType,
    const encoder::JaggedFeatureMetadata& metadata,
    int64_t numRows,
    JaggedFeatureSink& sink) {
  reserveEmptyRows(numRows, sink);
  sink.reserveValues(0, scalarType);
  if (encoder::MetadataView{*metadata.valueEncoding()}.addsMask()) {
    sink.reserveMask(0);
  }
  sink.commit(0);
  sink.commitOffsets(numRows);
}

// Streams `numRows` empty rows of a weighted feature, keys of `keyType` and
// weights of `weightType`, into `sink`: what a feature the input lacks
// contributes. The same calls a MAP with no entries makes, so the output is
// the same: no keys or weights, and every row's boundary where they stand.
void emitEmptyWeightedFeatureInto(
    at::ScalarType keyType,
    at::ScalarType weightType,
    int64_t numRows,
    JaggedFeatureSink& sink) {
  reserveEmptyRows(numRows, sink);
  sink.reserveValues(0, keyType);
  sink.reserveWeights(0, weightType);
  sink.commit(0);
  sink.commitOffsets(numRows);
}

} // namespace

// Streams a single ARRAY<ARRAY<T>> EVENT SINGLE column into `sink` as a nested
// JaggedTensor(JaggedTensor), the streaming counterpart of
// encodeJaggedEventArray.  Writes the outer offsets and advances the sink's
// nested-row count, then drives the inner jagged array through the nested inner
// sink -- the same offset+flatten core the leaf FLAT path uses -- so no
// intermediate fragment is materialized.  A one-shot TensorSink starts its
// running counts at 0, so its offsets match encodeJaggedEventArray's 0-based
// output byte-for-byte; a streaming JaggedStream rebases them onto its running
// counts, reproducing JaggedTensor::cat.
void encodeJaggedEventArrayInto(
    ArrayInputStream& outer,
    const encoder::JaggedFeatureMetadata& jagged,
    const RowRangesView& outerRows,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch) {
  // The outer arrays' decode, and their elements read as the inner arrays.
  A11_CHECK(!outer.hasWeights(), "EVENT SINGLE encoding requires ARRAY input");
  const velox::DecodedVector& decodedOuter = outer.decoded();
  ArrayInputStream& inner = outer.getElementArrays();
  A11_CHECK(
      !inner.hasWeights(),
      "EVENT SINGLE encoding requires ARRAY<ARRAY<T>> input");

  // Outer offsets index the inner rows: reserved straight from the sink and
  // rebased by its running inner-row count (captured before commitNestedRows).
  // The outer build fills scratch.outer.ranges, which the inner build below
  // reads while it writes scratch.inner -- so the two scratches must be
  // distinct.
  JaggedArrayInfo& outerInfo = scratch.outer;
  const int64_t outerNumRows = outerRows.numRows;
  int64_t base;
  int64_t* offDst = sink.reserveOffsets(outerNumRows, base);
  if (decodedOuter.isIdentityMapping()) {
    encodeJaggedOffsetsImpl<true>(
        decodedOuter,
        RangeNotNull{},
        outerRows,
        offDst,
        base,
        outerInfo,
        sink.boundaryRepr());
  } else {
    encodeJaggedOffsetsImpl<false>(
        decodedOuter,
        RangeNotNull{},
        outerRows,
        offDst,
        base,
        outerInfo,
        sink.boundaryRepr());
  }
  sink.commitOffsets(outerNumRows);
  sink.commitNestedRows(outerInfo.totalElements);

  JaggedFeatureSink* innerSink = sink.nestedInner();
  A11_CHECK(
      innerSink != nullptr,
      "EVENT SINGLE streaming requires a nested inner sink");

  // Inner jagged array (mirrors encodeInnerJaggedValues): EVENT SINGLE's
  // valueEncoding is always jagged-typed with a dense inner encoding.
  const encoder::MetadataView level{*jagged.valueEncoding()};
  A11_CHECK(
      level.jaggedValues().isDense(),
      "inner jagged valueEncoding must have dense inner encoding, got {}",
      level.toString());
  const auto& innerJagged = level.asJagged();
  const RowRangesView innerRows =
      RowRangesView::implicitOutputRows(outerInfo.ranges);
  encodeJaggedArrayInto(
      inner.decoded(),
      innerJagged,
      innerRows,
      inner.elements(),
      scratch.inner,
      *innerSink);
}

void encodeJaggedEventArrayInto(
    ArrayInputStream& outer,
    const encoder::JaggedFeatureMetadata& jagged,
    VectorRange range,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch) {
  encodeJaggedEventArrayInto(
      outer,
      jagged,
      RowRangesView::implicitOutputRows(
          std::span<const VectorRange>{&range, 1}),
      sink,
      scratch);
}

namespace {

// The same over a column, decoded for this call: the one-shot encode() and
// encodeJaggedInto()'s path.
void emitJaggedEventArrayInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    VectorRange range,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch) {
  A11_CHECK(
      vector->typeKind() == velox::TypeKind::ARRAY,
      "EVENT SINGLE encoding requires ARRAY input, got: {}",
      vector->type()->toString());
  ArrayInputStream outer(*vector);
  encodeJaggedEventArrayInto(outer, jagged, range, sink, scratch);
}

// Streams one weighted MAP<K, V> feature into `sink` from precomputed key/value
// DecodedVectors and their combined null state (keys -> values buffer, weights
// -> weights buffer, assembled as a DenseWeightedTensor).  Shared core for both
// the internal-decode emitWeightedInto below and the allocating
// encodeWeightedJaggedMapImpl (via a one-shot TensorSink); callers that share
// one inner map across features (the combined multi-feature path) decode its
// keys/values and scan nulls once and pass them here, so the O(innerEntries)
// null scan and key/value decode are not repeated per feature.
template <bool kIdentityMapping>
void emitWeightedInto(
    const velox::DecodedVector& decoded,
    velox::DecodedVector& decodedKeys,
    velox::DecodedVector& decodedValues,
    bool anyNulls,
    const RowRangesView& rows,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink) {
  // Reserve the offset slots + capture the rebase base (pre-commit running
  // value count); the builder writes rebased offsets straight into the sink's
  // buffer.
  const int64_t numRows = rows.numRows;
  int64_t base;
  int64_t* offDst = sink.reserveOffsets(numRows, base);
  if (anyNulls) {
    withMapNullCounter(decodedKeys, decodedValues, [&](auto rangeNullCount) {
      encodeJaggedOffsetsImpl<kIdentityMapping>(
          decoded,
          rangeNullCount,
          rows,
          offDst,
          base,
          scratch,
          sink.boundaryRepr());
    });
  } else {
    encodeJaggedOffsetsImpl<kIdentityMapping>(
        decoded,
        RangeNotNull{},
        rows,
        offDst,
        base,
        scratch,
        sink.boundaryRepr());
  }

  const int64_t numValues = scratch.totalElements;
  const auto keyType = toScalarType(decodedKeys.base()->typeKind());
  const auto idType = sink.idType(keyType);
  const auto weightType = toScalarType(decodedValues.base()->typeKind());
  char* keysDst = sink.reserveValues(numValues, idType);
  char* weightsDst = sink.reserveWeights(numValues, weightType);
  const auto weightSize = static_cast<int64_t>(c10::elementSize(weightType));

  // The keys, as the sink holds them: copied, or widened to int64 range by
  // range.
  const auto flattenKeys = [&](const auto& isNullAt) {
    if (idType == keyType) {
      flattenDecodedVectorInto(
          keysDst,
          static_cast<int64_t>(c10::elementSize(keyType)),
          scratch.ranges,
          isNullAt,
          decodedKeys);
      return;
    }
    A11_CHECK_EQ(
        static_cast<int>(idType),
        static_cast<int>(at::kLong),
        "WEIGHTED ids widen only to int64");
    int64_t written = 0;
    for (const auto& range : scratch.ranges) {
      written += flattenMapKeysInto(
          reinterpret_cast<int64_t*>(keysDst),
          written,
          range,
          isNullAt,
          decodedKeys);
    }
  };

  if (!anyNulls) {
    flattenKeys(NeverNull{});
    flattenDecodedVectorInto(
        weightsDst, weightSize, scratch.ranges, NeverNull{}, decodedValues);
  } else {
    // Keys and weights gather through the same combined predicate (key-or-value
    // null -> skip the pair) so they stay aligned.
    auto isNullAt = [&](vector_size_t j) {
      return decodedKeys.isNullAt(j) || decodedValues.isNullAt(j);
    };
    flattenKeys(isNullAt);
    flattenDecodedVectorInto(
        weightsDst, weightSize, scratch.ranges, isNullAt, decodedValues);
  }
  sink.commit(numValues);
  sink.commitOffsets(numRows);
}

// Decodes the map's keys/values and their combined null state, then delegates
// to the precomputed-keys core above.  For callers whose `decoded` differs per
// call (single-feature and ROW-of-maps paths), where the null scan is not
// redundant.
template <bool kIdentityMapping>
void emitWeightedInto(
    const velox::DecodedVector& decoded,
    const RowRangesView& rows,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink) {
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  velox::DecodedVector decodedKeys(*mapVector->mapKeys());
  velox::DecodedVector decodedValues(*mapVector->mapValues());
  // hasNulls() (not mayHaveNulls()) drops flagged-but-clean buffers so a clean
  // run takes the NeverNull bulk copy instead of the combined skip predicate.
  // Scan values (weights) first: they carry nulls more often than keys, so ||
  // short-circuits past the key scan on the common weighted-null case (matches
  // the values-first order in encodeWeightedJaggedMapImpl).
  const bool anyNulls = decodedValues.hasNulls() || decodedKeys.hasNulls();
  emitWeightedInto<kIdentityMapping>(
      decoded, decodedKeys, decodedValues, anyNulls, rows, scratch, sink);
}

} // namespace

void encodeJaggedWeightedInto(
    ArrayInputStream& arrays,
    const RowRangesView& rows,
    JaggedArrayInfo& scratch,
    JaggedFeatureSink& sink) {
  const bool anyNulls = arrays.weightedEntriesHaveNulls();
  if (arrays.decoded().isIdentityMapping()) {
    emitWeightedInto<true>(
        arrays.decoded(),
        arrays.elements(),
        arrays.weights(),
        anyNulls,
        rows,
        scratch,
        sink);
  } else {
    emitWeightedInto<false>(
        arrays.decoded(),
        arrays.elements(),
        arrays.weights(),
        anyNulls,
        rows,
        scratch,
        sink);
  }
}

namespace {

// Shared FLAT emit core for both encode() (via one-shot TensorSinks) and the
// rebatcher (via JaggedStreams), over a ROW or a MAP binding: feature `f` of
// the slice `binding` has begun into `sink`, read as what it is.
template <typename TBinding>
void encodeJaggedFlatFeatureIntoImpl(
    TBinding& binding,
    const encoder::JaggedFeatureMetadata& metadata,
    VectorRange range,
    size_t f,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch) {
  checkNoValueType(*metadata.valueEncoding()->dense(), "jagged encoding");
  switch (binding.featureValues(f)) {
    // An ARRAY child or values: its arrays at the slice's rows, or empty rows
    // of its types when the input lacks it. Under FLAT_WEIGHTED, a MAP read
    // as arrays of its keys, weighted by its values.
    case FeatureValues::kArrays: {
      const bool weighted = binding.weighted();
      auto* arrays = binding.getArrayInputStream(f);

      // None in this input: empty rows.
      if (arrays == nullptr) {
        if (weighted) {
          emitEmptyWeightedFeatureInto(
              binding.scalarType(f), binding.weightType(f), range.size, sink);
        } else {
          emitEmptyJaggedFeatureInto(
              binding.scalarType(f), metadata, range.size, sink);
        }
        break;
      }

      // Weighted: the keys and their weights.
      if (weighted) {
        encodeJaggedWeightedInto(*arrays, binding.rows(f), scratch.outer, sink);
        break;
      }

      // Unweighted: the elements.
      encodeJaggedArrayInto(
          arrays->decoded(),
          metadata,
          binding.rows(f),
          arrays->elements(),
          scratch.outer,
          sink);
      break;
    }

    // An OPAQUE ROW child: its payloads, read by its type's registered
    // encoder. A MAP's features are never OPAQUE.
    case FeatureValues::kOpaque:
      if constexpr (std::is_same_v<TBinding, RowFeatureBinding>) {
        JaggedFeatureSink* sinkPtr = &sink;
        emitOpaqueInto(
            binding.childType(f),
            binding.template getView<std::shared_ptr<void>>(f, range),
            metadata,
            binding.featureIds().subspan(f, 1),
            range,
            std::span<JaggedFeatureSink*>(&sinkPtr, 1));
        break;
      }
      A11_FAIL("Jagged FLAT feature {} is OPAQUE", binding.featureId(f));

    // Jagged's rules bind no scalar or ROW features.
    case FeatureValues::kScalars:
    case FeatureValues::kRows:
      A11_FAIL(
          "Jagged FLAT feature {} is not arrays or OPAQUE",
          binding.featureId(f));
  }
}

// Every feature of the slice, one sink per bound feature, in the binding's
// order (matching the DictTensor/ListTensor key order encode() produces).
template <typename TBinding>
void encodeJaggedFlatIntoImpl(
    TBinding& binding,
    const encoder::JaggedFeatureMetadata& metadata,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  binding.beginSlice(range);
  for (size_t f = 0; f < binding.numFeatures(); ++f) {
    encodeJaggedFlatFeatureIntoImpl(
        binding, metadata, range, f, *sinks[f], scratch);
  }
}

} // namespace

void encodeJaggedFlatFeatureInto(
    RowFeatureBinding& binding,
    const encoder::JaggedFeatureMetadata& metadata,
    VectorRange range,
    size_t f,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch) {
  encodeJaggedFlatFeatureIntoImpl(binding, metadata, range, f, sink, scratch);
}

void encodeJaggedFlatInto(
    RowFeatureBinding& binding,
    const encoder::JaggedFeatureMetadata& metadata,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  encodeJaggedFlatIntoImpl(binding, metadata, range, sinks, scratch);
}

void encodeJaggedEventCandidatesInto(
    RowFeatureBinding& binding,
    const encoder::JaggedFeatureMetadata& inner,
    std::span<const int64_t> counts,
    int64_t numCandidates,
    size_t f,
    JaggedFeatureSink& sink,
    JaggedEncodeScratch& scratch) {
  // Each of the feature's events, one inner array, in its row's next slot.
  auto& events = *binding.getArrayInputStream(f);
  auto& slots = scratch.rows;
  mapEventCandidates(binding.rows(f), events, counts, numCandidates, slots);

  // The inner arrays in their slots, empty slots left without items.
  auto& innerArrays = events.getElementArrays();
  encodeJaggedArrayInto(
      innerArrays.decoded(),
      inner,
      slots,
      innerArrays.elements(),
      scratch.outer,
      sink);
}

void encodeJaggedFlatInto(
    MapFeatureBinding& binding,
    const encoder::JaggedFeatureMetadata& metadata,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  encodeJaggedFlatIntoImpl(binding, metadata, range, sinks, scratch);
}

namespace {

// Per-input-type streaming cores for encodeJaggedInto(). Each writes `sinks`
// and returns true, or returns false -- leaving the sinks untouched -- for a
// shape this fast path does not handle, so the caller falls back to encode().

// OPAQUE -> the registered encoder expands the payload into the requested
// features, writing the positional sinks directly.
bool tryEncodeOpaqueInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    const FeatureSelection& featureIds,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  // An OPAQUE column has no children to map, so the declared ids are already
  // the output order -- one sink each, no resolution step.
  if (!featureIds.hasIds() || featureIds.ids().empty() ||
      sinks.size() != featureIds.ids().size()) {
    return false;
  }
  // Same contract encodeJaggedOpaqueEntries enforces on the allocating path,
  // declined rather than thrown so the caller falls back to encode(), which
  // reports it.
  if (!weightedNullHandlingSupported(jagged)) {
    return false;
  }
  encodeOpaqueInto(
      vector, jagged, featureIds.ids(), range, sinks, scratch.arena);
  return true;
}

// ARRAY -> single-feature JaggedTensor (SCALAR values only).
bool tryEncodeArrayInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  const bool useInnerDispatch =
      !encoder::MetadataView{*jagged.valueEncoding()}.isScalar();
  if (useInnerDispatch || sinks.size() != 1) {
    return false;
  }
  velox::DecodedVector decoded(*vector);
  const auto* baseArray = decoded.base()->asChecked<velox::ArrayVector>();
  velox::DecodedVector decodedElems(*baseArray->elements());
  const RowRangesView rows = RowRangesView::implicitOutputRows(
      std::span<const VectorRange>{&range, 1});
  if (decoded.isIdentityMapping()) {
    emitJaggedArrayInto<true>(
        decoded, jagged, rows, decodedElems, scratch.outer, *sinks[0]);
  } else {
    emitJaggedArrayInto<false>(
        decoded, jagged, rows, decodedElems, scratch.outer, *sinks[0]);
  }
  return true;
}

// Multi-feature ROW<ARRAY<T>...> (FLAT) / ROW<MAP<K, V>...> (WEIGHTED): one
// sink per resolved feature, in resolveFeatures order. SINGLE unwraps to one
// feature / one sink and also lands here.
bool tryEncodeRowInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    const FeatureSelection& featureIds,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  if (!weightedNullHandlingSupported(jagged)) {
    return false;
  }

  // ARRAY children, or MAP ones when weighted, through a binding for this call.
  const auto rowType = velox::asRowType(vector->type());
  auto binding = encoder::MetadataView{*jagged.valueEncoding()}.isWeighted()
      ? bindJaggedWeightedFeatures(rowType, featureIds)
      : bindJaggedFeatures(rowType, featureIds);
  if (binding.numFeatures() == 0 || sinks.size() != binding.numFeatures()) {
    return false;
  }
  binding.beginInput(*vector);
  encodeJaggedFlatInto(binding, jagged, range, sinks, scratch);
  return true;
}

// MAP<int, ARRAY<T>> (FLAT) / MAP<int, MAP<K, V>> (WEIGHTED): one sink per
// requested feature id, plus the weighted SINGLE MAP<K, V> shape that carries a
// single feature with no inner map.
bool tryEncodeMapInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  const bool isWeighted =
      encoder::MetadataView{*jagged.valueEncoding()}.isWeighted();
  if (!weightedNullHandlingSupported(jagged)) {
    return false;
  }
  checkNoValueType(*jagged.valueEncoding()->dense(), "jagged MAP encoding");

  // A weighted SINGLE MAP<K, V>: one feature, its keys and their weights.
  if (isWeighted && outputFormat == encoder::FeatureOutputFormat::SINGLE &&
      vector->type()->asMap().valueType()->kind() != velox::TypeKind::MAP) {
    if (sinks.size() != 1) {
      return false;
    }
    ArrayInputStream arrays(*vector);
    encodeJaggedWeightedInto(
        arrays,
        RowRangesView::implicitOutputRows(
            std::span<const VectorRange>{&range, 1}),
        scratch.outer,
        *sinks[0]);
    return true;
  }

  if (!featureIds.hasIds()) {
    return false;
  }
  // For SINGLE the caller unwraps to one JaggedTensor; DICT/LIST keep one per
  // feature.  Either way one sink per requested feature id.
  if (sinks.size() != featureIds.ids().size()) {
    return false;
  }
  if (featureIds.ids().empty()) {
    return true;
  }

  // ARRAY values, or MAP ones when weighted, through a binding for this call.
  const auto& mapType = vector->type()->asMap();
  if (!isIdKind(mapType.keyType()->kind())) {
    return false;
  }
  auto binding = isWeighted ? bindJaggedWeightedFeatures(mapType, featureIds)
                            : bindJaggedFeatures(mapType, featureIds);
  binding.beginInput(*vector);
  encodeJaggedFlatInto(binding, jagged, range, sinks, scratch);
  return true;
}

} // namespace

// One ROW child holding one feature as an OPAQUE payload. The whole-column
// case hands its encoder every feature at once; here the child is named after
// its feature like any other, so the encoder is handed just that one.
//
// The payload addresses its rows positionally, while the ROW paths reach the
// base vector through the ROW's own mapping. Rather than restrict the input,
// the mapping is composed into the stream the payload reads -- see the body.
void emitOpaqueFeatureInto(
    velox::DecodedVector& decodedRow,
    velox::DecodedVector& decodedChild,
    const encoder::JaggedFeatureMetadata& metadata,
    int64_t featureId,
    VectorRange range,
    SourceArena& arena,
    JaggedFeatureSink& sink) {
  // The sibling ARRAY and MAP paths fold the parent's mapping and nulls into
  // their row ranges before emitting. This does the same for the payload, by
  // composing them into the stream it reads: a dictionary index resolves to a
  // base position and a null parent row reads as null, so the encoder's
  // positional addressing is right without it knowing a parent exists.
  // Identity-mapped and null-free parents compose to the child's own view,
  // allocating nothing.
  // Rewound per composition, not per encode: SourceArena only grows until it
  // is told otherwise, so a rebatching caller reusing this scratch across
  // slices would accumulate a buffer per feature per slice. Safe here because
  // emitOpaqueInto consumes the view before returning.
  arena.reset();
  const auto source = detail::sourceViewFromRowChild<std::shared_ptr<void>>(
      decodedRow,
      decodedChild,
      range.offset + range.size,
      arena,
      decodedRow.isIdentityMapping(),
      decodedRow.mayHaveNulls());

  JaggedFeatureSink* sinkPtr = &sink;
  emitOpaqueInto(
      *decodedChild.base()->type(),
      source,
      metadata,
      std::span<const int64_t>{&featureId, 1},
      range,
      std::span<JaggedFeatureSink*>{&sinkPtr, 1});
}

namespace {

// Nested counterpart of tryEncodeArrayInto: a bare ARRAY<ARRAY<T>> column
// flattens straight into a single sink, but only for SINGLE output -- the
// column carries no feature keying to build a DICT or LIST from.
bool tryEncodeEventArrayInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  // EMBEDDING items are [events, D] rows, which no sink holds.
  if (outputFormat != encoder::FeatureOutputFormat::SINGLE ||
      sinks.size() != 1 ||
      encoder::MetadataView{*jagged.valueEncoding()}
          .jaggedValues()
          .isEmbedding()) {
    return false;
  }
  emitJaggedEventArrayInto(vector, jagged, range, *sinks[0], scratch);
  return true;
}

} // namespace

void checkKeyedJaggedLengths(const encoder::JaggedFeatureMetadata& jagged) {
  A11_CHECK(
      boundaryRepr(jagged) == JaggedRepr::Lengths,
      "a column encoding to a KeyedJaggedTensor must declare LENGTHS "
      "boundaries, as a KeyedJaggedTensor holds lengths only");
}

// Deduplicated features rewrite the feature-id space after the fact, and
// COMBINED packs a feature-major values buffer via a per-feature scatter. Both
// need a whole-batch view the streaming paths do not have, so both fall back
// to encode().
bool streamsPerFeature(
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat) {
  if (!jagged.valueEncoding().has_value()) {
    return false;
  }
  return !deduplicatesIds(jagged) &&
      outputFormat != encoder::FeatureOutputFormat::COMBINED;
}

bool encodeJaggedInto(
    const velox::VectorPtr& vector,
    const encoder::JaggedFeatureMetadata& jagged,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range,
    std::span<JaggedFeatureSink*> sinks,
    JaggedEncodeScratch& scratch) {
  if (!streamsPerFeature(jagged, outputFormat)) {
    return false;
  }

  switch (jagged.valueEncoding()->getType()) {
    // Nested (two levels of offsets): an opaque payload streams through its
    // registered encoder, and the ARRAY<ARRAY<T>> SINGLE shape flattens
    // straight into the one sink (fragment-free) via
    // emitJaggedEventArrayInto. Multi-feature DICT/LIST falls back.
    case encoder::FeatureValueEncoding::Type::jagged:
      switch (vector->typeKind()) {
        case velox::TypeKind::OPAQUE:
          return tryEncodeOpaqueInto(
              vector, jagged, featureIds, range, sinks, scratch);
        case velox::TypeKind::ARRAY:
          return tryEncodeEventArrayInto(
              vector, jagged, outputFormat, range, sinks, scratch);
        default:
          return false;
      }

    // Flat (FLAT / FLAT_WEIGHTED): each input type streams its own shape into
    // the sinks, or declines so the caller falls back.
    case encoder::FeatureValueEncoding::Type::dense:
      switch (vector->typeKind()) {
        case velox::TypeKind::ARRAY:
          return tryEncodeArrayInto(vector, jagged, range, sinks, scratch);
        case velox::TypeKind::ROW:
          return tryEncodeRowInto(
              vector, jagged, featureIds, range, sinks, scratch);
        case velox::TypeKind::MAP:
          return tryEncodeMapInto(
              vector, jagged, outputFormat, featureIds, range, sinks, scratch);
        case velox::TypeKind::OPAQUE:
          return tryEncodeOpaqueInto(
              vector, jagged, featureIds, range, sinks, scratch);
        default:
          return false;
      }

    // Feature group and pass-through encodings never stream.
    default:
      return false;
  }
}

} // namespace facebook::a11::detail
