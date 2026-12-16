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

#include "a11/KeyedJaggedTensor.h"

#include <algorithm>

#include <fmt/core.h>

#include "a11/FeatureSliceGather.h"
#include "a11/TensorAllocation.h"

namespace facebook::a11 {

KeyedJaggedTensor::KeyedJaggedTensor(
    KeyedJaggedShapePtr shape,
    std::vector<std::string> keys,
    at::Tensor lengths,
    TensorPtr values)
    : TensorBase(std::move(shape)),
      keys_(std::move(keys)),
      lengths_(normalizeLengths(std::move(lengths), keys_.size())),
      values_(std::move(values)) {
  validate();
}

KeyedJaggedTensor::KeyedJaggedTensor(
    std::vector<std::string> keys,
    at::Tensor lengths,
    TensorPtr values)
    : TensorBase(KEYED_JAGGED(values ? values->shape() : TensorShapePtr{})),
      keys_(std::move(keys)),
      lengths_(normalizeLengths(std::move(lengths), keys_.size())),
      values_(std::move(values)) {
  validate();
}

const std::string& KeyedJaggedTensor::keyAt(int64_t index) const {
  A11_CHECK_LT(index, numKeys(), "KeyedJaggedTensor::keyAt index out of range");
  return keys_[index];
}

const TensorPtr& KeyedJaggedTensor::valueAt(int64_t index) const {
  A11_CHECK_LT(
      index, numKeys(), "KeyedJaggedTensor::valueAt index out of range");
  return cachedValueAt(index);
}

const TensorPtr& KeyedJaggedTensor::cachedValueAt(int64_t index) const {
  if (perKeyValues_.empty() && numKeys() > 0) {
    auto offsets = offsetPerKey();
    perKeyValues_.resize(numKeys());
    for (int64_t i = 0; i < numKeys(); i++) {
      auto start = offsets[i].item<int64_t>();
      auto length = offsets[i + 1].item<int64_t>() - start;
      perKeyValues_[i] =
          length > 0 ? values_->slice(start, length) : values_->slice(0, 0);
    }
  }
  return perKeyValues_[index];
}

std::string KeyedJaggedTensor::debugRow(
    int64_t row,
    const TensorDebugOptions& options) const {
  validateDebugRow(row);
  const auto keyCount = numKeys();
  const auto count = static_cast<int64_t>(
      std::min(static_cast<size_t>(keyCount), options.maxChildren));
  if (count == 0) {
    return fmt::format("{{...({} keys)}}", keyCount);
  }

  const auto lengths = lengths_.to(at::kCPU).contiguous();
  const auto batch = batchSize();
  const auto lengthCount = (count - 1) * batch + row + 1;
  std::vector<int64_t> cumulativeOffsets(lengthCount + 1, 0);
  const auto computeOffsets = [&](const auto* lengthData) {
    for (int64_t i = 0; i < lengthCount; ++i) {
      cumulativeOffsets[i + 1] =
          cumulativeOffsets[i] + static_cast<int64_t>(lengthData[i]);
    }
  };
  if (lengths.scalar_type() == at::kInt) {
    computeOffsets(lengths.const_data_ptr<int32_t>());
  } else {
    computeOffsets(lengths.const_data_ptr<int64_t>());
  }

  std::string result{"{"};
  for (int64_t feature = 0; feature < count; ++feature) {
    const auto index = feature * batch + row;
    const auto rowStart = cumulativeOffsets[index];
    const auto rowEnd = cumulativeOffsets[index + 1];
    A11_CHECK_GE(rowStart, 0, "KeyedJaggedTensor debug row start is negative");
    A11_CHECK_GE(
        rowEnd, rowStart, "KeyedJaggedTensor debug row range is invalid");
    A11_CHECK_LE(
        rowEnd,
        values_->batchSize(),
        "KeyedJaggedTensor debug row exceeds its values");

    if (feature > 0) {
      result += ", ";
    }
    result += formatStringForDebug(keys_.at(feature), options);
    result += ":";
    result += formatDebugRows(*values_, rowStart, rowEnd, options);
  }
  if (keyCount > count) {
    result += fmt::format("{}...({} keys)", count > 0 ? ", " : "", keyCount);
  }
  result += "}";
  return result;
}

std::vector<uint64_t> KeyedJaggedTensor::hashRows() const {
  const auto valueHashes = values_->hashRows();
  // [keys, rows]. The keys' values follow one another.
  const auto lengths = lengths_.to(at::kCPU, at::kLong).contiguous();
  const std::span lengthData{
      lengths.const_data_ptr<int64_t>(), static_cast<size_t>(lengths.numel())};
  const auto rows = batchSize();
  std::vector<uint64_t> hashes(rows, hashStringForRow(serializationTag()));
  int64_t start = 0;
  for (int64_t key = 0; key < numKeys(); ++key) {
    const auto keyHash = hashStringForRow(keys_[key]);
    for (int64_t row = 0; row < rows; ++row) {
      const auto length = lengthData[key * rows + row];
      hashes[row] = combineRowHash(
          combineRowHash(hashes[row], keyHash),
          hashRowRange(valueHashes, start, length));
      start += length;
    }
  }
  return hashes;
}

TensorPtr KeyedJaggedTensor::cat(
    std::span<const TensorPtr> tensors,
    const TensorCatOptions& options) const {
  A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
  const auto F = numKeys();
  for (const auto& t : tensors) {
    const auto* other = as<const KeyedJaggedTensor>(t.get());
    A11_CHECK_EQ(F, other->numKeys(), "cat: number of keys must match");
    for (int64_t i = 0; i < F; i++) {
      A11_CHECK(
          keys_[i] == other->keys_[i],
          "cat: key mismatch at index {}: '{}' vs '{}'",
          i,
          keys_[i],
          other->keys_[i]);
    }
  }

  if (F == 0) {
    int64_t rows = batchSize();
    for (const auto& t : tensors) {
      rows += t->batchSize();
    }
    return std::make_shared<KeyedJaggedTensor>(
        as<const KeyedJaggedShape>(shape()),
        keys_,
        at::zeros(
            {0, rows}, resolveAllocOptions(lengths_, options.tensorOptions)),
        materializeTensorWithOptions(values_, options));
  }

  // Cat lengths along batch dimension (dim 1).
  std::vector<at::Tensor> allLengths;
  allLengths.reserve(tensors.size() + 1);
  allLengths.push_back(lengths_);
  for (const auto& t : tensors) {
    allLengths.push_back(as<const KeyedJaggedTensor>(t.get())->lengths_);
  }
  auto catLengths = catWithOptions(allLengths, 1, options.tensorOptions);

  // Cat values per feature: need to interleave since values are packed
  // by feature, not by batch.
  auto catValues = catValuesPerFeature(tensors, options);

  return std::make_shared<KeyedJaggedTensor>(
      as<const KeyedJaggedShape>(shape()),
      keys_,
      std::move(catLengths),
      std::move(catValues));
}

TensorPtr KeyedJaggedTensor::slice(int64_t start, int64_t length) const {
  start = resolveSliceStart(start, length);
  const auto keyCount = numKeys();

  auto slicedLengths = lengths_.narrow(1, start, length);

  if (keyCount == 0 || length == 0) {
    return std::make_shared<KeyedJaggedTensor>(
        as<const KeyedJaggedShape>(shape()),
        keys_,
        slicedLengths,
        values_->slice(0, 0));
  }

  std::vector<int64_t> valueStarts;
  std::vector<int64_t> valueLengths;
  computeFeatureSliceRanges(lengths_, start, length, valueStarts, valueLengths);

  return std::make_shared<KeyedJaggedTensor>(
      as<const KeyedJaggedShape>(shape()),
      keys_,
      std::move(slicedLengths),
      gatherFeatureSlices(values_, valueStarts, valueLengths));
}

at::Tensor KeyedJaggedTensor::collate() const {
  A11_NYI("KeyedJaggedTensor::collate()");
}

c10::IValue KeyedJaggedTensor::toIValue() const {
  c10::List<std::string> keyList;
  keyList.reserve(keys_.size());
  for (const auto& k : keys_) {
    keyList.push_back(k);
  }
  return c10::ivalue::Tuple::create({
      serializationTag(),
      keyList,
      lengths_,
      values_->toIValue(),
  });
}

std::string KeyedJaggedTensor::toString() const {
  return fmt::format(
      "KeyedJaggedTensor(numKeys={}, batchSize={}, totalValues={}, values={})",
      numKeys(),
      batchSize(),
      values_->batchSize(),
      values_->toString());
}

int64_t KeyedJaggedTensor::estimatedMemorySize() const {
  int64_t keyBytes = 0;
  for (const auto& k : keys_) {
    keyBytes += static_cast<int64_t>(k.size());
  }
  return keyBytes + static_cast<int64_t>(lengths_.nbytes()) +
      values_->estimatedMemorySize();
}

at::Tensor KeyedJaggedTensor::normalizeLengths(
    at::Tensor lengths,
    size_t numKeys) {
  if (lengths.dim() == 1) {
    auto keyCount = static_cast<int64_t>(numKeys);
    if (keyCount == 0) {
      A11_CHECK_EQ(
          lengths.size(0),
          0,
          "1D lengths must be empty when there are no keys");
      return lengths.reshape({0, 0});
    }
    A11_CHECK_EQ(
        lengths.size(0) % keyCount,
        0,
        "1D lengths size must be divisible by number of keys");
    return lengths.reshape({keyCount, lengths.size(0) / keyCount});
  }
  return lengths;
}

at::Tensor KeyedJaggedTensor::offsetPerKey() const {
  auto valuesPerKey = lengths_.sum(1).to(at::kLong);
  auto offsets = at::zeros({numKeys() + 1}, at::kLong);
  if (numKeys() > 0) {
    offsets.slice(0, 1).copy_(valuesPerKey.cumsum(0));
  }
  return offsets;
}

TensorPtr KeyedJaggedTensor::catValuesPerFeature(
    std::span<const TensorPtr> tensors,
    const TensorCatOptions& options) const {
  const auto F = numKeys();

  // Pre-compute per-feature offset boundaries for all inputs.
  std::vector<at::Tensor> offsetsPerTensor;
  offsetsPerTensor.reserve(tensors.size() + 1);
  offsetsPerTensor.push_back(offsetPerKey());
  for (const auto& t : tensors) {
    offsetsPerTensor.push_back(
        as<const KeyedJaggedTensor>(t.get())->offsetPerKey());
  }

  auto valuesAt = [&](size_t idx) -> const TensorPtr& {
    return idx == 0
        ? values_
        : as<const KeyedJaggedTensor>(tensors[idx - 1].get())->values_;
  };

  // Collect all per-feature value slices, then do a single N-way cat.
  std::vector<TensorPtr> allSlices;
  allSlices.reserve(F * offsetsPerTensor.size());

  for (int64_t f = 0; f < F; f++) {
    for (size_t i = 0; i < offsetsPerTensor.size(); i++) {
      // offsetPerKey() always returns a contiguous CPU kLong tensor, so read
      // it in place rather than paying a select + item dispatch per entry.
      const auto* offsets = offsetsPerTensor[i].const_data_ptr<int64_t>();
      const auto featureStart = offsets[f];
      const auto featureLen = offsets[f + 1] - featureStart;
      if (featureLen > 0) {
        allSlices.push_back(valuesAt(i)->slice(featureStart, featureLen));
      }
    }
  }

  if (allSlices.empty()) {
    return materializeTensorWithOptions(values_->slice(0, 0), options);
  }
  if (allSlices.size() == 1) {
    return materializeTensorWithOptions(allSlices[0], options);
  }
  auto others = std::span<const TensorPtr>(allSlices).subspan(1);
  return allSlices[0]->cat(others, options);
}

void KeyedJaggedTensor::validate() const {
  A11_CHECK(values_, "Values must not be null");
  A11_CHECK_EQ(lengths_.dim(), 2, "Lengths tensor must be 2D [F, B]");
  A11_CHECK_EQ(
      lengths_.size(0), numKeys(), "Lengths dim 0 must match number of keys");
  A11_CHECK(
      lengths_.scalar_type() == at::kInt || lengths_.scalar_type() == at::kLong,
      "Lengths tensor must be int32 or int64");
  auto totalValues = lengths_.sum().item<int64_t>();
  A11_CHECK_EQ(
      totalValues,
      values_->batchSize(),
      "Total lengths must equal values batch size");
}

c10::List<int64_t> lengthPerKeyAsList(const KeyedJaggedTensor& tensor) {
  // lengths may be on any device: the torchbind constructor takes them from
  // Python unrestricted. The read below goes through a host pointer, so the
  // [num_keys] reduction is moved to CPU; both calls are no-ops for lengths
  // that are already on CPU.
  const auto lengthPerKey = tensor.lengthPerKey().to(at::kCPU).contiguous();
  const auto* data = lengthPerKey.const_data_ptr<int64_t>();
  c10::List<int64_t> result;
  result.reserve(lengthPerKey.size(0));
  for (int64_t i = 0; i < lengthPerKey.size(0); ++i) {
    result.push_back(data[i]);
  }
  return result;
}

} // namespace facebook::a11
