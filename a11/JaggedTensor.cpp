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

#include "a11/JaggedTensor.h"

#include <algorithm>
#include <limits>
#include <numeric>

#include <fmt/format.h>

#include "a11/Cat.h"
#include "a11/DenseTensor.h"
#include "a11/FeatureSliceGather.h"
#include "a11/TensorAllocation.h"

namespace facebook::a11 {
namespace {

// Writes the trailing element of a 1D lengths tensor: lengths[N-1] =
// totalValues - offsets[N-1].  Direct pointer write -- no ATen dispatch and
// no scalar tensor allocation.
void writeLastLength1D(
    const at::Tensor& offsets,
    at::Tensor& lengths,
    int64_t totalValues) {
  auto N = offsets.size(0);
  auto dt = offsets.scalar_type();
  A11_CHECK(
      dt == at::kInt || dt == at::kLong,
      "offsets dtype must be int32 or int64, got {}",
      fmt::underlying(dt));
  if (dt == at::kInt) {
    auto* off = offsets.data_ptr<int32_t>();
    auto* len = lengths.data_ptr<int32_t>();
    len[N - 1] = static_cast<int32_t>(totalValues - off[N - 1]);
  } else {
    auto* off = offsets.data_ptr<int64_t>();
    auto* len = lengths.data_ptr<int64_t>();
    len[N - 1] = static_cast<int64_t>(totalValues - off[N - 1]);
  }
}

int64_t validateSlicesAndComputeTotalLen(
    const std::vector<at::Tensor>& rawTensors,
    int64_t batchDim,
    int64_t numFeat,
    const std::vector<std::vector<int64_t>>& startsVec,
    const std::vector<std::vector<int64_t>>& lensVec) {
  // Keep tensorSizes scoped to this validation helper so its storage is
  // released before the copy/concat path allocates output values.
  std::vector<int64_t> tensorSizes(rawTensors.size());
  for (size_t t = 0; t < rawTensors.size(); t++) {
    tensorSizes[t] = rawTensors[t].size(batchDim);
  }

  int64_t totalLen = 0;
  for (int64_t f = 0; f < numFeat; f++) {
    for (size_t t = 0; t < rawTensors.size(); t++) {
      int64_t start = startsVec[t][f];
      int64_t len = lensVec[t][f];
      A11_CHECK(
          start >= 0 && len >= 0 && start <= tensorSizes[t] &&
              len <= tensorSizes[t] - start,
          "catMany: invalid slice for feature {} tensor {}: "
          "start={}, len={}, size={}",
          f,
          t,
          start,
          len,
          tensorSizes[t]);
      A11_CHECK(
          totalLen <= std::numeric_limits<int64_t>::max() - len,
          "catMany: totalLen overflow at feature {} tensor {}",
          f,
          t);
      totalLen += len;
    }
  }
  return totalLen;
}

bool hasMatchingNonBatchShape(
    std::span<const at::Tensor> tensors,
    int64_t batchDim) {
  if (tensors.size() <= 1) {
    return true;
  }
  const auto firstDim = tensors[0].dim();
  const auto firstSizes = tensors[0].sizes();
  for (size_t t = 1; t < tensors.size(); ++t) {
    if (tensors[t].dim() != firstDim) {
      return false;
    }
    for (int64_t d = 0; d < firstDim; ++d) {
      if (d != batchDim && tensors[t].size(d) != firstSizes[d]) {
        return false;
      }
    }
  }
  return true;
}

} // namespace

TensorPtr JaggedTensor::slice(int64_t start, int64_t length) const {
  start = resolveSliceStart(start, length);

  if (boundaries_.dim() == 1) {
    if (length == 0) {
      return std::make_shared<JaggedTensor>(
          as<const JaggedShape>(shape()),
          values_->slice(0, 0),
          at::empty({0}, boundaries_.options()),
          repr_);
    }
    if (repr_ == JaggedRepr::Lengths) {
      auto slicedLengths = boundaries_.narrow(0, start, length);
      const int64_t valueStart = start == 0
          ? 0
          : boundaries_.narrow(0, 0, start).sum().item<int64_t>();
      const int64_t valueLength = slicedLengths.sum().item<int64_t>();
      return std::make_shared<JaggedTensor>(
          as<const JaggedShape>(shape()),
          values_->slice(valueStart, valueLength),
          std::move(slicedLengths),
          repr_);
    }
    auto totalValues = values_->batchSize();
    auto end = start + length;
    int64_t valStart = boundaries_[start].item<int64_t>();
    int64_t valEnd =
        (end < batchSize()) ? boundaries_[end].item<int64_t>() : totalValues;
    int64_t valLength = valEnd - valStart;
    auto slicedOffsets = boundaries_.slice(0, start, end) - valStart;
    auto slicedValues = (valLength == 0) ? values_->slice(0, 0)
                                         : values_->slice(valStart, valLength);
    return std::make_shared<JaggedTensor>(
        as<const JaggedShape>(shape()),
        std::move(slicedValues),
        std::move(slicedOffsets),
        repr_);
  }

  // 2D multi-feature path.
  const auto numFeat = numFeatures();
  if (length == 0) {
    return std::make_shared<JaggedTensor>(
        as<const JaggedShape>(shape()),
        values_->slice(0, 0),
        at::zeros({numFeat, 0}, boundaries_.options()),
        repr_);
  }
  if (numFeat == 0) {
    return std::make_shared<JaggedTensor>(
        as<const JaggedShape>(shape()),
        values_->slice(0, 0),
        boundaries_.narrow(1, start, length),
        repr_);
  }

  const auto boundaries = offsets2D();
  const auto batch = batchSize();
  const auto end = start + length;
  const auto totalValues = values_->batchSize();

  std::vector<int64_t> startsVec(numFeat);
  std::vector<int64_t> lensVec(numFeat);
  at::Tensor newBoundaries;

  if (repr_ == JaggedRepr::Offsets) {
    const auto featValStarts = boundaries.select(1, start);
    const auto featValEnds = (end < batch)
        ? boundaries.select(1, end)
        : featureEndOffsets(boundaries, totalValues);
    const auto featValLens = featValEnds - featValStarts;

    auto runningOffsets = at::zeros({numFeat}, boundaries_.options());
    if (numFeat > 1) {
      runningOffsets.slice(0, 1).copy_(
          featValLens.slice(0, 0, numFeat - 1).cumsum(0));
    }
    newBoundaries = boundaries.narrow(1, start, length) -
        featValStarts.unsqueeze(1) + runningOffsets.unsqueeze(1);

    // Per-feature starts and lengths, copied to the host at once.
    const auto rangesCpu = at::stack({featValStarts, featValLens})
                               .to(at::kCPU, at::kLong)
                               .contiguous();
    const auto* startsPtr = rangesCpu.const_data_ptr<int64_t>();
    const auto* lensPtr = startsPtr + numFeat;
    startsVec.assign(startsPtr, startsPtr + numFeat);
    lensVec.assign(lensPtr, lensPtr + numFeat);
  } else {
    newBoundaries = boundaries.narrow(1, start, length);
    computeFeatureSliceRanges(boundaries, start, length, startsVec, lensVec);
  }

  auto slicedValues = gatherFeatureSlices(values_, startsVec, lensVec);
  return std::make_shared<JaggedTensor>(
      as<const JaggedShape>(shape()),
      std::move(slicedValues),
      std::move(newBoundaries),
      repr_);
}

std::string JaggedTensor::debugRow(
    int64_t row,
    const TensorDebugOptions& options) const {
  validateDebugRow(row);
  const auto featureCount = numFeatures();
  const auto count = static_cast<int64_t>(
      std::min(static_cast<size_t>(featureCount), options.maxChildren));
  if (count == 0) {
    return featureCount == 0 ? "[]"
                             : fmt::format("[...({} features)]", featureCount);
  }

  const auto boundaries = boundaries_.to(at::kCPU).contiguous();
  const auto batch = batchSize();
  std::vector<std::pair<int64_t, int64_t>> ranges;
  ranges.reserve(count);
  const auto computeRanges = [&](const auto* boundaryData) {
    if (repr_ == JaggedRepr::Offsets) {
      for (int64_t feature = 0; feature < count; ++feature) {
        const auto index = feature * batch + row;
        const auto start = static_cast<int64_t>(boundaryData[index]);
        int64_t end;
        if (row + 1 < batch) {
          end = static_cast<int64_t>(boundaryData[index + 1]);
        } else if (feature + 1 < featureCount) {
          end = static_cast<int64_t>(boundaryData[(feature + 1) * batch]);
        } else {
          end = values_->batchSize();
        }
        ranges.emplace_back(start, end);
      }
      return;
    }

    const auto boundaryCount = (count - 1) * batch + row + 1;
    std::vector<int64_t> cumulativeOffsets(boundaryCount + 1, 0);
    for (int64_t i = 0; i < boundaryCount; ++i) {
      cumulativeOffsets[i + 1] =
          cumulativeOffsets[i] + static_cast<int64_t>(boundaryData[i]);
    }
    for (int64_t feature = 0; feature < count; ++feature) {
      const auto index = feature * batch + row;
      ranges.emplace_back(
          cumulativeOffsets[index], cumulativeOffsets[index + 1]);
    }
  };
  if (boundaries.scalar_type() == at::kInt) {
    computeRanges(boundaries.const_data_ptr<int32_t>());
  } else {
    computeRanges(boundaries.const_data_ptr<int64_t>());
  }

  const auto formatRange = [&](const auto& range) {
    const auto [start, end] = range;
    A11_CHECK_GE(start, 0, "JaggedTensor debug row start is negative");
    A11_CHECK_GE(end, start, "JaggedTensor debug row range is invalid");
    A11_CHECK_LE(
        end, values_->batchSize(), "JaggedTensor debug row exceeds its values");
    return formatDebugRows(*values_, start, end, options);
  };

  if (featureCount == 1) {
    return formatRange(ranges.at(0));
  }

  std::string result{"["};
  for (int64_t feature = 0; feature < count; ++feature) {
    if (feature > 0) {
      result += ", ";
    }
    result += formatRange(ranges.at(feature));
  }
  if (featureCount > count) {
    result +=
        fmt::format("{}...({} features)", count > 0 ? ", " : "", featureCount);
  }
  result += "]";
  return result;
}

std::vector<uint64_t> JaggedTensor::hashRows() const {
  const auto valueHashes = values_->hashRows();
  // Feature-major, like the boundaries.
  const auto lengths =
      offsets_to_lengths().to(at::kCPU, at::kLong).contiguous();
  const std::span lengthData{
      lengths.const_data_ptr<int64_t>(), static_cast<size_t>(lengths.numel())};
  std::vector<int64_t> starts(lengthData.size());
  if (repr_ == JaggedRepr::Offsets) {
    const auto offsets = boundaries_.to(at::kCPU, at::kLong).contiguous();
    std::copy_n(
        offsets.const_data_ptr<int64_t>(), starts.size(), starts.begin());
  } else {
    // The features' values follow one another.
    std::exclusive_scan(
        lengthData.begin(), lengthData.end(), starts.begin(), int64_t{0});
  }

  const auto rows = batchSize();
  std::vector<uint64_t> hashes(rows, hashStringForRow(serializationTag()));
  for (int64_t feature = 0; feature < numFeatures(); ++feature) {
    for (int64_t row = 0; row < rows; ++row) {
      const auto slot = feature * rows + row;
      hashes[row] = combineRowHash(
          hashes[row],
          hashRowRange(valueHashes, starts.at(slot), lengthData[slot]));
    }
  }
  return hashes;
}

at::Tensor JaggedTensor::offsets_to_lengths(
    const std::optional<at::TensorOptions>& allocOptions) const {
  if (repr_ == JaggedRepr::Lengths) {
    // The producer already wrote lengths: no arithmetic, and no allocation
    // unless the caller asked for a specific placement.  This is the whole
    // point of letting a column declare its BoundaryRepr.
    return materializeTensorWithOptions(boundaries_, allocOptions);
  }
  auto lengths = at::empty(
      boundaries_.sizes(), resolveAllocOptions(boundaries_, allocOptions));
  int64_t total = values_->batchSize();

  if (boundaries_.dim() == 1) {
    auto N = boundaries_.size(0);
    if (N == 0) {
      return lengths;
    }
    if (N > 1) {
      auto bulk = lengths.narrow(0, 0, N - 1);
      at::diff_out(bulk, boundaries_);
    }
    writeLastLength1D(boundaries_, lengths, total);
    return lengths;
  }

  // 2D {F, B}.
  auto B = boundaries_.size(1);
  if (B == 0) {
    return lengths;
  }
  if (B > 1) {
    auto bulk = lengths.narrow(1, 0, B - 1);
    at::diff_out(bulk, boundaries_, /*n=*/1, /*dim=*/1);
  }
  auto ends = featureEndOffsets(boundaries_, total);
  auto lastCol = lengths.select(1, B - 1);
  auto offsLast = boundaries_.select(1, B - 1);
  at::sub_out(lastCol, ends, offsLast);
  return lengths;
}

TensorPtr JaggedTensor::catMany(
    const JaggedTensor& first,
    std::span<const TensorPtr> rest,
    const TensorCatOptions& options) {
  const auto numFeat = first.numFeatures();
  const auto N = rest.size() + 1;

  std::vector<const JaggedTensor*> all;
  all.reserve(N);
  all.push_back(&first);
  for (const auto& t : rest) {
    const auto* s = as<const JaggedTensor>(t.get());
    A11_CHECK(
        s->repr() == first.repr(),
        "catMany: all inputs must have the same boundary representation");
    A11_CHECK_EQ(
        numFeat,
        s->numFeatures(),
        "catMany: all tensors must have the same number of features");
    all.push_back(s);
  }

  // Per-tensor feature starts and lengths in int64, plus new boundaries.
  std::vector<std::vector<int64_t>> startsVec(N), lensVec(N);
  std::vector<at::Tensor> boundaryParts;
  boundaryParts.reserve(N);

  if (first.repr() == JaggedRepr::Offsets) {
    std::vector<at::Tensor> startsTensor(N), lensTensor(N);
    for (size_t t = 0; t < N; ++t) {
      const auto boundaries = all[t]->offsets2D();
      const auto batch = all[t]->batchSize();
      const auto total = all[t]->values_->batchSize();
      startsTensor[t] = batch > 0 ? boundaries.select(1, 0).contiguous()
                                  : at::zeros({numFeat}, boundaries.options());
      lensTensor[t] =
          (featureEndOffsets(boundaries, total) - startsTensor[t]).contiguous();

      const auto startsCpu =
          startsTensor[t].to(at::kCPU, at::kLong).contiguous();
      const auto lensCpu = lensTensor[t].to(at::kCPU, at::kLong).contiguous();
      const auto* startsPtr = startsCpu.const_data_ptr<int64_t>();
      const auto* lensPtr = lensCpu.const_data_ptr<int64_t>();
      startsVec[t].assign(startsPtr, startsPtr + numFeat);
      lensVec[t].assign(lensPtr, lensPtr + numFeat);
    }

    // Combined per-feature lengths and running offsets (exclusive prefix sum).
    auto combinedLens = at::zeros({numFeat}, first.boundaries_.options());
    for (size_t t = 0; t < N; ++t) {
      combinedLens += lensTensor[t];
    }
    auto runningOffsets = at::zeros({numFeat}, first.boundaries_.options());
    if (numFeat > 1) {
      runningOffsets.slice(0, 1).copy_(
          combinedLens.slice(0, 0, numFeat - 1).cumsum(0));
    }

    auto prefixLens = at::zeros({numFeat}, first.boundaries_.options());
    for (size_t t = 0; t < N; ++t) {
      if (all[t]->batchSize() > 0) {
        boundaryParts.push_back(
            all[t]->offsets2D() - startsTensor[t].unsqueeze(1) +
            (runningOffsets + prefixLens).unsqueeze(1));
      }
      prefixLens += lensTensor[t];
    }
  } else {
    for (size_t t = 0; t < N; ++t) {
      const auto boundaries = all[t]->offsets2D();
      const auto batch = all[t]->batchSize();
      if (batch > 0) {
        boundaryParts.push_back(boundaries);
      }
      computeFeatureSliceRanges(boundaries, 0, batch, startsVec[t], lensVec[t]);
    }
  }

  // fastCatWithOptions() trusts its inputs to share one dtype (its CPU path
  // copies raw bytes), so every part must already be in the output dtype.
  const auto boundaryDtype = first.boundaries_.scalar_type();
  for (auto& part : boundaryParts) {
    if (part.scalar_type() != boundaryDtype) {
      part = part.to(boundaryDtype);
    }
  }
  auto newBoundaries = boundaryParts.empty()
      ? at::zeros(
            {numFeat, 0},
            resolveAllocOptions(first.boundaries_, options.tensorOptions))
      : fastCatWithOptions(boundaryParts, 1, options.tensorOptions);

  // Concatenate values: use the raw DenseTensor fast path for plain
  // DenseTensors with matching non-batch shape (excluding subclasses like
  // StartEndOffsetTensor whose cat() shifts offsets, and mismatched shapes
  // where DenseTensor::cat() handles padding or validation).
  bool allDenseNoMask = true;
  for (size_t t = 0; t < N; ++t) {
    if (!is<DenseTensor>(all[t]->values_.get()) ||
        all[t]->values_->serializationTag() != kDenseTag) {
      allDenseNoMask = false;
      break;
    }
  }

  uint32_t batchDim = 0;
  std::vector<at::Tensor> rawTensors;
  if (allDenseNoMask) {
    batchDim = as<const DenseBaseShape>(first.values_->shape().get())
                   ->batchDimension();
    rawTensors.reserve(N);
    for (size_t t = 0; t < N; ++t) {
      const auto* dense = as<const DenseTensor>(all[t]->values_.get());
      A11_CHECK_EQ(
          batchDim,
          as<const DenseBaseShape>(dense->shape().get())->batchDimension(),
          "catMany: all value tensors must have the same batch dimension");
      rawTensors.push_back(dense->tensor());
    }
    if (!hasMatchingNonBatchShape(rawTensors, static_cast<int64_t>(batchDim))) {
      allDenseNoMask = false;
    }
  }

  TensorPtr catValues;
  if (allDenseNoMask) {
    // rawTensors holds one entry per input (N == rest.size() + 1 >= 1), so it
    // is never empty. Assert the invariant so later rawTensors[0] accesses are
    // provably in bounds.
    A11_CHECK(
        !rawTensors.empty(), "catMany: expected at least one value tensor");

    // Validate all slice bounds before any allocation or copy. This covers both
    // the memcpy and narrow()+fastCat paths.
    int64_t totalLen = validateSlicesAndComputeTotalLen(
        rawTensors, batchDim, numFeat, startsVec, lensVec);

    if (totalLen > 0 && batchDim == 0 &&
        canGatherContiguousCpuDenseSlices(rawTensors)) {
      catValues = std::make_shared<DenseTensor>(
          gatherContiguousCpuDenseSlices(
              rawTensors,
              numFeat,
              totalLen,
              startsVec,
              lensVec,
              options.tensorOptions),
          batchDim);
    } else {
      std::vector<at::Tensor> rawSlices;
      rawSlices.reserve(N * numFeat);
      for (int64_t f = 0; f < numFeat; f++) {
        for (size_t t = 0; t < N; t++) {
          int64_t len = lensVec[t][f];
          if (len > 0) {
            rawSlices.push_back(
                rawTensors[t].narrow(batchDim, startsVec[t][f], len));
          }
        }
      }
      if (rawSlices.empty()) {
        catValues =
            materializeTensorWithOptions(first.values_->slice(0, 0), options);
      } else {
        catValues = std::make_shared<DenseTensor>(
            fastCatWithOptions(rawSlices, batchDim, options.tensorOptions),
            batchDim);
      }
    }
  } else {
    // Single flat N-way cat over all non-empty (feature, tensor) slices.
    std::vector<TensorPtr> allSlices;
    allSlices.reserve(N * numFeat);
    for (int64_t f = 0; f < numFeat; ++f) {
      for (size_t t = 0; t < N; ++t) {
        const int64_t len = lensVec[t][f];
        if (len > 0) {
          allSlices.push_back(all[t]->values_->slice(startsVec[t][f], len));
        }
      }
    }
    if (allSlices.empty()) {
      catValues =
          materializeTensorWithOptions(first.values_->slice(0, 0), options);
    } else if (allSlices.size() == 1) {
      catValues = materializeTensorWithOptions(allSlices[0], options);
    } else {
      catValues = allSlices[0]->cat(
          std::span<const TensorPtr>(allSlices).subspan(1), options);
    }
  }

  return std::make_shared<JaggedTensor>(
      as<const JaggedShape>(first.shape()),
      std::move(catValues),
      std::move(newBoundaries),
      first.repr());
}

} // namespace facebook::a11
