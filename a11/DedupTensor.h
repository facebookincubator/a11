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
#include <span>
#include <vector>

#include <ATen/ATen.h>
#include <folly/container/F14Map.h>

#include "a11/Casts.h"
#include "a11/Exceptions.h"
#include "a11/TensorAllocation.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// Deduplicated tensor wrapper holding a TensorBase for unique values and a 1D
// int64 indices tensor. indices[i] is the position of batch row i in the
// values tensor. Multiple rows can reference the same value entry.
class DedupTensor : public TensorBase {
 public:
  DedupTensor(DedupShapePtr shape, TensorPtr values, at::Tensor indices)
      : TensorBase(shape),
        values_(std::move(values)),
        indices_(std::move(indices)) {
    validate();
  }

  DedupTensor(TensorPtr values, at::Tensor indices)
      : TensorBase(DEDUP(values->shape())),
        values_(std::move(values)),
        indices_(std::move(indices)) {
    validate();
  }

  int64_t batchSize() const override {
    return indices_.size(0);
  }

  const TensorPtr& values() const {
    return values_;
  }

  const at::Tensor& indices() const {
    return indices_;
  }

  // Bring in the convenience cat(const TensorPtr&) from TensorBase —
  // without this, the cat(span) override below hides all base overloads.
  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override {
    A11_CHECK(!tensors.empty(), "cat requires at least one tensor");

    // Deduplicate input values_ by pointer identity.  When the inputs are
    // slices of the same source DedupTensor (e.g. produced by per-row
    // tensor->slice(i, 1) followed by cat in a loop), they all share the
    // same values_ TensorPtr; without dedup, cat would copy the full
    // values_ tensor once per input — O(N) per cat, O(N^2) for the loop.
    folly::F14FastMap<const TensorBase*, int64_t> valueToShift;
    std::vector<TensorPtr> uniqueValues;
    std::vector<at::Tensor> shiftedIndices;
    uniqueValues.reserve(tensors.size() + 1);
    shiftedIndices.reserve(tensors.size() + 1);
    int64_t nextShift = 0;

    auto addInput = [&](const TensorPtr& v, const at::Tensor& idx) {
      const auto* key = v.get();
      auto it = valueToShift.find(key);
      int64_t shift{};
      if (it == valueToShift.end()) {
        shift = nextShift;
        valueToShift.emplace(key, shift);
        uniqueValues.push_back(v);
        nextShift += v->batchSize();
      } else {
        shift = it->second;
      }
      if (shift == 0) {
        shiftedIndices.push_back(idx);
      } else {
        shiftedIndices.push_back(idx + shift);
      }
    };

    addInput(values_, indices_);
    for (const auto& t : tensors) {
      const auto* other = as<const DedupTensor>(t.get());
      addInput(other->values(), other->indices());
    }

    TensorPtr catValues = uniqueValues[0];
    if (uniqueValues.size() > 1) {
      catValues = uniqueValues[0]->cat(
          std::span<const TensorPtr>(uniqueValues).subspan(1), options);
    } else {
      catValues = materializeTensorWithOptions(catValues, options);
    }
    auto catIndices = catWithOptions(shiftedIndices, 0, options.tensorOptions);

    return std::make_shared<DedupTensor>(
        as<const DedupShape>(shape()),
        std::move(catValues),
        std::move(catIndices));
  }

  TensorPtr slice(int64_t start, int64_t length) const override {
    start = resolveSliceStart(start, length);
    return std::make_shared<DedupTensor>(
        as<const DedupShape>(shape()),
        values_,
        indices_.narrow(0, start, length));
  }

  at::Tensor collate() const override {
    A11_NYI("DedupTensor::collate()");
  }

  std::string_view serializationTag() const override {
    return kDedupTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override {
    validateDebugRow(row);
    const auto index = indices_[row].item<int64_t>();
    A11_CHECK_GE(index, 0, "DedupTensor index must be nonnegative");
    A11_CHECK_LT(index, values_->batchSize(), "DedupTensor index out of range");
    return fmt::format(
        "dedup(idx={}, {})",
        index,
        formatNestedDebugRow(*values_, index, options));
  }

  std::vector<uint64_t> hashRows() const override {
    const auto valueHashes = values_->hashRows();
    const auto indices = indices_.cpu().contiguous();
    const auto* indexData = indices.const_data_ptr<int64_t>();
    const auto tagHash = hashStringForRow(serializationTag());
    std::vector<uint64_t> hashes;
    hashes.reserve(batchSize());
    for (int64_t row = 0; row < batchSize(); ++row) {
      const auto index = indexData[row];
      A11_CHECK_GE(index, 0, "DedupTensor index must be nonnegative");
      A11_CHECK_LT(
          index, values_->batchSize(), "DedupTensor index out of range");
      hashes.push_back(combineRowHash(tagHash, valueHashes[index]));
    }
    return hashes;
  }

  c10::IValue toIValue() const override {
    return c10::ivalue::Tuple::create({
        serializationTag(),
        values_->toIValue(),
        indices_,
    });
  }

  std::string toString() const override {
    return fmt::format(
        "DedupTensor(batchSize={}, numUnique={}, values={})",
        batchSize(),
        values_->batchSize(),
        values_->toString());
  }

  int64_t estimatedMemorySize() const override {
    return values_->estimatedMemorySize() +
        static_cast<int64_t>(indices_.nbytes());
  }

 private:
  void validate() const {
    A11_CHECK(values_, "Values must not be null");
    A11_CHECK(indices_.dim() == 1, "Indices tensor must be 1D");
    A11_CHECK(
        indices_.scalar_type() == at::kLong, "Indices tensor must be int64");
  }

  TensorPtr values_;
  at::Tensor indices_;
};

} // namespace facebook::a11
