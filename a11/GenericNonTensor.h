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
#include <utility>
#include <vector>

#include <ATen/core/ivalue.h>

#include "a11/Exceptions.h"
#include "a11/GenericNonTensorCat.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// Holds opaque c10::IValue payloads for non-tensor data (e.g. strings, dicts,
// tuples). Values always concatenate row-major. Schema-derived producers may
// retain one concrete element type so empty and all-null batches preserve the
// exact Torch type through cat, slice, serialization, and legacy unwrap.
// Producers are responsible for ensuring values match that type; construction
// intentionally avoids walking values because slice and cat reconstruct typed
// batches whose values have already crossed a trusted boundary.
class GenericNonTensor : public TensorBase {
 public:
  explicit GenericNonTensor(
      std::vector<c10::IValue> values,
      c10::TypePtr elementType = nullptr)
      : TensorBase(GENERIC_NON_TENSOR()),
        values_(std::move(values)),
        elementType_(normalizeElementType(std::move(elementType))) {}

  const c10::TypePtr& elementType() const {
    return elementType_;
  }

  int64_t batchSize() const override {
    return static_cast<int64_t>(values_.size());
  }

  const std::vector<c10::IValue>& values() const {
    return values_;
  }

  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override {
    return detail::catGenericNonTensor(*this, tensors, options);
  }

  TensorPtr slice(int64_t start, int64_t length) const override {
    start = resolveSliceStart(start, length);
    return std::make_shared<GenericNonTensor>(
        std::vector<c10::IValue>(
            values_.begin() + start, values_.begin() + start + length),
        elementType_);
  }

  at::Tensor collate() const override {
    A11_FAIL(
        "GenericNonTensor holds arbitrary IValues and cannot be collated "
        "into a dense at::Tensor");
  }

  std::string_view serializationTag() const override {
    return kGenericNonTensorTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override {
    validateDebugRow(row);
    return formatIValueForDebug(values_.at(row), options);
  }

  std::vector<uint64_t> hashRows() const override {
    const auto tagHash = hashStringForRow(serializationTag());
    std::vector<uint64_t> hashes;
    hashes.reserve(values_.size());
    for (const auto& value : values_) {
      hashes.push_back(combineRowHash(tagHash, hashIValueForRow(value)));
    }
    return hashes;
  }

  c10::IValue toIValue() const override {
    c10::impl::GenericList list(
        elementType_ == nullptr ? c10::AnyType::get() : elementType_);
    list.reserve(values_.size());
    for (const auto& value : values_) {
      list.push_back(value);
    }
    return c10::ivalue::Tuple::create(
        {std::string(serializationTag()), c10::IValue(list)});
  }

  int64_t estimatedMemorySize() const override {
    return static_cast<int64_t>(values_.capacity() * sizeof(c10::IValue));
  }

  std::string toString() const override {
    return fmt::format("GenericNonTensor(batchSize={})", batchSize());
  }

 private:
  static c10::TypePtr normalizeElementType(c10::TypePtr elementType) {
    if (elementType != nullptr &&
        elementType->kind() == c10::TypeKind::AnyType) {
      return nullptr;
    }
    return elementType;
  }

  std::vector<c10::IValue> values_;
  c10::TypePtr elementType_;
};

using GenericNonTensorPtr = std::shared_ptr<const GenericNonTensor>;

} // namespace facebook::a11
