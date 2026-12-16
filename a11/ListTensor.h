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

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "a11/Casts.h"
#include "a11/Exceptions.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// Ordered structural collection of TensorPtr elements. Each element can be any
// A11 tensor type (dense, jagged, nested list, dict). The outer logical row
// batch need not equal a child's batchSize(): structural children may describe
// lengths or flattened event payloads rather than the enclosing rows.
class ListTensor : public TensorBase {
 public:
  ListTensor(
      ListShapePtr shape,
      std::vector<TensorPtr> elements,
      std::optional<int64_t> batchSize = std::nullopt)
      : TensorBase(shape),
        batchSize_(batchSize ? *batchSize : inferBatchSize(elements)),
        elements_(std::move(elements)) {
    validate(shape);
  }

  explicit ListTensor(
      std::vector<TensorPtr> elements,
      std::optional<int64_t> batchSize = std::nullopt)
      : TensorBase(inferShape(elements)),
        batchSize_(batchSize ? *batchSize : inferBatchSize(elements)),
        elements_(std::move(elements)) {
    validate(as<const ListShape>(shape()));
  }

  int64_t batchSize() const override {
    return batchSize_;
  }

  uint32_t size() const {
    return static_cast<uint32_t>(elements_.size());
  }

  const TensorPtr& at(uint32_t index) const {
    A11_CHECK_LT(index, elements_.size(), "ListTensor index out of range");
    return elements_[index];
  }

  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override {
    A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
    int64_t totalBatchSize = batchSize_;
    for (const auto& t : tensors) {
      const auto* list = as<const ListTensor>(t.get());
      A11_CHECK_EQ(
          size(),
          list->size(),
          "cat: all ListTensors must have the same number of elements");
      totalBatchSize += list->batchSize();
    }
    std::vector<TensorPtr> catElements;
    catElements.reserve(elements_.size());
    for (uint32_t i = 0; i < elements_.size(); ++i) {
      std::vector<TensorPtr> perPosTensors;
      perPosTensors.reserve(tensors.size() + 1);
      perPosTensors.push_back(elements_[i]);
      for (const auto& t : tensors) {
        perPosTensors.push_back(as<const ListTensor>(t.get())->at(i));
      }
      catElements.push_back(
          perPosTensors[0]->cat(std::span(perPosTensors).subspan(1), options));
    }
    return std::make_shared<ListTensor>(
        as<const ListShape>(shape()), std::move(catElements), totalBatchSize);
  }

  TensorPtr slice(int64_t start, int64_t length) const override {
    start = resolveSliceStart(start, length);
    std::vector<TensorPtr> slicedElements;
    slicedElements.reserve(elements_.size());
    for (const auto& element : elements_) {
      slicedElements.push_back(element->slice(start, length));
    }
    return std::make_shared<ListTensor>(
        as<const ListShape>(shape()), std::move(slicedElements), length);
  }

  at::Tensor collate() const override {
    A11_NYI("ListTensor::collate()");
  }

  std::string_view serializationTag() const override {
    return kListTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override {
    validateDebugRow(row);
    std::string result{"["};
    const auto count = std::min(elements_.size(), options.maxChildren);
    for (size_t i = 0; i < count; ++i) {
      if (i > 0) {
        result += ", ";
      }
      const auto& child = elements_.at(i);
      result += row < child->batchSize()
          ? formatNestedDebugRow(*child, row, options)
          : "N/A";
    }
    if (elements_.size() > count) {
      result += fmt::format(
          "{}...({} items)", count > 0 ? ", " : "", elements_.size());
    }
    result += "]";
    return result;
  }

  std::vector<uint64_t> hashRows() const override {
    std::vector<uint64_t> hashes(
        batchSize_, hashStringForRow(serializationTag()));
    for (uint32_t i = 0; i < elements_.size(); ++i) {
      // An element without one row per list row, like a flattened event
      // payload, has no rows to hash.
      A11_CHECK_EQ(
          elements_[i]->batchSize(),
          batchSize_,
          "LIST element {} does not have a row per list row",
          i);
      const auto elementHashes = elements_[i]->hashRows();
      for (int64_t row = 0; row < batchSize_; ++row) {
        hashes[row] = combineRowHash(hashes[row], elementHashes[row]);
      }
    }
    return hashes;
  }

  c10::IValue toIValue() const override {
    c10::impl::GenericList childIValues(c10::AnyType::get());
    childIValues.reserve(elements_.size());
    for (const auto& element : elements_) {
      childIValues.push_back(element->toIValue());
    }
    return c10::ivalue::Tuple::create({
        std::string(serializationTag()),
        batchSize_,
        c10::IValue(childIValues),
    });
  }

  int64_t estimatedMemorySize() const override {
    int64_t total =
        static_cast<int64_t>(elements_.capacity() * sizeof(TensorPtr));
    for (const auto& element : elements_) {
      total += element->estimatedMemorySize();
    }
    return total;
  }

  std::string toString() const override {
    std::string result = fmt::format("ListTensor(batchSize={}, [", batchSize());
    for (uint32_t i = 0; i < elements_.size(); ++i) {
      if (i > 0) {
        result += ", ";
      }
      result += elements_[i]->toString();
    }
    result += "])";
    return result;
  }

 private:
  static int64_t inferBatchSize(const std::vector<TensorPtr>& elements) {
    if (elements.empty()) {
      return 0;
    }
    A11_CHECK(elements[0], "ListTensor element must not be null");
    return elements[0]->batchSize();
  }

  static ListShapePtr inferShape(const std::vector<TensorPtr>& elements) {
    std::vector<TensorShapePtr> childShapes;
    childShapes.reserve(elements.size());
    for (const auto& element : elements) {
      A11_CHECK(element, "ListTensor element must not be null");
      childShapes.push_back(element->shape());
    }
    return std::make_shared<ListShape>(std::move(childShapes));
  }

  void validate(const ListShapePtr& listShape) const {
    A11_CHECK_GE(batchSize_, 0, "ListTensor batch size must be nonnegative");
    A11_CHECK_EQ(
        elements_.size(),
        listShape->size(),
        "Number of elements does not match ListShape size");
    for (uint32_t i = 0; i < elements_.size(); ++i) {
      A11_CHECK(elements_[i], "ListTensor element must not be null");
      A11_CHECK(
          elements_[i]->shape()->equals(*listShape->childAt(i)),
          "Element shape does not match ListShape child at position {}",
          i);
    }
  }

  int64_t batchSize_;
  std::vector<TensorPtr> elements_;
};

using ListTensorPtr = std::shared_ptr<const ListTensor>;

} // namespace facebook::a11
