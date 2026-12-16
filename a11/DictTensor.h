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
#include <typeinfo>
#include <utility>
#include <vector>

#include <folly/container/F14Map.h>

#include "a11/Casts.h"
#include "a11/Exceptions.h"
#include "a11/KeyedTensorBase.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// Dict tensor wrapper holding an ordered collection of (key, TensorPtr)
// entries. Each key is a TKey identifier and each value is a polymorphic
// TensorPtr (dense, jagged, or nested dict). Entries are positional; the key
// at position i must match the DictShape's key at position i.
//
// Inherits TensorBase for tensor operations (cat, slice, etc.) and
// KeyedTensorBase<TKey> for keyed access (numKeys, keyAt, get, valueAt).
template <typename TKey>
class DictTensor : public TensorBase, public KeyedTensorBase<TKey> {
  static_assert(
      std::is_same_v<TKey, int64_t> || std::is_same_v<TKey, std::string>,
      "DictTensor only supports int64_t and std::string key types");

 public:
  using TShape = DictShape<TKey>;
  using TShapePtr = std::shared_ptr<const TShape>;
  using TEntry = std::pair<TKey, TensorPtr>;

  DictTensor(
      TShapePtr shape,
      std::vector<TEntry> entries,
      std::optional<int64_t> batchSize = std::nullopt)
      : TensorBase(shape),
        batchSize_(batchSize ? *batchSize : inferBatchSize(entries)),
        entries_(std::move(entries)),
        index_(buildIndex(entries_)) {
    validate(shape);
  }

  explicit DictTensor(
      std::vector<TEntry> entries,
      std::optional<int64_t> batchSize = std::nullopt)
      : TensorBase(inferShape(entries)),
        batchSize_(batchSize ? *batchSize : inferBatchSize(entries)),
        entries_(std::move(entries)),
        index_(buildIndex(entries_)) {
    validate(as<const TShape>(shape()));
  }

  int64_t batchSize() const override {
    return batchSize_;
  }

  int64_t size() const {
    return numKeys();
  }

  const TKey& keyAt(int64_t index) const override {
    A11_CHECK_LT(index, entries_.size(), "DictTensor index out of range");
    return entries_[index].first;
  }

  const TensorPtr& valueAt(int64_t index) const override {
    A11_CHECK_LT(index, entries_.size(), "DictTensor index out of range");
    return entries_[index].second;
  }

  // O(1) hash map lookup, overriding KeyedTensorBase<TKey>::get().
  const TensorPtr& get(const TKey& key) const override {
    auto it = index_.find(key);
    if (it == index_.end()) {
      static const TensorPtr kEmpty;
      return kEmpty;
    }
    return entries_[it->second].second;
  }

  int64_t numKeys() const override {
    return static_cast<int64_t>(entries_.size());
  }

  // Bring in the convenience cat(const TensorPtr&) from TensorBase —
  // without this, the cat(span) override below hides all base overloads.
  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override {
    A11_CHECK(!tensors.empty(), "cat requires at least one tensor");

    std::vector<const DictTensor*> dicts;
    dicts.reserve(tensors.size() + 1);
    dicts.push_back(this);
    int64_t totalBatchSize = batchSize_;
    for (const auto& t : tensors) {
      A11_CHECK(t, "cat: tensor must not be null");
      const auto& tensor = *t;
      A11_CHECK(
          typeid(*this) == typeid(tensor),
          "cat: all DictTensors must have the same exact dynamic type");
      const auto* dict = as<const DictTensor>(&tensor);
      A11_CHECK_EQ(
          entries_.size(),
          dict->entries_.size(),
          "cat: all DictTensors must have the same number of entries");
      totalBatchSize += dict->batchSize();
      dicts.push_back(dict);
    }

    std::vector<TEntry> catEntries;
    catEntries.reserve(entries_.size());
    for (uint32_t i = 0; i < entries_.size(); ++i) {
      std::vector<TensorPtr> perKeyTensors;
      perKeyTensors.reserve(dicts.size());
      for (const auto* dict : dicts) {
        A11_CHECK_EQ(
            entries_[i].first,
            dict->entries_[i].first,
            "cat: all DictTensors must have the same keys in the same order");
        perKeyTensors.push_back(dict->entries_[i].second);
      }
      auto catValue = perKeyTensors[0]->cat(
          std::span<const TensorPtr>(perKeyTensors).subspan(1), options);
      catEntries.emplace_back(entries_[i].first, std::move(catValue));
    }
    return std::make_shared<DictTensor>(
        as<const TShape>(shape()), std::move(catEntries), totalBatchSize);
  }

  TensorPtr slice(int64_t start, int64_t length) const override {
    start = resolveSliceStart(start, length);
    std::vector<TEntry> slicedEntries;
    slicedEntries.reserve(entries_.size());
    for (const auto& [key, tensor] : entries_) {
      slicedEntries.emplace_back(key, tensor->slice(start, length));
    }
    return std::make_shared<DictTensor>(
        as<const TShape>(shape()), std::move(slicedEntries), length);
  }

  at::Tensor collate() const override {
    A11_NYI("DictTensor::collate()");
  }

  std::string_view serializationTag() const override {
    return kDictTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override {
    validateDebugRow(row);
    std::string result{"{"};
    const auto count = std::min(entries_.size(), options.maxChildren);
    for (size_t i = 0; i < count; ++i) {
      if (i > 0) {
        result += ", ";
      }
      const auto& [key, child] = entries_.at(i);
      if constexpr (std::is_same_v<TKey, std::string>) {
        result += formatStringForDebug(key, options);
        result += ":";
      } else {
        result += fmt::format("{}:", key);
      }
      result += formatNestedDebugRow(*child, row, options);
    }
    if (entries_.size() > count) {
      result +=
          fmt::format("{}...({} keys)", count > 0 ? ", " : "", entries_.size());
    }
    result += "}";
    return result;
  }

  std::vector<uint64_t> hashRows() const override {
    std::vector<uint64_t> hashes(
        batchSize_, hashStringForRow(serializationTag()));
    for (const auto& [key, child] : entries_) {
      uint64_t keyHash{};
      if constexpr (std::is_same_v<TKey, std::string>) {
        keyHash = hashStringForRow(key);
      } else {
        keyHash = static_cast<uint64_t>(key);
      }
      const auto childHashes = child->hashRows();
      for (int64_t row = 0; row < batchSize_; ++row) {
        hashes[row] = combineRowHash(
            combineRowHash(hashes[row], keyHash), childHashes[row]);
      }
    }
    return hashes;
  }

  c10::IValue toIValue() const override {
    c10::List<TKey> keys;
    c10::impl::GenericList childIValues(c10::AnyType::get());
    keys.reserve(entries_.size());
    childIValues.reserve(entries_.size());
    for (const auto& [key, tensor] : entries_) {
      keys.push_back(key);
      childIValues.push_back(tensor->toIValue());
    }
    // The wire format tag is kDictTag ("DICT") for all dict types. The key type
    // is encoded as a separate sub-tag via KeyTypeTag<TKey>::value.
    return c10::ivalue::Tuple::create({
        serializationTag(),
        std::string(KeyTypeTag<TKey>::value),
        batchSize_,
        c10::IValue(std::move(keys)),
        c10::IValue(childIValues),
    });
  }

  int64_t estimatedMemorySize() const override {
    int64_t total = static_cast<int64_t>(index_.getAllocatedMemorySize());
    for (const auto& [key, tensor] : entries_) {
      total += tensor->estimatedMemorySize();
      if constexpr (std::is_same_v<TKey, std::string>) {
        total += static_cast<int64_t>(key.capacity());
      } else {
        total += static_cast<int64_t>(sizeof(TKey));
      }
    }
    return total;
  }

  std::string toString() const override {
    std::string result = fmt::format(
        "DictTensor<{}>(batchSize={}, {{",
        KeyTypeTag<TKey>::value,
        batchSize());
    for (uint32_t i = 0; i < entries_.size(); ++i) {
      if (i > 0) {
        result += ", ";
      }
      result += fmt::format(
          "{}: {}", entries_[i].first, entries_[i].second->toString());
    }
    result += "})";
    return result;
  }

 private:
  static int64_t inferBatchSize(const std::vector<TEntry>& entries) {
    if (entries.empty()) {
      return 0;
    }
    A11_CHECK(entries[0].second, "DictTensor child must not be null");
    return entries[0].second->batchSize();
  }

  static TShapePtr inferShape(const std::vector<TEntry>& entries) {
    std::vector<typename TShape::TEntry> shapeEntries;
    shapeEntries.reserve(entries.size());
    for (const auto& [key, tensor] : entries) {
      A11_CHECK(tensor, "DictTensor child must not be null");
      shapeEntries.emplace_back(key, tensor->shape());
    }
    return std::make_shared<TShape>(std::move(shapeEntries));
  }

  static folly::F14FastMap<TKey, uint32_t> buildIndex(
      const std::vector<TEntry>& entries) {
    folly::F14FastMap<TKey, uint32_t> index;
    index.reserve(entries.size());
    for (uint32_t i = 0; i < entries.size(); ++i) {
      auto [it, inserted] = index.emplace(entries[i].first, i);
      A11_CHECK(inserted, "DictTensor: duplicate key {}", entries[i].first);
    }
    return index;
  }

  void validate(const TShapePtr& dictShape) const {
    A11_CHECK_GE(batchSize_, 0, "DictTensor batch size must be nonnegative");
    // An empty dictionary with a nonzero batch is valid: the explicit batch
    // size is the only way to retain its logical row count without children.
    A11_CHECK_EQ(
        entries_.size(),
        dictShape->size(),
        "Number of entries does not match DictShape size");
    for (uint32_t i = 0; i < entries_.size(); ++i) {
      A11_CHECK_EQ(
          entries_[i].first,
          dictShape->keyAt(i),
          "Entry key does not match DictShape key at same position");
      A11_CHECK(entries_[i].second, "DictTensor child must not be null");
      A11_CHECK_EQ(
          entries_[i].second->batchSize(),
          batchSize_,
          "DictTensor child batch size must match DictTensor batch size");
      A11_CHECK(
          entries_[i].second->shape()->equals(*dictShape->childAt(i)),
          "Entry shape does not match DictShape child at position {}",
          i);
    }
  }

  int64_t batchSize_;
  std::vector<TEntry> entries_;
  folly::F14FastMap<TKey, uint32_t> index_;
};

using DictIntTensor = DictTensor<int64_t>;
using DictStringTensor = DictTensor<std::string>;

} // namespace facebook::a11
