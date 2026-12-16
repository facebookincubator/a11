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

#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "a11/Exceptions.h"

namespace facebook::a11 {

class TensorShapeBase;
using TensorShapePtr = std::shared_ptr<const TensorShapeBase>;

// Base class for tensor shape descriptors.
class TensorShapeBase {
 public:
  virtual ~TensorShapeBase() = default;
  virtual const TensorShapePtr& childAt(uint32_t index) const = 0;
  virtual bool equals(const TensorShapeBase& other) const = 0;
  virtual std::string toString() const = 0;
};

// Abstract base for dense tensor shapes. Holds the number of dimensions
// and batch dimension index. Subclasses decide whether the corresponding
// tensor carries a null mask.
class DenseBaseShape : public TensorShapeBase {
 public:
  DenseBaseShape(uint32_t numDimensions, uint32_t batchDimension)
      : numDimensions_(numDimensions), batchDimension_(batchDimension) {
    A11_CHECK_GT(numDimensions, 0u);
    A11_CHECK_LT(batchDimension, numDimensions);
  }

  uint32_t numDimensions() const {
    return numDimensions_;
  }

  uint32_t batchDimension() const {
    return batchDimension_;
  }

  // Make sure this class cannot be instantiated. Use DenseMaskedShape or
  // DenseShape instead.
  const TensorShapePtr& childAt(uint32_t index) const override = 0;

  bool equals(const TensorShapeBase& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const DenseBaseShape&>(other);
    return numDimensions() == o.numDimensions() &&
        batchDimension() == o.batchDimension();
  }

 private:
  uint32_t numDimensions_;
  uint32_t batchDimension_;
};

using DenseBaseShapePtr = std::shared_ptr<const DenseBaseShape>;

// Dense shape for tensors with a null mask.
class DenseMaskedShape : public DenseBaseShape {
 public:
  using DenseBaseShape::DenseBaseShape;

  const TensorShapePtr& childAt(uint32_t /*index*/) const override {
    A11_FAIL("DenseMaskedShape has no children");
  }

  std::string toString() const override {
    return fmt::format(
        "DENSE_MASKED(dims={}, batchDim={})",
        numDimensions(),
        batchDimension());
  }
};

using DenseMaskedShapePtr = std::shared_ptr<const DenseMaskedShape>;

// Dense shape for tensors without a null mask.
class DenseShape : public DenseBaseShape {
 public:
  using DenseBaseShape::DenseBaseShape;

  const TensorShapePtr& childAt(uint32_t /*index*/) const override {
    A11_FAIL("DenseShape has no children");
  }

  std::string toString() const override {
    return fmt::format(
        "DENSE(dims={}, batchDim={})", numDimensions(), batchDimension());
  }
};

using DenseShapePtr = std::shared_ptr<const DenseShape>;

// Dense shape for weighted tensors (data + weights, no null mask).
class DenseWeightedShape : public DenseBaseShape {
 public:
  using DenseBaseShape::DenseBaseShape;

  const TensorShapePtr& childAt(uint32_t /*index*/) const override {
    A11_FAIL("DenseWeightedShape has no children");
  }

  std::string toString() const override {
    return fmt::format(
        "DENSE_WEIGHTED(dims={}, batchDim={})",
        numDimensions(),
        batchDimension());
  }
};

using DenseWeightedShapePtr = std::shared_ptr<const DenseWeightedShape>;

// Jagged tensor shape whose child (index 0) describes the values tensor.
class JaggedShape : public TensorShapeBase {
 public:
  explicit JaggedShape(TensorShapePtr valuesType)
      : valuesType_(std::move(valuesType)) {}

  const TensorShapePtr& childAt(uint32_t index) const override {
    A11_CHECK(index == 0, "JaggedShape has one child at index 0");
    return valuesType_;
  }

  bool equals(const TensorShapeBase& other) const override {
    const auto* o = dynamic_cast<const JaggedShape*>(&other);
    return o && valuesType_->equals(*o->valuesType_);
  }

  std::string toString() const override {
    return fmt::format("JAGGED({})", valuesType_->toString());
  }

 private:
  TensorShapePtr valuesType_;
};

using JaggedShapePtr = std::shared_ptr<const JaggedShape>;

// Dedup tensor shape whose child (index 0) describes the deduplicated values
// tensor.
class DedupShape : public TensorShapeBase {
 public:
  explicit DedupShape(TensorShapePtr valuesType)
      : valuesType_(std::move(valuesType)) {}

  const TensorShapePtr& childAt(uint32_t index) const override {
    A11_CHECK(index == 0, "DedupShape has one child at index 0");
    return valuesType_;
  }

  bool equals(const TensorShapeBase& other) const override {
    const auto* o = dynamic_cast<const DedupShape*>(&other);
    return o && valuesType_->equals(*o->valuesType_);
  }

  std::string toString() const override {
    return fmt::format("DEDUP({})", valuesType_->toString());
  }

 private:
  TensorShapePtr valuesType_;
};

using DedupShapePtr = std::shared_ptr<const DedupShape>;

// List tensor shape storing a child TensorShapePtr per position.
class ListShape : public TensorShapeBase {
 public:
  explicit ListShape(std::vector<TensorShapePtr> children)
      : children_(std::move(children)) {}

  uint32_t size() const {
    return static_cast<uint32_t>(children_.size());
  }

  const TensorShapePtr& childAt(uint32_t index) const override {
    A11_CHECK_LT(index, children_.size(), "ListShape index out of range");
    return children_[index];
  }

  bool equals(const TensorShapeBase& other) const override {
    const auto* o = dynamic_cast<const ListShape*>(&other);
    if (!o || children_.size() != o->children_.size()) {
      return false;
    }
    for (uint32_t i = 0; i < children_.size(); ++i) {
      if (!children_[i]->equals(*o->children_[i])) {
        return false;
      }
    }
    return true;
  }

  std::string toString() const override {
    std::string result = "LIST({";
    for (uint32_t i = 0; i < children_.size(); ++i) {
      if (i > 0) {
        result += ", ";
      }
      result += children_[i]->toString();
    }
    result += "})";
    return result;
  }

 private:
  std::vector<TensorShapePtr> children_;
};

using ListShapePtr = std::shared_ptr<const ListShape>;

// Type traits mapping C++ key types to wire-format key type tags.
template <typename T>
struct KeyTypeTag;

template <>
struct KeyTypeTag<int64_t> {
  static constexpr std::string_view value = "INT64";
};

template <>
struct KeyTypeTag<std::string> {
  static constexpr std::string_view value = "STRING";
};

// Dict tensor shape whose children are keyed by KeyType identifiers. Each
// entry maps a key to the TensorShapePtr of the corresponding value tensor.
// Entries are ordered; positional access via childAt() returns the value shape
// at that position.
template <typename TKey>
class DictShape : public TensorShapeBase {
  static_assert(
      std::is_same_v<TKey, int64_t> || std::is_same_v<TKey, std::string>,
      "DictShape only supports int64_t and std::string key types");

 public:
  using TEntry = std::pair<TKey, TensorShapePtr>;

  explicit DictShape(std::vector<TEntry> entries)
      : entries_(std::move(entries)) {}

  uint32_t size() const {
    return static_cast<uint32_t>(entries_.size());
  }

  const TKey& keyAt(uint32_t index) const {
    A11_CHECK(index < entries_.size(), "DictShape index out of range");
    return entries_[index].first;
  }

  const TensorShapePtr& childAt(uint32_t index) const override {
    A11_CHECK(index < entries_.size(), "DictShape index out of range");
    return entries_[index].second;
  }

  bool equals(const TensorShapeBase& other) const override {
    const auto* o = dynamic_cast<const DictShape*>(&other);
    if (!o || entries_.size() != o->entries_.size()) {
      return false;
    }
    for (uint32_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].first != o->entries_[i].first ||
          !entries_[i].second->equals(*o->entries_[i].second)) {
        return false;
      }
    }
    return true;
  }

  std::string toString() const override {
    std::string result = fmt::format("DICT<{}>({{", KeyTypeTag<TKey>::value);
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
  std::vector<TEntry> entries_;
};

// Keyed jagged tensor (KJT) shape whose child (index 0) describes the packed
// values tensor. Used for KeyedJaggedTensor-style representations where
// multiple features are packed into single flat tensors.
class KeyedJaggedShape : public TensorShapeBase {
 public:
  explicit KeyedJaggedShape(TensorShapePtr valuesType)
      : valuesType_(std::move(valuesType)) {}

  const TensorShapePtr& childAt(uint32_t index) const override {
    A11_CHECK_EQ(index, 0u, "KeyedJaggedShape has one child at index 0");
    return valuesType_;
  }

  bool equals(const TensorShapeBase& other) const override {
    const auto* o = dynamic_cast<const KeyedJaggedShape*>(&other);
    return o && valuesType_->equals(*o->valuesType_);
  }

  std::string toString() const override {
    return fmt::format("KEYED_JAGGED({})", valuesType_->toString());
  }

 private:
  TensorShapePtr valuesType_;
};

using KeyedJaggedShapePtr = std::shared_ptr<const KeyedJaggedShape>;

// Shape for GenericNonTensor — a leaf shape with no children.
class GenericNonTensorShape : public TensorShapeBase {
 public:
  const TensorShapePtr& childAt(uint32_t /*index*/) const override {
    A11_FAIL("GenericNonTensorShape has no children");
  }

  bool equals(const TensorShapeBase& other) const override {
    return dynamic_cast<const GenericNonTensorShape*>(&other) != nullptr;
  }

  std::string toString() const override {
    return "GENERIC_NON_TENSOR";
  }
};

using GenericNonTensorShapePtr = std::shared_ptr<const GenericNonTensorShape>;

// Helper functions to create shape instances.
inline DenseMaskedShapePtr DENSE_MASKED(
    uint32_t numDimensions,
    uint32_t batchDimension) {
  return std::make_shared<DenseMaskedShape>(numDimensions, batchDimension);
}

inline DenseShapePtr DENSE(uint32_t numDimensions, uint32_t batchDimension) {
  return std::make_shared<DenseShape>(numDimensions, batchDimension);
}

inline JaggedShapePtr JAGGED(TensorShapePtr valuesType) {
  return std::make_shared<JaggedShape>(std::move(valuesType));
}

template <typename TKey>
std::shared_ptr<const DictShape<TKey>> DICT(
    std::vector<std::pair<TKey, TensorShapePtr>> entries) {
  return std::make_shared<DictShape<TKey>>(std::move(entries));
}

inline DedupShapePtr DEDUP(TensorShapePtr valuesType) {
  return std::make_shared<DedupShape>(std::move(valuesType));
}

inline ListShapePtr LIST(std::vector<TensorShapePtr> children) {
  return std::make_shared<ListShape>(std::move(children));
}

inline DenseWeightedShapePtr DENSE_WEIGHTED(
    uint32_t numDimensions,
    uint32_t batchDimension) {
  return std::make_shared<DenseWeightedShape>(numDimensions, batchDimension);
}

inline KeyedJaggedShapePtr KEYED_JAGGED(TensorShapePtr valuesType) {
  return std::make_shared<KeyedJaggedShape>(std::move(valuesType));
}

inline GenericNonTensorShapePtr GENERIC_NON_TENSOR() {
  return std::make_shared<GenericNonTensorShape>();
}

template <typename TKey>
using DictShapePtr = std::shared_ptr<const DictShape<TKey>>;
} // namespace facebook::a11
