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

#include <string>

#include "a11/TensorBase.h"

namespace facebook::a11 {

// Key-type-agnostic interface for tensor types that hold indexed features.
// Provides positional access (numKeys, valueAt) without knowing the key type.
//
// This is a mixin interface — concrete types inherit it alongside TensorBase.
// The a11 cast helpers (is<>, as<>, try_as<>) support cross-casts, so
// as<IndexedTensorBase>(tensorPtr.get()) works for any type that implements it.
class IndexedTensorBase {
 public:
  virtual ~IndexedTensorBase() = default;

  virtual int64_t numKeys() const = 0;
  virtual const TensorPtr& valueAt(int64_t index) const = 0;
};

// Typed interface for tensor types that map keys of type TKey to features.
// Extends IndexedTensorBase with key enumeration and lookup.
//
// Subclasses: DictTensor<TKey>, KeyedJaggedTensor (TKey=string).
template <typename TKey>
class KeyedTensorBase : public IndexedTensorBase {
 public:
  virtual const TKey& keyAt(int64_t index) const = 0;

  // Lookup by key. Returns nullptr if key not found.
  // Default implementation does linear scan; subclasses with hash maps
  // should override for O(1) lookup.
  virtual const TensorPtr& get(const TKey& key) const {
    auto idx = indexOf(key);
    if (idx < 0) {
      static const TensorPtr kEmpty;
      return kEmpty;
    }
    return valueAt(idx);
  }

  bool hasKey(const TKey& key) const {
    return indexOf(key) >= 0;
  }

  int64_t indexOf(const TKey& key) const {
    for (int64_t i = 0; i < numKeys(); i++) {
      if (keyAt(i) == key) {
        return i;
      }
    }
    return -1;
  }
};

} // namespace facebook::a11
