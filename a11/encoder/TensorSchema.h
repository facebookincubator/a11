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
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <c10/core/ScalarType.h>

#include "a11/JaggedTensor.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11::detail {

class TensorSchema;
using TensorSchemaPtr = std::shared_ptr<const TensorSchema>;

/// What a column's encoder will emit, declared before it encodes anything: the
/// tensor's structure and everything a tensor of that structure must agree on
/// -- the types of its tensors, how a jagged tensor's boundaries are stored, a
/// keyed tensor's keys, and the sizes that are fixed. An encoding concern, so
/// it lives with the encoder.
///
/// A tensor carries its structure as a TensorShape, built per tensor from what
/// it holds. A schema is declared once per column and is complete: every type
/// is known. Each node kind mirrors a shape kind, and the two are tied in one
/// direction: shape() is the TensorShape a tensor matching the schema has.
class TensorSchema {
 public:
  virtual ~TensorSchema() = default;

  /// The structure, as the TensorShape of a tensor this schema matches.
  virtual TensorShapePtr shape() const = 0;

  /// Whether `tensor` is what this schema declares.
  virtual bool matches(const TensorBase& tensor) const = 0;

  virtual std::string toString() const = 0;
};

/// A dense tensor: values of `valueType`, alone, with a null mask, or with
/// weights of `weightType`. Each dimension is a fixed size or dynamic
/// (nullopt); the batch dimension is always dynamic, as batches vary in rows.
class DenseSchema final : public TensorSchema {
 public:
  /// What a dense tensor carries beside its values: nothing (DenseTensor), a
  /// mask (DenseMaskedTensor), or weights (DenseWeightedTensor).
  enum class Companion { kNone, kMask, kWeights };

  DenseSchema(
      at::ScalarType valueType,
      Companion companion,
      std::vector<std::optional<int64_t>> sizes,
      uint32_t batchDimension,
      at::ScalarType weightType = at::ScalarType::Undefined);

  at::ScalarType valueType() const {
    return valueType_;
  }

  Companion companion() const {
    return companion_;
  }

  /// The weights' type; Undefined unless the companion is kWeights.
  at::ScalarType weightType() const {
    return weightType_;
  }

  /// Every dimension's size, nullopt where it is dynamic.
  const std::vector<std::optional<int64_t>>& sizes() const {
    return sizes_;
  }

  uint32_t batchDimension() const {
    return batchDimension_;
  }

  TensorShapePtr shape() const override;

  bool matches(const TensorBase& tensor) const override;

  std::string toString() const override;

 private:
  at::ScalarType valueType_;
  Companion companion_;
  std::vector<std::optional<int64_t>> sizes_;
  uint32_t batchDimension_;
  at::ScalarType weightType_;
};

/// A jagged tensor: its values, and its boundaries, of `boundaryType`, stored
/// as `repr`.
class JaggedSchema final : public TensorSchema {
 public:
  JaggedSchema(
      TensorSchemaPtr values,
      JaggedRepr repr,
      at::ScalarType boundaryType = at::kLong);

  const TensorSchemaPtr& values() const {
    return values_;
  }

  JaggedRepr repr() const {
    return repr_;
  }

  at::ScalarType boundaryType() const {
    return boundaryType_;
  }

  TensorShapePtr shape() const override;

  bool matches(const TensorBase& tensor) const override;

  std::string toString() const override;

 private:
  TensorSchemaPtr values_;
  JaggedRepr repr_;
  at::ScalarType boundaryType_;
};

/// A keyed jagged tensor: its keys, in order, its lengths of `indexType`, and
/// its packed values.
class KeyedJaggedSchema final : public TensorSchema {
 public:
  KeyedJaggedSchema(
      std::vector<std::string> keys,
      at::ScalarType indexType,
      TensorSchemaPtr values);

  const std::vector<std::string>& keys() const {
    return keys_;
  }

  at::ScalarType indexType() const {
    return indexType_;
  }

  const TensorSchemaPtr& values() const {
    return values_;
  }

  TensorShapePtr shape() const override;

  bool matches(const TensorBase& tensor) const override;

  std::string toString() const override;

 private:
  std::vector<std::string> keys_;
  at::ScalarType indexType_;
  TensorSchemaPtr values_;
};

/// A dict tensor: its keys, in order, each with its value's schema.
template <typename TKey>
class DictSchema final : public TensorSchema {
 public:
  using TEntry = std::pair<TKey, TensorSchemaPtr>;

  explicit DictSchema(std::vector<TEntry> entries)
      : entries_{std::move(entries)} {}

  const std::vector<TEntry>& entries() const {
    return entries_;
  }

  TensorShapePtr shape() const override;

  bool matches(const TensorBase& tensor) const override;

  std::string toString() const override;

 private:
  std::vector<TEntry> entries_;
};

/// A list tensor: each element's schema, in order.
class ListSchema final : public TensorSchema {
 public:
  explicit ListSchema(std::vector<TensorSchemaPtr> elements)
      : elements_{std::move(elements)} {}

  const std::vector<TensorSchemaPtr>& elements() const {
    return elements_;
  }

  TensorShapePtr shape() const override;

  bool matches(const TensorBase& tensor) const override;

  std::string toString() const override;

 private:
  std::vector<TensorSchemaPtr> elements_;
};

/// A dedup tensor: its deduplicated values, which its int64 indices address.
class DedupSchema final : public TensorSchema {
 public:
  explicit DedupSchema(TensorSchemaPtr values);

  const TensorSchemaPtr& values() const {
    return values_;
  }

  TensorShapePtr shape() const override;

  bool matches(const TensorBase& tensor) const override;

  std::string toString() const override;

 private:
  TensorSchemaPtr values_;
};

/// A generic non-tensor value, which has no structure to declare.
class GenericNonTensorSchema final : public TensorSchema {
 public:
  TensorShapePtr shape() const override;

  bool matches(const TensorBase& tensor) const override;

  std::string toString() const override;
};

} // namespace facebook::a11::detail
