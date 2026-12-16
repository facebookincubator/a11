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
#include <string>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/core/List.h>

#include "a11/Casts.h"
#include "a11/Exceptions.h"
#include "a11/KeyedTensorBase.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// Keyed jagged tensor holding multiple features packed into flat tensors,
// matching the KeyedJaggedTensor (KJT) layout used by TorchRec.
//
// Layout:
//   keys:    [F]   feature names
//   lengths: [F,B] per-sample-per-feature lengths (stored as 2D internally)
//   values:  TensorPtr holding all values across all features, packed
//            contiguously by feature. Typically DenseTensor (unweighted)
//            or DenseWeightedTensor (weighted).
//
// The batch size B is the lengths' second dimension, with or without keys:
// lengths of shape [0, B] are B rows without features. Flat lengths without
// keys give [0, 0], since [F * B] cannot say B when F is 0.
//
// Feature f's values occupy the range [offsetPerKey[f], offsetPerKey[f+1])
// in the flat values tensor, where offsetPerKey is the cumulative sum of
// lengthPerKey (= lengths.sum(dim=1)).
class KeyedJaggedTensor : public TensorBase,
                          public KeyedTensorBase<std::string> {
 public:
  KeyedJaggedTensor(
      KeyedJaggedShapePtr shape,
      std::vector<std::string> keys,
      at::Tensor lengths,
      TensorPtr values);

  KeyedJaggedTensor(
      std::vector<std::string> keys,
      at::Tensor lengths,
      TensorPtr values);

  int64_t batchSize() const override {
    return lengths_.size(1);
  }

  int64_t numKeys() const override {
    return static_cast<int64_t>(keys_.size());
  }

  const std::string& keyAt(int64_t index) const override;

  const TensorPtr& valueAt(int64_t index) const override;

  const std::vector<std::string>& keys() const {
    return keys_;
  }

  const at::Tensor& lengths() const {
    return lengths_;
  }

  at::Tensor flatLengths() const {
    return lengths_.reshape({-1});
  }

  at::Tensor lengthPerKey() const {
    return lengths_.sum(1).to(at::kLong);
  }

  const TensorPtr& values() const {
    return values_;
  }

  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override;

  TensorPtr slice(int64_t start, int64_t length) const override;

  at::Tensor collate() const override;

  std::string_view serializationTag() const override {
    return kKeyedJaggedTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override;

  std::vector<uint64_t> hashRows() const override;

  c10::IValue toIValue() const override;

  std::string toString() const override;

  int64_t estimatedMemorySize() const override;

 private:
  // KJT wire format uses 1D lengths [F*B]; reshape to 2D [F, B] for
  // efficient per-feature cat/slice along the batch dimension.
  static at::Tensor normalizeLengths(at::Tensor lengths, size_t numKeys);

  // Computes [F+1] cumulative offset boundaries in the flat values tensor.
  at::Tensor offsetPerKey() const;

  // Extracts each feature's values from all inputs and concatenates them
  // in feature order. Pre-computes offsetPerKey() for each tensor to avoid
  // redundant sum+cumsum inside the inner loop.
  TensorPtr catValuesPerFeature(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options) const;

  void validate() const;

  // Lazily computed per-key value slices for valueAt().
  const TensorPtr& cachedValueAt(int64_t index) const;
  mutable std::vector<TensorPtr> perKeyValues_;

  // [F] feature names, one per key.
  std::vector<std::string> keys_;
  // [F, B] per-sample-per-feature lengths (int32 or int64).
  at::Tensor lengths_;
  // Flat packed values across all features, contiguous by feature.
  // Typically DenseTensor (unweighted) or DenseWeightedTensor (weighted).
  TensorPtr values_;
};

// lengthPerKey() as a List[int], for consumers that hand it straight to
// torchrec's KeyedJaggedTensor(length_per_key=...), which takes a Python list.
//
// Accepts lengths on any device. The [num_keys] reduction is copied to CPU
// because the result is a host List[int].
c10::List<int64_t> lengthPerKeyAsList(const KeyedJaggedTensor& tensor);

} // namespace facebook::a11
