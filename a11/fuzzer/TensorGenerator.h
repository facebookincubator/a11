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

#include <random>
#include <string>

#include <fmt/format.h>

#include "a11/JaggedTensor.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

struct TensorGeneratorOptions {
  uint32_t maxBatchSize = 64;
  uint32_t maxInnerDim = 16;
  uint32_t maxNumDimensions = 3;
  uint32_t maxJaggedRowLength = 8;
  uint32_t maxJaggedFeatures = 3;
  uint32_t maxDedupUniqueValues = 16;
  uint32_t maxDictEntries = 4;
  uint32_t maxNestingDepth = 3;
  double nullRatio = 0.2;
  unsigned int seed = 0;

  std::string toString() const {
    return fmt::format(
        "TensorGeneratorOptions(maxBatchSize={}, maxInnerDim={}, "
        "maxNumDimensions={}, maxJaggedRowLength={}, maxJaggedFeatures={}, "
        "maxDedupUniqueValues={}, "
        "maxDictEntries={}, maxNestingDepth={}, nullRatio={}, seed={})",
        maxBatchSize,
        maxInnerDim,
        maxNumDimensions,
        maxJaggedRowLength,
        maxJaggedFeatures,
        maxDedupUniqueValues,
        maxDictEntries,
        maxNestingDepth,
        nullRatio,
        seed);
  }
};

// Generates random A11 tensor trees for fuzz testing. Given a shape descriptor
// and batch size, produces a valid tensor of the matching type with randomized
// data. Can also generate random shapes for fully random testing.
class TensorGenerator {
 public:
  explicit TensorGenerator(TensorGeneratorOptions opts);

  // Generate a random shape descriptor up to maxDepth nesting levels.
  TensorShapePtr generateShape(uint32_t maxDepth);

  // Generate a random tensor matching the given shape and batch size.
  TensorPtr generateTensor(const TensorShapePtr& shape, int64_t batchSize);

  // Generate a random batch size in [1, maxBatchSize].
  int64_t generateBatchSize();

  // Generate a jagged tensor with a specific number of features.
  // Produces 1D boundaries of shape (batchSize,) when numFeatures == 1, or 2D
  // boundaries of shape (numFeatures, batchSize) otherwise.
  TensorPtr generateJaggedWithFeatures(
      std::shared_ptr<const JaggedShape> shape,
      int64_t batchSize,
      int64_t numFeatures,
      JaggedRepr repr = JaggedRepr::Offsets,
      at::ScalarType boundaryDtype = at::kLong);

  // Generate a keyed jagged tensor with a caller-supplied key list, lengths
  // dtype and values dtype. Tensors that are cat()'d together must agree on all
  // three, so callers building multi-batch fixtures pin them here instead of
  // letting generateKeyedJagged() draw them per batch.
  //
  // valuesDtype exists because a DenseShape carries no dtype, so the generic
  // generateTensor() path always produces float32 via at::rand. Production
  // flattened KJTs carry int64 ids, and the legacy merger sizes its element
  // copy off the dtype, so the 8-byte path needs an int64 values fixture. Only
  // at::kLong and at::kFloat are supported, and only for a plain dense values
  // child.
  TensorPtr generateKeyedJaggedWithKeys(
      std::shared_ptr<const KeyedJaggedShape> shape,
      int64_t batchSize,
      std::vector<std::string> keys,
      at::ScalarType lengthsDtype,
      at::ScalarType valuesDtype);

  // Access the RNG for deterministic reproduction.
  std::mt19937& rng() {
    return rng_;
  }

  std::string toString() const {
    return opts_.toString();
  }

 private:
  TensorPtr generateDenseNoMask(
      std::shared_ptr<const DenseShape> shape,
      int64_t batchSize);
  TensorPtr generateDense(
      std::shared_ptr<const DenseMaskedShape> shape,
      int64_t batchSize);
  TensorPtr generateDenseWeighted(
      std::shared_ptr<const DenseWeightedShape> shape,
      int64_t batchSize);
  TensorPtr generateJagged(
      std::shared_ptr<const JaggedShape> shape,
      int64_t batchSize);
  TensorPtr generateDedup(
      std::shared_ptr<const DedupShape> shape,
      int64_t batchSize);

  TensorShapePtr generateDictShape(uint32_t maxDepth);

  template <typename TKey>
  TensorPtr generateDict(
      std::shared_ptr<const DictShape<TKey>> shape,
      int64_t batchSize);

  c10::IValue generateRandomIValue(uint32_t typeTag);

  TensorPtr generateGenericNonTensor(
      std::shared_ptr<const GenericNonTensorShape> shape,
      int64_t batchSize);

  TensorPtr generateList(
      std::shared_ptr<const ListShape> shape,
      int64_t batchSize);

  TensorPtr generateKeyedJagged(
      std::shared_ptr<const KeyedJaggedShape> shape,
      int64_t batchSize);

  // Generate random inner dimension sizes for a dense tensor.
  std::vector<int64_t> generateDenseSizes(
      uint32_t numDimensions,
      uint32_t batchDimension,
      int64_t batchSize);

  TensorGeneratorOptions opts_;
  std::mt19937 rng_;
};

} // namespace facebook::a11
