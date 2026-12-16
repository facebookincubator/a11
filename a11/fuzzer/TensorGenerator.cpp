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

#include "a11/fuzzer/TensorGenerator.h"

#include <set>

#include "a11/Casts.h"
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"

namespace facebook::a11 {
namespace {

// Exclusive upper bound for generated int64 sparse ids.
constexpr int64_t kMaxGeneratedId = 1'000'000;

} // namespace

TensorGenerator::TensorGenerator(TensorGeneratorOptions opts)
    : opts_(std::move(opts)), rng_(opts_.seed) {}

TensorShapePtr TensorGenerator::generateDictShape(uint32_t maxDepth) {
  auto numEntries =
      std::uniform_int_distribution<uint32_t>(1, opts_.maxDictEntries)(rng_);
  bool useStringKeys = std::bernoulli_distribution(0.5)(rng_);

  if (useStringKeys) {
    std::set<std::string> usedKeys;
    std::vector<std::pair<std::string, TensorShapePtr>> entries;
    entries.reserve(numEntries);
    for (uint32_t i = 0; i < numEntries; ++i) {
      std::string key;
      do {
        auto id = std::uniform_int_distribution<int>(0, 9999)(rng_);
        key = fmt::format("f{}", id);
      } while (usedKeys.count(key));
      usedKeys.insert(key);
      entries.emplace_back(std::move(key), generateShape(maxDepth));
    }
    return DICT<std::string>(std::move(entries));
  } else {
    std::set<int64_t> usedKeys;
    std::vector<std::pair<int64_t, TensorShapePtr>> entries;
    entries.reserve(numEntries);
    for (uint32_t i = 0; i < numEntries; ++i) {
      int64_t key;
      do {
        key = std::uniform_int_distribution<int64_t>(0, 9999)(rng_);
      } while (usedKeys.count(key));
      usedKeys.insert(key);
      entries.emplace_back(key, generateShape(maxDepth));
    }
    return DICT<int64_t>(std::move(entries));
  }
}

TensorShapePtr TensorGenerator::generateShape(uint32_t maxDepth) {
  // At depth 0, only leaf (dense + generic) types are allowed.
  int numChoices = (maxDepth == 0) ? 4 : 9;
  auto pick = std::uniform_int_distribution<int>(0, numChoices - 1)(rng_);

  switch (pick) {
    case 0:
    case 1:
    case 2: {
      auto numDims = std::uniform_int_distribution<uint32_t>(
          1, opts_.maxNumDimensions)(rng_);
      auto batchDim =
          std::uniform_int_distribution<uint32_t>(0, numDims - 1)(rng_);
      switch (pick) {
        case 0:
          return DENSE(numDims, batchDim);
        case 1:
          return DENSE_MASKED(numDims, batchDim);
        default:
          return DENSE_WEIGHTED(numDims, batchDim);
      }
    }
    case 3:
      return GENERIC_NON_TENSOR();
    case 4:
      return JAGGED(generateShape(maxDepth - 1));
    case 5:
      return DEDUP(generateShape(maxDepth - 1));
    case 6:
      return generateDictShape(maxDepth - 1);
    case 7: {
      auto numChildren = std::uniform_int_distribution<uint32_t>(1, 4)(rng_);
      std::vector<TensorShapePtr> children;
      children.reserve(numChildren);
      for (uint32_t i = 0; i < numChildren; ++i) {
        children.push_back(generateShape(maxDepth - 1));
      }
      return LIST(std::move(children));
    }
    case 8:
      return KEYED_JAGGED(generateShape(maxDepth - 1));
    default:
      A11_FAIL("Unexpected shape pick value: {}", pick);
  }
}

TensorPtr TensorGenerator::generateTensor(
    const TensorShapePtr& shape,
    int64_t batchSize) {
  if (auto s = try_as<DenseShape>(shape)) {
    return generateDenseNoMask(std::move(s), batchSize);
  }
  if (auto s = try_as<DenseWeightedShape>(shape)) {
    return generateDenseWeighted(std::move(s), batchSize);
  }
  if (auto s = try_as<DenseMaskedShape>(shape)) {
    return generateDense(std::move(s), batchSize);
  }
  if (auto s = try_as<GenericNonTensorShape>(shape)) {
    return generateGenericNonTensor(std::move(s), batchSize);
  }
  if (auto s = try_as<JaggedShape>(shape)) {
    return generateJagged(std::move(s), batchSize);
  }
  if (auto s = try_as<DedupShape>(shape)) {
    return generateDedup(std::move(s), batchSize);
  }
  if (auto s = try_as<DictShape<int64_t>>(shape)) {
    return generateDict(std::move(s), batchSize);
  }
  if (auto s = try_as<DictShape<std::string>>(shape)) {
    return generateDict(std::move(s), batchSize);
  }
  if (auto s = try_as<ListShape>(shape)) {
    return generateList(std::move(s), batchSize);
  }
  if (auto s = try_as<KeyedJaggedShape>(shape)) {
    return generateKeyedJagged(std::move(s), batchSize);
  }
  A11_FAIL("Unknown shape type in TensorGenerator");
}

int64_t TensorGenerator::generateBatchSize() {
  return std::uniform_int_distribution<int64_t>(1, opts_.maxBatchSize)(rng_);
}

std::vector<int64_t> TensorGenerator::generateDenseSizes(
    uint32_t numDimensions,
    uint32_t batchDimension,
    int64_t batchSize) {
  std::vector<int64_t> sizes(numDimensions);
  for (uint32_t d = 0; d < numDimensions; ++d) {
    if (d == batchDimension) {
      sizes[d] = batchSize;
    } else {
      sizes[d] =
          std::uniform_int_distribution<int64_t>(1, opts_.maxInnerDim)(rng_);
    }
  }
  return sizes;
}

TensorPtr TensorGenerator::generateDenseNoMask(
    std::shared_ptr<const DenseShape> shape,
    int64_t batchSize) {
  auto sizes = generateDenseSizes(
      shape->numDimensions(), shape->batchDimension(), batchSize);
  auto tensor = at::rand(sizes);
  return std::make_shared<DenseTensor>(std::move(shape), std::move(tensor));
}

TensorPtr TensorGenerator::generateDense(
    std::shared_ptr<const DenseMaskedShape> shape,
    int64_t batchSize) {
  auto sizes = generateDenseSizes(
      shape->numDimensions(), shape->batchDimension(), batchSize);
  auto tensor = at::rand(sizes);

  // Generate random boolean mask with ~nullRatio false values.
  auto mask = at::rand(sizes).gt(opts_.nullRatio);

  return std::make_shared<DenseMaskedTensor>(
      std::move(shape), std::move(tensor), std::move(mask));
}

TensorPtr TensorGenerator::generateDenseWeighted(
    std::shared_ptr<const DenseWeightedShape> shape,
    int64_t batchSize) {
  auto sizes = generateDenseSizes(
      shape->numDimensions(), shape->batchDimension(), batchSize);
  auto tensor = at::rand(sizes);
  auto weights = at::rand(sizes);

  return std::make_shared<DenseWeightedTensor>(
      std::move(shape), std::move(tensor), std::move(weights));
}

TensorPtr TensorGenerator::generateJaggedWithFeatures(
    std::shared_ptr<const JaggedShape> shape,
    int64_t batchSize,
    int64_t numFeatures,
    JaggedRepr repr,
    at::ScalarType boundaryDtype) {
  // Generate per-feature, per-row lengths, stored as-is for Lengths or as
  // cumulative offsets for Offsets.
  int64_t totalValues = 0;
  std::vector<int64_t> allBoundaries(numFeatures * batchSize);
  for (int64_t f = 0; f < numFeatures; ++f) {
    for (int64_t b = 0; b < batchSize; ++b) {
      const auto len = std::uniform_int_distribution<int64_t>(
          0, opts_.maxJaggedRowLength)(rng_);
      allBoundaries[f * batchSize + b] =
          (repr == JaggedRepr::Lengths) ? len : totalValues;
      totalValues += len;
    }
  }

  auto boundariesTensor = at::tensor(allBoundaries, boundaryDtype);
  if (numFeatures != 1) {
    boundariesTensor = boundariesTensor.reshape({numFeatures, batchSize});
  }

  auto values = generateTensor(shape->childAt(0), totalValues);

  return std::make_shared<JaggedTensor>(
      std::move(shape), std::move(values), std::move(boundariesTensor), repr);
}

TensorPtr TensorGenerator::generateJagged(
    std::shared_ptr<const JaggedShape> shape,
    int64_t batchSize) {
  // Decide whether to generate 1D or 2D boundaries, Offsets or Lengths, and
  // int32 or int64 boundary dtype. 2D boundaries occasionally hold no features:
  // {0, B} keeps the batch size.
  bool use2D =
      opts_.maxJaggedFeatures > 1 && std::bernoulli_distribution(0.5)(rng_);
  int64_t numFeatures = 1;
  if (use2D) {
    numFeatures = std::bernoulli_distribution(0.1)(rng_)
        ? 0
        : std::uniform_int_distribution<int64_t>(
              2, opts_.maxJaggedFeatures)(rng_);
  }
  auto repr = std::bernoulli_distribution(0.5)(rng_) ? JaggedRepr::Lengths
                                                     : JaggedRepr::Offsets;
  auto boundaryDtype =
      std::bernoulli_distribution(0.5)(rng_) ? at::kInt : at::kLong;

  return generateJaggedWithFeatures(
      std::move(shape), batchSize, numFeatures, repr, boundaryDtype);
}

TensorPtr TensorGenerator::generateDedup(
    std::shared_ptr<const DedupShape> shape,
    int64_t batchSize) {
  if (batchSize == 0) {
    auto values = generateTensor(shape->childAt(0), 0);
    auto indicesTensor = at::empty({0}, at::kLong);
    return std::make_shared<DedupTensor>(
        std::move(shape), std::move(values), std::move(indicesTensor));
  }

  auto maxUnique =
      std::min(static_cast<int64_t>(opts_.maxDedupUniqueValues), batchSize);
  auto numUnique = std::uniform_int_distribution<int64_t>(1, maxUnique)(rng_);

  auto values = generateTensor(shape->childAt(0), numUnique);

  // Generate random indices mapping batch rows to unique values.
  std::vector<int64_t> indices(batchSize);
  for (int64_t i = 0; i < batchSize; ++i) {
    indices[i] = std::uniform_int_distribution<int64_t>(0, numUnique - 1)(rng_);
  }

  auto indicesTensor =
      at::from_blob(indices.data(), {batchSize}, at::kLong).clone();

  return std::make_shared<DedupTensor>(
      std::move(shape), std::move(values), std::move(indicesTensor));
}

template <typename TKey>
TensorPtr TensorGenerator::generateDict(
    std::shared_ptr<const DictShape<TKey>> shape,
    int64_t batchSize) {
  std::vector<std::pair<TKey, TensorPtr>> entries;
  entries.reserve(shape->size());
  for (uint32_t i = 0; i < shape->size(); ++i) {
    entries.emplace_back(
        shape->keyAt(i), generateTensor(shape->childAt(i), batchSize));
  }
  return std::make_shared<DictTensor<TKey>>(
      std::move(shape), std::move(entries), batchSize);
}

TensorPtr TensorGenerator::generateList(
    std::shared_ptr<const ListShape> shape,
    int64_t batchSize) {
  std::vector<TensorPtr> elements;
  elements.reserve(shape->size());
  for (uint32_t i = 0; i < shape->size(); ++i) {
    elements.push_back(generateTensor(shape->childAt(i), batchSize));
  }
  return std::make_shared<ListTensor>(
      std::move(shape), std::move(elements), batchSize);
}

TensorPtr TensorGenerator::generateKeyedJagged(
    std::shared_ptr<const KeyedJaggedShape> shape,
    int64_t batchSize) {
  auto numKeys =
      std::uniform_int_distribution<int64_t>(1, opts_.maxDictEntries)(rng_);

  // Generate unique key names.
  std::set<std::string> usedKeys;
  std::vector<std::string> keys;
  keys.reserve(numKeys);
  for (int64_t i = 0; i < numKeys; ++i) {
    std::string key;
    do {
      auto id = std::uniform_int_distribution<int>(0, 9999)(rng_);
      key = fmt::format("k{}", id);
    } while (usedKeys.count(key));
    usedKeys.insert(key);
    keys.push_back(std::move(key));
  }

  // Randomly pick int32 or int64 for lengths dtype.
  auto lengthsDtype =
      std::bernoulli_distribution(0.5)(rng_) ? at::kLong : at::kInt;

  // Float values, which is what the generic generateTensor() path produces for
  // a dense child. Verifiers that need the production int64 id shape ask for it
  // through generateKeyedJaggedWithKeys.
  return generateKeyedJaggedWithKeys(
      std::move(shape),
      batchSize,
      std::move(keys),
      lengthsDtype,
      /*valuesDtype=*/at::kFloat);
}

TensorPtr TensorGenerator::generateKeyedJaggedWithKeys(
    std::shared_ptr<const KeyedJaggedShape> shape,
    int64_t batchSize,
    std::vector<std::string> keys,
    at::ScalarType lengthsDtype,
    at::ScalarType valuesDtype) {
  const auto numKeys = static_cast<int64_t>(keys.size());

  // Generate per-key, per-sample lengths and compute total values count.
  int64_t totalValues = 0;
  at::Tensor lengths;
  if (lengthsDtype == at::kLong) {
    std::vector<int64_t> lengthsData(numKeys * batchSize);
    for (int64_t i = 0; i < numKeys * batchSize; ++i) {
      auto rowLength = std::uniform_int_distribution<int64_t>(
          0, opts_.maxJaggedRowLength)(rng_);
      lengthsData[i] = rowLength;
      totalValues += rowLength;
    }
    lengths = at::from_blob(lengthsData.data(), {numKeys, batchSize}, at::kLong)
                  .clone();
  } else {
    std::vector<int32_t> lengthsData(numKeys * batchSize);
    for (int64_t i = 0; i < numKeys * batchSize; ++i) {
      auto rowLength = std::uniform_int_distribution<int32_t>(
          0, opts_.maxJaggedRowLength)(rng_);
      lengthsData[i] = rowLength;
      totalValues += rowLength;
    }
    lengths = at::from_blob(lengthsData.data(), {numKeys, batchSize}, at::kInt)
                  .clone();
  }

  TensorPtr values;
  if (valuesDtype == at::kLong) {
    auto denseValuesShape = try_as<DenseShape>(shape->childAt(0));
    A11_CHECK(
        denseValuesShape != nullptr,
        "int64 KeyedJaggedTensor values need a plain dense values child.");
    values = std::make_shared<DenseTensor>(
        std::move(denseValuesShape),
        at::randint(0, kMaxGeneratedId, {totalValues}, at::kLong));
  } else {
    A11_CHECK_EQ(valuesDtype, at::kFloat);
    values = generateTensor(shape->childAt(0), totalValues);
  }

  return std::make_shared<KeyedJaggedTensor>(
      std::move(shape), std::move(keys), std::move(lengths), std::move(values));
}

c10::IValue TensorGenerator::generateRandomIValue(uint32_t typeTag) {
  switch (typeTag) {
    case 0:
      return std::uniform_int_distribution<int64_t>(-9999, 9999)(rng_);
    case 1:
      return std::uniform_real_distribution<double>(-100.0, 100.0)(rng_);
    case 2:
      return std::bernoulli_distribution(0.5)(rng_);
    case 3: {
      auto len = std::uniform_int_distribution<int>(0, 20)(rng_);
      std::string s(len, ' ');
      for (auto& c : s) {
        c = static_cast<char>(
            std::uniform_int_distribution<int>('a', 'z')(rng_));
      }
      return s;
    }
    case 4: {
      auto innerType = std::uniform_int_distribution<uint32_t>(0, 3)(rng_);
      auto len = std::uniform_int_distribution<int>(0, 4)(rng_);
      c10::impl::GenericList list(c10::AnyType::get());
      list.reserve(len);
      for (int i = 0; i < len; ++i) {
        list.push_back(generateRandomIValue(innerType));
      }
      return list;
    }
    case 5: {
      auto innerType = std::uniform_int_distribution<uint32_t>(0, 3)(rng_);
      auto len = std::uniform_int_distribution<int>(1, 4)(rng_);
      std::vector<c10::IValue> elems;
      elems.reserve(len);
      for (int i = 0; i < len; ++i) {
        elems.push_back(generateRandomIValue(innerType));
      }
      return c10::ivalue::Tuple::create(std::move(elems));
    }
    case 6: {
      auto valueType = std::uniform_int_distribution<uint32_t>(0, 3)(rng_);
      auto len = std::uniform_int_distribution<int>(0, 3)(rng_);
      c10::impl::GenericDict dict(c10::StringType::get(), c10::AnyType::get());
      for (int i = 0; i < len; ++i) {
        auto key = fmt::format("k{}", i);
        dict.insert(key, generateRandomIValue(valueType));
      }
      return dict;
    }
    default:
      A11_FAIL("Unexpected IValue typeTag: {}", typeTag);
  }
}

TensorPtr TensorGenerator::generateGenericNonTensor(
    std::shared_ptr<const GenericNonTensorShape> /*shape*/,
    int64_t batchSize) {
  // Pick one type for all rows in this tensor.
  auto typeTag = std::uniform_int_distribution<uint32_t>(0, 6)(rng_);
  std::vector<c10::IValue> values;
  values.reserve(batchSize);
  for (int64_t i = 0; i < batchSize; ++i) {
    values.push_back(generateRandomIValue(typeTag));
  }
  return std::make_shared<GenericNonTensor>(std::move(values));
}

// Explicit instantiations.
template TensorPtr TensorGenerator::generateDict<int64_t>(
    std::shared_ptr<const DictShape<int64_t>>,
    int64_t);
template TensorPtr TensorGenerator::generateDict<std::string>(
    std::shared_ptr<const DictShape<std::string>>,
    int64_t);

} // namespace facebook::a11
