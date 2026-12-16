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

#include "a11/fuzzer/TensorEquals.h"

#include <fmt/format.h>

#include "a11/Casts.h"
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"

namespace facebook::a11 {

namespace {

// Compare two at::Tensors, returning a diff message or empty string.
std::string atTensorDiff(
    const at::Tensor& a,
    const at::Tensor& b,
    const std::string& label) {
  if (!a.sizes().equals(b.sizes())) {
    return fmt::format(
        "{}: shape mismatch: [{}] vs [{}]",
        label,
        fmt::join(a.sizes(), ", "),
        fmt::join(b.sizes(), ", "));
  }
  if (a.scalar_type() != b.scalar_type()) {
    return fmt::format(
        "{}: dtype mismatch: {} vs {}",
        label,
        toString(a.scalar_type()),
        toString(b.scalar_type()));
  }
  if (!at::equal(a, b)) {
    return fmt::format("{}: data mismatch", label);
  }
  return {};
}

std::string denseNoMaskDiff(const DenseTensor& a, const DenseTensor& b) {
  return atTensorDiff(a.tensor(), b.tensor(), "DenseTensor.tensor");
}

std::string denseDiff(const DenseMaskedTensor& a, const DenseMaskedTensor& b) {
  auto diff = atTensorDiff(a.tensor(), b.tensor(), "DenseMaskedTensor.tensor");
  if (!diff.empty()) {
    return diff;
  }
  return atTensorDiff(a.mask(), b.mask(), "DenseMaskedTensor.mask");
}

std::string denseWeightedDiff(
    const DenseWeightedTensor& a,
    const DenseWeightedTensor& b) {
  auto diff =
      atTensorDiff(a.tensor(), b.tensor(), "DenseWeightedTensor.tensor");
  if (!diff.empty()) {
    return diff;
  }
  return atTensorDiff(a.weights(), b.weights(), "DenseWeightedTensor.weights");
}

std::string jaggedDiff(const JaggedTensor& a, const JaggedTensor& b) {
  // Compare the boundary buffers without interpreting them, and require the
  // representations to agree -- an offsets tensor and a lengths tensor are not
  // equal even when both describe the same rows.
  if (a.repr() != b.repr()) {
    return "JaggedTensor.repr differs (offsets vs lengths)";
  }
  auto diff =
      atTensorDiff(a.boundaries(), b.boundaries(), "JaggedTensor.boundaries");
  if (!diff.empty()) {
    return diff;
  }
  auto valuesDiff = tensorDiff(a.values(), b.values());
  if (!valuesDiff.empty()) {
    return fmt::format("JaggedTensor.values: {}", valuesDiff);
  }
  return {};
}

std::string dedupDiff(const DedupTensor& a, const DedupTensor& b) {
  // DedupTensor may have different values pools after slice-cat roundtrips.
  // Compare by expanding: for each batch row, resolve the value it points to.
  if (a.batchSize() != b.batchSize()) {
    return fmt::format(
        "DedupTensor: batchSize mismatch: {} vs {}",
        a.batchSize(),
        b.batchSize());
  }

  auto indicesA = a.indices().accessor<int64_t, 1>();
  auto indicesB = b.indices().accessor<int64_t, 1>();

  for (int64_t i = 0; i < a.batchSize(); ++i) {
    auto rowA = a.values()->slice(indicesA[i], 1);
    auto rowB = b.values()->slice(indicesB[i], 1);
    auto rowDiff = tensorDiff(rowA, rowB);
    if (!rowDiff.empty()) {
      return fmt::format("DedupTensor row {}: {}", i, rowDiff);
    }
  }
  return {};
}

template <typename TKey>
std::string dictDiff(const DictTensor<TKey>& a, const DictTensor<TKey>& b) {
  if (a.size() != b.size()) {
    return fmt::format(
        "DictTensor: size mismatch: {} vs {}", a.size(), b.size());
  }

  for (uint32_t i = 0; i < a.size(); ++i) {
    if (a.keyAt(i) != b.keyAt(i)) {
      return fmt::format("DictTensor: key mismatch at position {}", i);
    }
    auto diff = tensorDiff(a.valueAt(i), b.valueAt(i));
    if (!diff.empty()) {
      return fmt::format("DictTensor[{}]: {}", i, diff);
    }
  }
  return {};
}

std::string listDiff(const ListTensor& a, const ListTensor& b) {
  if (a.size() != b.size()) {
    return fmt::format(
        "ListTensor: size mismatch: {} vs {}", a.size(), b.size());
  }

  for (uint32_t i = 0; i < a.size(); ++i) {
    auto diff = tensorDiff(a.at(i), b.at(i));
    if (!diff.empty()) {
      return fmt::format("ListTensor[{}]: {}", i, diff);
    }
  }
  return {};
}

std::string keyedJaggedDiff(
    const KeyedJaggedTensor& a,
    const KeyedJaggedTensor& b) {
  if (a.numKeys() != b.numKeys()) {
    return fmt::format(
        "KeyedJaggedTensor: numKeys mismatch: {} vs {}",
        a.numKeys(),
        b.numKeys());
  }
  for (int64_t i = 0; i < a.numKeys(); ++i) {
    if (a.keys()[i] != b.keys()[i]) {
      return fmt::format(
          "KeyedJaggedTensor: key mismatch at {}: '{}' vs '{}'",
          i,
          a.keys()[i],
          b.keys()[i]);
    }
  }
  auto lengthsDiff =
      atTensorDiff(a.lengths(), b.lengths(), "KeyedJaggedTensor.lengths");
  if (!lengthsDiff.empty()) {
    return lengthsDiff;
  }
  auto valuesDiff = tensorDiff(a.values(), b.values());
  if (!valuesDiff.empty()) {
    return fmt::format("KeyedJaggedTensor.values: {}", valuesDiff);
  }
  return {};
}

std::string genericNonTensorDiff(
    const GenericNonTensor& a,
    const GenericNonTensor& b) {
  if (a.batchSize() != b.batchSize()) {
    return fmt::format(
        "GenericNonTensor: batchSize mismatch: {} vs {}",
        a.batchSize(),
        b.batchSize());
  }
  for (int64_t i = 0; i < a.batchSize(); ++i) {
    if (a.values()[i] != b.values()[i]) {
      return fmt::format("GenericNonTensor: value mismatch at row {}", i);
    }
  }
  return {};
}

} // namespace

std::string tensorDiff(const TensorPtr& a, const TensorPtr& b) {
  if (!a && !b) {
    return {};
  }
  if (!a || !b) {
    return "one tensor is null";
  }

  if (a->batchSize() != b->batchSize()) {
    return fmt::format(
        "batchSize mismatch: {} vs {}", a->batchSize(), b->batchSize());
  }

  if (a->serializationTag() != b->serializationTag()) {
    return fmt::format(
        "type tag mismatch: {} vs {}",
        a->serializationTag(),
        b->serializationTag());
  }

  // DenseTensor
  if (is<DenseTensor>(a)) {
    if (!is<DenseTensor>(b)) {
      return "type mismatch: DenseTensor vs other";
    }
    return denseNoMaskDiff(
        *as<const DenseTensor>(a), *as<const DenseTensor>(b));
  }

  // DenseWeightedTensor (check before DenseMaskedTensor since both inherit
  // DenseBaseTensor)
  if (is<DenseWeightedTensor>(a)) {
    if (!is<DenseWeightedTensor>(b)) {
      return "type mismatch: DenseWeightedTensor vs other";
    }
    return denseWeightedDiff(
        *as<const DenseWeightedTensor>(a), *as<const DenseWeightedTensor>(b));
  }

  // DenseMaskedTensor
  if (is<DenseMaskedTensor>(a)) {
    if (!is<DenseMaskedTensor>(b)) {
      return "type mismatch: DenseMaskedTensor vs other";
    }
    return denseDiff(
        *as<const DenseMaskedTensor>(a), *as<const DenseMaskedTensor>(b));
  }

  // JaggedTensor
  if (is<JaggedTensor>(a)) {
    if (!is<JaggedTensor>(b)) {
      return "type mismatch: JaggedTensor vs other";
    }
    return jaggedDiff(*as<const JaggedTensor>(a), *as<const JaggedTensor>(b));
  }

  // DedupTensor
  if (is<DedupTensor>(a)) {
    if (!is<DedupTensor>(b)) {
      return "type mismatch: DedupTensor vs other";
    }
    return dedupDiff(*as<const DedupTensor>(a), *as<const DedupTensor>(b));
  }

  // DictTensor<int64_t>
  if (is<DictTensor<int64_t>>(a)) {
    if (!is<DictTensor<int64_t>>(b)) {
      return "type mismatch: DictTensor<int64_t> vs other";
    }
    return dictDiff(
        *as<const DictTensor<int64_t>>(a), *as<const DictTensor<int64_t>>(b));
  }

  // KeyedJaggedTensor
  if (is<KeyedJaggedTensor>(a)) {
    if (!is<KeyedJaggedTensor>(b)) {
      return "type mismatch: KeyedJaggedTensor vs other";
    }
    return keyedJaggedDiff(
        *as<const KeyedJaggedTensor>(a), *as<const KeyedJaggedTensor>(b));
  }

  // GenericNonTensor
  if (is<GenericNonTensor>(a)) {
    if (!is<GenericNonTensor>(b)) {
      return "type mismatch: GenericNonTensor vs other";
    }
    return genericNonTensorDiff(
        *as<const GenericNonTensor>(a), *as<const GenericNonTensor>(b));
  }

  // ListTensor
  if (is<ListTensor>(a)) {
    if (!is<ListTensor>(b)) {
      return "type mismatch: ListTensor vs other";
    }
    return listDiff(*as<const ListTensor>(a), *as<const ListTensor>(b));
  }

  // DictTensor<std::string>
  if (is<DictTensor<std::string>>(a)) {
    if (!is<DictTensor<std::string>>(b)) {
      return "type mismatch: DictTensor<string> vs other";
    }
    return dictDiff(
        *as<const DictTensor<std::string>>(a),
        *as<const DictTensor<std::string>>(b));
  }

  return "unknown tensor type";
}

bool tensorEquals(const TensorPtr& a, const TensorPtr& b) {
  return tensorDiff(a, b).empty();
}

} // namespace facebook::a11
