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

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "a11/Cat.h"
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/StartEndOffsetTensor.h"

namespace facebook::a11 {
namespace {

uint64_t hashRow(const TensorPtr& row) {
  const auto hashes = row->hashRows();
  EXPECT_EQ(hashes.size(), 1);
  return hashes.empty() ? 0 : hashes.front();
}

// Concatenates one-row tensors into a batch the way the A11 PBD merger does,
// padding dense leaves to the widest row.
TensorPtr batchOf(const std::vector<TensorPtr>& rows) {
  return cat(rows, {.padNonBatchDims = true});
}

// Checks that each row hashes the same in a batch as on its own, and that the
// rows have different hashes.
void expectRowHashesIgnoreBatching(const std::vector<TensorPtr>& rows) {
  std::vector<uint64_t> ownHashes;
  ownHashes.reserve(rows.size());
  for (const auto& row : rows) {
    ownHashes.push_back(hashRow(row));
  }
  EXPECT_EQ(batchOf(rows)->hashRows(), ownHashes);
  EXPECT_EQ(
      std::set<uint64_t>(ownHashes.begin(), ownHashes.end()).size(),
      ownHashes.size());
}

TensorPtr denseRow(const std::vector<float>& values) {
  const auto width = static_cast<int64_t>(values.size());
  return std::make_shared<DenseTensor>(
      at::tensor(values).reshape({1, width}), /*batchDimension=*/0);
}

TensorPtr maskedRow(
    const std::vector<float>& values,
    const std::vector<bool>& present) {
  const auto width = static_cast<int64_t>(values.size());
  std::vector<uint8_t> mask(present.begin(), present.end());
  return std::make_shared<DenseMaskedTensor>(
      at::tensor(values).reshape({1, width}),
      at::tensor(mask).to(at::kBool).reshape({1, width}),
      /*batchDimension=*/0);
}

// A one-row jagged tensor with `values` as the row's 1D values.
TensorPtr jaggedRow(const std::vector<int64_t>& values) {
  const auto count = static_cast<int64_t>(values.size());
  return std::make_shared<JaggedTensor>(
      std::make_shared<DenseTensor>(
          at::tensor(values, at::kLong).reshape({count}), 0),
      at::tensor(std::vector<int64_t>{0}, at::kLong));
}

TensorPtr genericRow(c10::IValue value) {
  return std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{std::move(value)});
}

// Row 0 is 2 wide and row 1 is 3 wide, so the batch pads row 0 with a zero.
TEST(HashRowsTest, denseRowIgnoresPaddingToWiderRows) {
  expectRowHashesIgnoreBatching(
      {denseRow({1.0, 2.0}), denseRow({3.0, 4.0, 5.0})});
}

// The same three rows, along dimension 1 and along dimension 0.
TEST(HashRowsTest, denseRowUsesDeclaredBatchDimension) {
  const DenseTensor columns(
      at::tensor({1, 2, 3, 4, 5, 6}, at::kLong).reshape({2, 3}), 1);
  const DenseTensor rows(
      at::tensor({1, 4, 2, 5, 3, 6}, at::kLong).reshape({3, 2}), 0);

  EXPECT_EQ(columns.hashRows(), rows.hashRows());
}

// A scalar row is never padding, so a zero is a value like any other.
TEST(HashRowsTest, scalarRowHashesZero) {
  const auto scalarRow = [](float value) -> TensorPtr {
    return std::make_shared<DenseTensor>(at::tensor({value}), 0);
  };
  expectRowHashesIgnoreBatching({scalarRow(0.0), scalarRow(1.0)});
}

// Padding appends masked-out zeros, which the hash leaves out, but a zero the
// mask marks present is part of the row.
TEST(HashRowsTest, maskedRowIgnoresPaddingButKeepsPresentZeros) {
  expectRowHashesIgnoreBatching(
      {maskedRow({1.0, 2.0}, {true, true}),
       maskedRow({3.0, 0.0, 0.0}, {true, true, false})});
  EXPECT_NE(
      hashRow(maskedRow({1.0}, {true})),
      hashRow(maskedRow({1.0, 0.0}, {true, true})));
}

// A null row, masked out everywhere, hashes the same as a null row of a batch
// with nothing present.
TEST(HashRowsTest, nullMaskedRowIgnoresBatchWidth) {
  const auto nullRow = maskedRow({0.0, 0.0}, {false, false});
  const TensorPtr emptyNullRow = std::make_shared<DenseMaskedTensor>(
      at::zeros({1, 0}), at::zeros({1, 0}, at::kBool), 0);

  EXPECT_EQ(hashRow(nullRow), hashRow(emptyNullRow));
}

TEST(HashRowsTest, jaggedRowHashesLengthAndValues) {
  expectRowHashesIgnoreBatching(
      {jaggedRow({1, 2}), jaggedRow({3}), jaggedRow({}), jaggedRow({1})});
}

TEST(HashRowsTest, jaggedRowWithLengthsBoundariesHashesLikeOffsets) {
  // Rows [1, 2] and [3] as lengths.
  const JaggedTensor lengthsBatch(
      std::make_shared<DenseTensor>(at::tensor({1, 2, 3}, at::kLong), 0),
      at::tensor({2, 1}, at::kLong),
      JaggedRepr::Lengths);

  EXPECT_EQ(
      lengthsBatch.hashRows(),
      (std::vector<uint64_t>{
          hashRow(jaggedRow({1, 2})), hashRow(jaggedRow({3}))}));
}

// Two features: feature 0 holds [1] and [2, 3], feature 1 holds [4] and [5].
// The last row of a feature ends where the next feature starts.
TEST(HashRowsTest, multiFeatureJaggedRowIgnoresNeighbors) {
  const TensorPtr batch = std::make_shared<JaggedTensor>(
      std::make_shared<DenseTensor>(at::tensor({1, 2, 3, 4, 5}, at::kLong), 0),
      at::tensor({0, 1, 3, 4}, at::kLong).reshape({2, 2}));

  EXPECT_EQ(
      batch->hashRows(),
      (std::vector<uint64_t>{
          hashRow(batch->slice(0, 1)), hashRow(batch->slice(1, 1))}));
  EXPECT_NE(hashRow(batch->slice(0, 1)), hashRow(batch->slice(1, 1)));
}

// Feature 0 holds [1] and feature 1 [2, 3], or feature 0 [1, 2] and feature 1
// [3]: the same values in the same order.
TEST(HashRowsTest, multiFeatureJaggedRowHashesFeatureBoundaries) {
  const auto twoFeatureRow = [](int64_t secondFeatureStart) -> TensorPtr {
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(at::tensor({1, 2, 3}, at::kLong), 0),
        at::tensor({int64_t{0}, secondFeatureStart}, at::kLong)
            .reshape({2, 1}));
  };

  EXPECT_NE(hashRow(twoFeatureRow(1)), hashRow(twoFeatureRow(2)));
}

// Rows [[1], [2, 3]] and [[1, 2], [3]] hold the same values in the same
// number of inner rows.
TEST(HashRowsTest, nestedJaggedRowHashesInnerLengths) {
  const auto nestedRow =
      [](const std::vector<int64_t>& innerOffsets) -> TensorPtr {
    const auto inner = std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(at::tensor({1, 2, 3}, at::kLong), 0),
        at::tensor(innerOffsets, at::kLong));
    return std::make_shared<JaggedTensor>(
        inner, at::tensor(std::vector<int64_t>{0}, at::kLong));
  };

  EXPECT_NE(hashRow(nestedRow({0, 1})), hashRow(nestedRow({0, 2})));
}

// The constructor does not check that the offsets stay within the values.
TEST(HashRowsTest, jaggedRowBeyondItsValuesFails) {
  const JaggedTensor jagged(
      std::make_shared<DenseTensor>(at::tensor({1, 2}, at::kLong), 0),
      at::tensor({0, 3}, at::kLong));

  EXPECT_THROW((void)jagged.hashRows(), Error);
}

// Each row holds a list of embeddings; the second row's are wider, so the
// batch pads the first row's embeddings.
TEST(HashRowsTest, jaggedEmbeddingRowIgnoresPaddingToWiderRows) {
  const auto embeddings = [](at::Tensor values) -> TensorPtr {
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(std::move(values), 0),
        at::tensor(std::vector<int64_t>{0}, at::kLong));
  };
  expectRowHashesIgnoreBatching(
      {embeddings(at::tensor({1.0f, 2.0f, 3.0f, 4.0f}).reshape({2, 2})),
       embeddings(at::tensor({5.0f, 6.0f, 7.0f}).reshape({1, 3}))});
}

TEST(HashRowsTest, weightedRowHashesIdsAndWeights) {
  const auto weightedRow = [](const std::vector<int64_t>& ids,
                              const std::vector<float>& weights) -> TensorPtr {
    const auto count = static_cast<int64_t>(ids.size());
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseWeightedTensor>(
            at::tensor(ids, at::kLong).reshape({count}),
            at::tensor(weights).reshape({count}),
            0),
        at::tensor(std::vector<int64_t>{0}, at::kLong));
  };
  expectRowHashesIgnoreBatching(
      {weightedRow({1, 2}, {0.5, 1.0}),
       weightedRow({1, 2}, {0.5, 2.0}),
       weightedRow({3}, {1.0})});
}

// Both batches hold the rows [1, 2], [3], [1, 2], with their unique values in
// different orders.
TEST(HashRowsTest, dedupRowHashesTheValueItPointsTo) {
  const auto uniqueValues =
      [](const std::vector<int64_t>& values,
         const std::vector<int64_t>& offsets) -> TensorPtr {
    const auto count = static_cast<int64_t>(values.size());
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(
            at::tensor(values, at::kLong).reshape({count}), 0),
        at::tensor(offsets, at::kLong));
  };
  const TensorPtr batch = std::make_shared<DedupTensor>(
      uniqueValues({1, 2, 3}, {0, 2}), at::tensor({0, 1, 0}, at::kLong));
  const TensorPtr reordered = std::make_shared<DedupTensor>(
      uniqueValues({3, 1, 2}, {0, 1}), at::tensor({1, 0, 1}, at::kLong));

  EXPECT_EQ(batch->hashRows(), reordered->hashRows());
  EXPECT_EQ(
      batch->hashRows(),
      (std::vector<uint64_t>{
          hashRow(batch->slice(0, 1)),
          hashRow(batch->slice(1, 1)),
          hashRow(batch->slice(2, 1))}));
  EXPECT_NE(hashRow(batch->slice(0, 1)), hashRow(batch->slice(1, 1)));
}

TEST(HashRowsTest, dedupIndexOutOfRangeFails) {
  const auto dedup = [](int64_t index) {
    return DedupTensor(
        std::make_shared<DenseTensor>(at::tensor({1}, at::kLong), 0),
        at::tensor({index}, at::kLong));
  };

  EXPECT_THROW((void)dedup(1).hashRows(), Error);
  EXPECT_THROW((void)dedup(-1).hashRows(), Error);
}

TEST(HashRowsTest, dictRowHashesKeysAndValues) {
  const auto dictRow = [](const std::vector<int64_t>& first,
                          const std::vector<float>& second) -> TensorPtr {
    return std::make_shared<DictIntTensor>(std::vector<DictIntTensor::TEntry>{
        {10, jaggedRow(first)}, {20, denseRow(second)}});
  };
  expectRowHashesIgnoreBatching(
      {dictRow({1, 2}, {1.0}), dictRow({1, 2}, {2.0, 3.0}), dictRow({}, {})});
}

TEST(HashRowsTest, stringKeyedDictRowHashesKeys) {
  const auto dictRow = [](std::string key) -> TensorPtr {
    return std::make_shared<DictStringTensor>(
        std::vector<DictStringTensor::TEntry>{
            {std::move(key), jaggedRow({1})}});
  };

  EXPECT_NE(hashRow(dictRow("a")), hashRow(dictRow("b")));
}

TEST(HashRowsTest, listRowHashesElements) {
  const auto listRow = [](const std::vector<int64_t>& first,
                          const std::vector<int64_t>& second) -> TensorPtr {
    return std::make_shared<ListTensor>(
        std::vector<TensorPtr>{jaggedRow(first), jaggedRow(second)});
  };
  expectRowHashesIgnoreBatching(
      {listRow({1}, {2, 3}), listRow({2, 3}, {1}), listRow({}, {})});
}

TEST(HashRowsTest, listElementWithoutRowPerListRowFails) {
  // Two list rows over a three-row element.
  const ListTensor list(
      std::vector<TensorPtr>{
          std::make_shared<DenseTensor>(at::tensor({1.0f, 2.0f, 3.0f}), 0)},
      /*batchSize=*/2);

  EXPECT_THROW((void)list.hashRows(), Error);
}

TEST(HashRowsTest, keyedJaggedRowHashesKeysAndValues) {
  const auto keyedJaggedRow =
      [](const std::vector<int64_t>& first,
         const std::vector<int64_t>& second) -> TensorPtr {
    std::vector<int64_t> values{first};
    values.insert(values.end(), second.begin(), second.end());
    const auto count = static_cast<int64_t>(values.size());
    return std::make_shared<KeyedJaggedTensor>(
        std::vector<std::string>{"a", "b"},
        at::tensor(
            std::vector<int64_t>{
                static_cast<int64_t>(first.size()),
                static_cast<int64_t>(second.size())},
            at::kLong)
            .reshape({2, 1}),
        std::make_shared<DenseTensor>(
            at::tensor(values, at::kLong).reshape({count}), 0));
  };
  expectRowHashesIgnoreBatching(
      {keyedJaggedRow({1}, {2, 3}),
       keyedJaggedRow({1, 2}, {3}),
       keyedJaggedRow({}, {})});
}

TEST(HashRowsTest, keyedJaggedRowHashesKeys) {
  const auto keyedJaggedRow = [](std::string key) -> TensorPtr {
    return std::make_shared<KeyedJaggedTensor>(
        std::vector<std::string>{std::move(key)},
        at::tensor(std::vector<int64_t>{1}, at::kLong).reshape({1, 1}),
        std::make_shared<DenseTensor>(at::tensor({1}, at::kLong), 0));
  };

  EXPECT_NE(hashRow(keyedJaggedRow("a")), hashRow(keyedJaggedRow("b")));
}

TEST(HashRowsTest, genericNonTensorRowHashesItsValue) {
  expectRowHashesIgnoreBatching(
      {genericRow(std::string("a")),
       genericRow(std::string("bc")),
       genericRow(std::string(""))});
}

// The int 1 and the string "1" are different values.
TEST(HashRowsTest, genericNonTensorRowHashesTheKindOfItsValue) {
  expectRowHashesIgnoreBatching(
      {genericRow(int64_t{1}),
       genericRow(1.0),
       genericRow(true),
       genericRow(std::string("1")),
       genericRow(c10::IValue()),
       genericRow(c10::ivalue::Tuple::create({int64_t{1}})),
       genericRow(c10::List<int64_t>({1}))});
}

TEST(HashRowsTest, genericNonTensorDictRowIgnoresEntryOrder) {
  const auto dictRow =
      [](const std::vector<std::pair<std::string, int64_t>>& entries) {
        c10::Dict<std::string, int64_t> dict;
        for (const auto& [key, value] : entries) {
          dict.insert(key, value);
        }
        return genericRow(dict);
      };

  EXPECT_EQ(
      hashRow(dictRow({{"a", 1}, {"b", 2}})),
      hashRow(dictRow({{"b", 2}, {"a", 1}})));
  EXPECT_NE(
      hashRow(dictRow({{"a", 1}, {"b", 2}})),
      hashRow(dictRow({{"a", 1}, {"b", 3}})));
}

// A tensor in an IValue hashes its dtype, sizes and data, not its layout.
TEST(HashRowsTest, genericNonTensorTensorRowHashesItsData) {
  const auto everyOther = at::tensor({1, 0, 2, 0}, at::kLong).slice(0, 0, 4, 2);

  EXPECT_EQ(
      hashRow(genericRow(at::tensor({1, 2}, at::kLong))),
      hashRow(genericRow(everyOther)));
  expectRowHashesIgnoreBatching(
      {genericRow(at::tensor({1, 2}, at::kLong)),
       genericRow(at::tensor({1, 3}, at::kLong)),
       genericRow(at::tensor({1, 2}, at::kInt)),
       genericRow(at::tensor({1, 2}, at::kLong).reshape({2, 1}))});
}

TEST(HashRowsTest, genericNonTensorRowOfOtherKindFails) {
  const auto deviceRow = genericRow(c10::Device(c10::kCPU));

  EXPECT_THROW((void)deviceRow->hashRows(), Error);
}

// START_END_OFFSET rows hold positions in the batch, not values.
TEST(HashRowsTest, startEndOffsetFails) {
  const StartEndOffsetTensor offsets(
      at::tensor({0, 2}, at::kLong).reshape({1, 2}));

  EXPECT_THROW((void)offsets.hashRows(), Error);
}

} // namespace
} // namespace facebook::a11
