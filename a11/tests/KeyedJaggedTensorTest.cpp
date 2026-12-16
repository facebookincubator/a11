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

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

TensorPtr makeValues(at::Tensor tensor) {
  return std::make_shared<DenseTensor>(std::move(tensor), 0);
}

TensorPtr makeWeightedValues(at::Tensor tensor, at::Tensor weights) {
  return std::make_shared<DenseWeightedTensor>(
      std::move(tensor), std::move(weights), 0);
}

// --- Construction ---

TEST(KeyedJaggedTensorTest, construction) {
  auto values = makeValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 1, 1}, at::kInt).reshape({2, 2});
  std::vector<std::string> keys = {"f0", "f1"};

  KeyedJaggedTensor jst(keys, lengths, values);

  EXPECT_EQ(jst.numKeys(), 2);
  EXPECT_EQ(jst.batchSize(), 2);
  EXPECT_EQ(jst.keys(), keys);
  EXPECT_TRUE(jst.lengths().equal(lengths));
  EXPECT_EQ(jst.values(), values);
}

TEST(KeyedJaggedTensorTest, constructionFromFlat1DLengths) {
  auto values = makeValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 1, 1}, at::kInt);
  std::vector<std::string> keys = {"f0", "f1"};

  KeyedJaggedTensor jst(keys, lengths, values);

  EXPECT_EQ(jst.lengths().dim(), 2);
  EXPECT_EQ(jst.lengths().size(0), 2);
  EXPECT_EQ(jst.lengths().size(1), 2);
}

TEST(KeyedJaggedTensorTest, constructionInferredShape) {
  auto values = makeValues(at::tensor({10, 20, 30}, at::kLong));
  auto lengths = at::tensor({2, 1}, at::kInt).reshape({1, 2});
  std::vector<std::string> keys = {"f0"};

  KeyedJaggedTensor jst(keys, lengths, values);

  const auto* shape = as<const KeyedJaggedShape>(jst.shape().get());
  const auto* valShape = as<const DenseShape>(shape->childAt(0).get());
  EXPECT_EQ(valShape->numDimensions(), 1);
}

TEST(KeyedJaggedTensorTest, constructionWeighted) {
  auto values = makeWeightedValues(
      at::tensor({10, 20, 30}, at::kLong), at::tensor({1.0f, 2.0f, 3.0f}));
  auto lengths = at::tensor({2, 1}, at::kInt).reshape({1, 2});
  std::vector<std::string> keys = {"f0"};

  KeyedJaggedTensor jst(keys, lengths, values);

  EXPECT_TRUE(is<DenseWeightedTensor>(jst.values().get()));
}

TEST(KeyedJaggedTensorTest, emptyNoKeys) {
  auto values = makeValues(at::zeros({0}, at::kLong));
  auto lengths = at::zeros({0}, at::kInt);
  std::vector<std::string> keys = {};

  KeyedJaggedTensor jst(keys, lengths, values);

  EXPECT_EQ(jst.numKeys(), 0);
  EXPECT_EQ(jst.batchSize(), 0);
}

TEST(KeyedJaggedTensorTest, emptyBatch) {
  auto values = makeValues(at::zeros({0}, at::kLong));
  auto lengths = at::zeros({2, 0}, at::kInt);
  std::vector<std::string> keys = {"f0", "f1"};

  KeyedJaggedTensor jst(keys, lengths, values);

  EXPECT_EQ(jst.numKeys(), 2);
  EXPECT_EQ(jst.batchSize(), 0);
}

// Lengths of shape [0, B] are B rows without features.
TEST(KeyedJaggedTensorTest, noKeysKeepsRows) {
  KeyedJaggedTensor jst(
      {}, at::zeros({0, 3}, at::kLong), makeValues(at::zeros({0}, at::kLong)));

  EXPECT_EQ(jst.numKeys(), 0);
  EXPECT_EQ(jst.batchSize(), 3);
}

// --- Validation ---

TEST(KeyedJaggedTensorTest, nullValuesThrows) {
  auto lengths = at::tensor({1}, at::kInt).reshape({1, 1});
  EXPECT_THROW(KeyedJaggedTensor({"f0"}, lengths, nullptr), a11::Error);
}

TEST(KeyedJaggedTensorTest, lengthsMismatchThrows) {
  auto values = makeValues(at::tensor({10, 20, 30}, at::kLong));
  auto lengths = at::tensor({1, 1}, at::kInt).reshape({1, 2});

  EXPECT_THROW(KeyedJaggedTensor({"f0"}, lengths, values), a11::Error);
}

TEST(KeyedJaggedTensorTest, keyCountMismatchThrows) {
  auto values = makeValues(at::tensor({10, 20}, at::kLong));
  auto lengths = at::tensor({1, 1}, at::kInt).reshape({2, 1});

  EXPECT_THROW(KeyedJaggedTensor({"f0"}, lengths, values), a11::Error);
}

// --- Accessors ---

TEST(KeyedJaggedTensorTest, lengthPerKey) {
  auto values = makeValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 1, 1}, at::kInt).reshape({2, 2});
  KeyedJaggedTensor jst({"f0", "f1"}, lengths, values);

  auto lpk = jst.lengthPerKey();
  auto expected = at::tensor({3, 2}, at::kLong);
  EXPECT_TRUE(lpk.equal(expected));
}

TEST(KeyedJaggedTensorTest, lengthPerKeyAsListMatchesTensorForm) {
  auto values = makeValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 1, 1}, at::kInt).reshape({2, 2});
  KeyedJaggedTensor jst({"f0", "f1"}, lengths, values);

  EXPECT_EQ(lengthPerKeyAsList(jst).vec(), std::vector<int64_t>({3, 2}));
}

TEST(KeyedJaggedTensorTest, lengthPerKeyAsListWithNoKeysIsEmpty) {
  auto values = makeValues(at::zeros({0}, at::kLong));
  KeyedJaggedTensor jst({}, at::zeros({0}, at::kInt), values);

  EXPECT_TRUE(lengthPerKeyAsList(jst).empty());
}

TEST(KeyedJaggedTensorTest, flatLengths) {
  auto values = makeValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 1, 1}, at::kInt).reshape({2, 2});
  KeyedJaggedTensor jst({"f0", "f1"}, lengths, values);

  auto flat = jst.flatLengths();
  auto expected = at::tensor({2, 1, 1, 1}, at::kInt);
  EXPECT_TRUE(flat.equal(expected));
}

// --- Int64 lengths ---

TEST(KeyedJaggedTensorTest, constructionInt64Lengths) {
  auto values = makeValues(at::tensor({10, 20, 30}, at::kLong));
  auto lengths = at::tensor({2, 1}, at::kLong).reshape({1, 2});
  KeyedJaggedTensor jst({"f0"}, lengths, values);

  EXPECT_EQ(jst.batchSize(), 2);
  EXPECT_EQ(jst.lengths().scalar_type(), at::kLong);
}

TEST(KeyedJaggedTensorTest, catMixedLengthsDtype) {
  auto values1 = makeValues(at::tensor({10, 20, 30}, at::kLong));
  auto lengths1 = at::tensor({2, 1}, at::kInt).reshape({1, 2});
  auto jst1 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0"}, lengths1, values1);

  auto values2 = makeValues(at::tensor({40, 50}, at::kLong));
  auto lengths2 = at::tensor({1, 1}, at::kLong).reshape({1, 2});
  auto jst2 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0"}, lengths2, values2);

  auto result = jst1->cat(jst2);
  const auto* rs = as<const KeyedJaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 4);
  const auto* rv = as<const DenseTensor>(rs->values().get());
  EXPECT_TRUE(rv->tensor().equal(at::tensor({10, 20, 30, 40, 50}, at::kLong)));
}

// --- Cat ---

TEST(KeyedJaggedTensorTest, cat) {
  // jst1: 2 features, 2 batch
  //   f0: [10, 20] [30]     -> lengths [2, 1]
  //   f1: [40]     [50, 60] -> lengths [1, 2]
  auto values1 = makeValues(at::tensor({10, 20, 30, 40, 50, 60}, at::kLong));
  auto lengths1 = at::tensor({2, 1, 1, 2}, at::kInt).reshape({2, 2});
  auto jst1 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0", "f1"}, lengths1, values1);

  // jst2: 2 features, 1 batch
  //   f0: [70]  -> lengths [1]
  //   f1: []    -> lengths [0]
  auto values2 = makeValues(at::tensor({70}, at::kLong));
  auto lengths2 = at::tensor({1, 0}, at::kInt).reshape({2, 1});
  auto jst2 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0", "f1"}, lengths2, values2);

  auto result = jst1->cat(jst2);
  const auto* rs = as<const KeyedJaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 3);
  EXPECT_EQ(rs->numKeys(), 2);

  auto expectedLengths =
      at::tensor({2, 1, 1, 1, 2, 0}, at::kInt).reshape({2, 3});
  EXPECT_TRUE(rs->lengths().equal(expectedLengths));

  // Values repacked by feature: f0=[10,20,30,70], f1=[40,50,60]
  const auto* rv = as<const DenseTensor>(rs->values().get());
  auto expectedValues = at::tensor({10, 20, 30, 70, 40, 50, 60}, at::kLong);
  EXPECT_TRUE(rv->tensor().equal(expectedValues));
}

TEST(KeyedJaggedTensorTest, catSpan) {
  auto make = [](std::vector<int64_t> vals, std::vector<int32_t> lens) {
    auto values = makeValues(at::tensor(vals, at::kLong));
    auto lengths = at::tensor(lens, at::kInt)
                       .reshape({1, static_cast<int64_t>(lens.size())});
    return std::make_shared<KeyedJaggedTensor>(
        std::vector<std::string>{"f0"}, lengths, values);
  };

  auto jst1 = make({10, 20}, {2});
  auto jst2 = make({30}, {1});
  auto jst3 = make({40, 50}, {2});

  std::vector<TensorPtr> others = {jst2, jst3};
  auto result = jst1->cat(std::span<const TensorPtr>(others));
  const auto* rs = as<const KeyedJaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 3);
  const auto* rv = as<const DenseTensor>(rs->values().get());
  EXPECT_TRUE(rv->tensor().equal(at::tensor({10, 20, 30, 40, 50}, at::kLong)));
}

TEST(KeyedJaggedTensorTest, catKeyMismatchThrows) {
  auto values = makeValues(at::tensor({10}, at::kLong));
  auto lengths = at::tensor({1}, at::kInt).reshape({1, 1});

  auto jst1 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0"}, lengths, values);
  auto jst2 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f1"}, lengths, values);

  EXPECT_THROW(jst1->cat(jst2), a11::Error);
}

TEST(KeyedJaggedTensorTest, catWeighted) {
  auto values1 = makeWeightedValues(
      at::tensor({10, 20}, at::kLong), at::tensor({1.0f, 2.0f}));
  auto lengths1 = at::tensor({2}, at::kInt).reshape({1, 1});
  auto jst1 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0"}, lengths1, values1);

  auto values2 =
      makeWeightedValues(at::tensor({30}, at::kLong), at::tensor({3.0f}));
  auto lengths2 = at::tensor({1}, at::kInt).reshape({1, 1});
  auto jst2 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0"}, lengths2, values2);

  auto result = jst1->cat(jst2);
  const auto* rs = as<const KeyedJaggedTensor>(result.get());
  const auto* rv = as<const DenseWeightedTensor>(rs->values().get());

  EXPECT_TRUE(rv->tensor().equal(at::tensor({10, 20, 30}, at::kLong)));
  EXPECT_TRUE(rv->weights().equal(at::tensor({1.0f, 2.0f, 3.0f})));
}

TEST(KeyedJaggedTensorTest, catNoKeysAddsRows) {
  auto make = [](int64_t rows) {
    return std::make_shared<KeyedJaggedTensor>(
        std::vector<std::string>{},
        at::zeros({0, rows}, at::kLong),
        makeValues(at::zeros({0}, at::kLong)));
  };
  std::vector<TensorPtr> others = {make(3), make(1)};

  auto result = make(2)->cat(std::span<const TensorPtr>(others));

  const auto* rs = as<const KeyedJaggedTensor>(result.get());
  EXPECT_EQ(rs->numKeys(), 0);
  EXPECT_EQ(rs->batchSize(), 6);
}

// --- Slice ---

TEST(KeyedJaggedTensorTest, slice) {
  // 2 features, 3 batch
  //   f0: [10, 20] [30] [40, 50] -> lengths [2, 1, 2]
  //   f1: [60]     []   [70]     -> lengths [1, 0, 1]
  auto values = makeValues(at::tensor({10, 20, 30, 40, 50, 60, 70}, at::kLong));
  auto lengths = at::tensor({2, 1, 2, 1, 0, 1}, at::kInt).reshape({2, 3});
  auto jst = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0", "f1"}, lengths, values);

  // Slice batch [1, 2) -> batch element at index 1
  auto result = jst->slice(1, 1);
  const auto* rs = as<const KeyedJaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 1);
  EXPECT_EQ(rs->numKeys(), 2);

  auto expectedLengths = at::tensor({1, 0}, at::kInt).reshape({2, 1});
  EXPECT_TRUE(rs->lengths().equal(expectedLengths));

  const auto* rv = as<const DenseTensor>(rs->values().get());
  auto expectedValues = at::tensor({30}, at::kLong);
  EXPECT_TRUE(rv->tensor().equal(expectedValues));
}

TEST(KeyedJaggedTensorTest, sliceFullRange) {
  auto values = makeValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 1, 1}, at::kInt).reshape({2, 2});
  auto jst = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0", "f1"}, lengths, values);

  auto result = jst->slice(0, 2);
  const auto* rs = as<const KeyedJaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 2);
  const auto* rv = as<const DenseTensor>(rs->values().get());
  EXPECT_TRUE(rv->tensor().equal(at::tensor({10, 20, 30, 40, 50}, at::kLong)));
}

TEST(KeyedJaggedTensorTest, sliceEmpty) {
  auto values = makeValues(at::tensor({10, 20, 30}, at::kLong));
  auto lengths = at::tensor({2, 1}, at::kInt).reshape({1, 2});
  auto jst = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0"}, lengths, values);

  auto result = jst->slice(0, 0);
  const auto* rs = as<const KeyedJaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 0);
  EXPECT_EQ(rs->values()->batchSize(), 0);
}

TEST(KeyedJaggedTensorTest, sliceNegativeStart) {
  auto values = makeValues(at::tensor({10, 20, 30}, at::kLong));
  auto lengths = at::tensor({1, 1, 1}, at::kInt).reshape({1, 3});
  auto jst = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"f0"}, lengths, values);

  auto result = jst->slice(-1, 1);
  const auto* rs = as<const KeyedJaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 1);
  const auto* rv = as<const DenseTensor>(rs->values().get());
  EXPECT_TRUE(rv->tensor().equal(at::tensor({30}, at::kLong)));
}

TEST(KeyedJaggedTensorTest, sliceNoKeys) {
  KeyedJaggedTensor jst(
      {}, at::zeros({0, 5}, at::kLong), makeValues(at::zeros({0}, at::kLong)));

  auto result = jst.slice(1, 3);

  EXPECT_EQ(as<const KeyedJaggedTensor>(result.get())->batchSize(), 3);
}

TEST(KeyedJaggedTensorTest, sliceAllZeroLengthsInWindow) {
  // Middle row is empty across all features; slicing it yields empty values.
  auto values = makeValues(at::tensor({10, 20, 30, 40}, at::kLong));
  auto lengths = at::tensor({1, 0, 1, 1, 0, 1}, at::kInt).reshape({2, 3});
  KeyedJaggedTensor kjt({"f0", "f1"}, lengths, values);

  auto sliced = kjt.slice(1, 1);
  const auto* result = as<const KeyedJaggedTensor>(sliced.get());

  EXPECT_EQ(result->batchSize(), 1);
  EXPECT_TRUE(
      result->lengths().equal(at::tensor({0, 0}, at::kInt).reshape({2, 1})));
  EXPECT_EQ(result->values()->batchSize(), 0);
}

TEST(KeyedJaggedTensorTest, sliceWeightedAndReslice) {
  // 3 features, 4 rows; some features are empty in the sliced window.
  //   f0: [1, 2], [], [3], [4]
  //   f1: [], [], [], [5]
  //   f2: [6], [7, 8], [], [9]
  auto values = makeWeightedValues(
      at::tensor({1, 2, 3, 4, 5, 6, 7, 8, 9}, at::kInt),
      at::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f}));
  auto lengths = at::tensor({2, 0, 1, 1, 0, 0, 0, 1, 1, 2, 0, 1}, at::kInt)
                     .reshape({3, 4});
  KeyedJaggedTensor kjt({"f0", "f1", "f2"}, lengths, values);

  // Slice rows [1, 4), then re-slice the strided lengths view to rows [1, 3).
  auto outer = kjt.slice(1, 3);
  auto inner = outer->slice(0, 2);
  const auto* result = as<const KeyedJaggedTensor>(inner.get());

  EXPECT_EQ(result->batchSize(), 2);
  EXPECT_TRUE(result->lengths().equal(
      at::tensor({0, 1, 0, 0, 2, 0}, at::kInt).reshape({3, 2})));
  const auto* weighted = as<const DenseWeightedTensor>(result->values().get());
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({3, 7, 8}, at::kInt)));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({0.3f, 0.7f, 0.8f})));
}

TEST(KeyedJaggedTensorTest, sliceManyKeysRoundTripsWithCat) {
  constexpr int64_t kNumKeys = 64;
  constexpr int64_t kBatchSize = 5;
  std::vector<std::string> keys;
  keys.reserve(kNumKeys);
  std::vector<int64_t> lengthData;
  lengthData.reserve(kNumKeys * kBatchSize);
  std::vector<int64_t> valueData;
  int64_t nextValue = 1;
  for (int64_t f = 0; f < kNumKeys; ++f) {
    keys.push_back("f" + std::to_string(f));
    for (int64_t r = 0; r < kBatchSize; ++r) {
      const int64_t len = (f + r) % 3;
      lengthData.push_back(len);
      for (int64_t i = 0; i < len; ++i) {
        valueData.push_back(nextValue++);
      }
    }
  }
  KeyedJaggedTensor kjt(
      std::move(keys),
      at::tensor(lengthData, at::kLong).reshape({kNumKeys, kBatchSize}),
      makeValues(at::tensor(valueData, at::kLong)));

  auto left = kjt.slice(0, 2);
  auto right = kjt.slice(2, 3);
  auto merged = left->cat(right);
  const auto* result = as<const KeyedJaggedTensor>(merged.get());

  EXPECT_TRUE(result->lengths().equal(kjt.lengths()));
  EXPECT_TRUE(
      as<const DenseTensor>(result->values().get())
          ->tensor()
          .equal(as<const DenseTensor>(kjt.values().get())->tensor()));
}

// --- Serialization ---

TEST(KeyedJaggedTensorTest, toIValueRoundTrip) {
  auto values = makeValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 1, 1}, at::kInt).reshape({2, 2});
  KeyedJaggedTensor jst({"f0", "f1"}, lengths, values);

  auto ivalue = jst.toIValue();

  auto tuple = ivalue.toTuple();
  const auto& elements = tuple->elements();
  EXPECT_EQ(elements[0].toStringRef(), kKeyedJaggedTag);

  auto keys = elements[1].toListRef();
  EXPECT_EQ(keys.size(), 2);
  EXPECT_EQ(keys[0].toStringRef(), "f0");
  EXPECT_EQ(keys[1].toStringRef(), "f1");
}

// --- toString ---

TEST(KeyedJaggedTensorTest, toStringOutput) {
  auto values = makeValues(at::tensor({10, 20, 30}, at::kLong));
  auto lengths = at::tensor({2, 1}, at::kInt).reshape({1, 2});
  KeyedJaggedTensor jst({"f0"}, lengths, values);

  auto str = jst.toString();
  EXPECT_NE(str.find("KeyedJaggedTensor"), std::string::npos);
  EXPECT_NE(str.find("numKeys=1"), std::string::npos);
  EXPECT_NE(str.find("batchSize=2"), std::string::npos);
}

// --- estimatedMemorySize ---

TEST(KeyedJaggedTensorTest, estimatedMemorySize) {
  auto values = makeValues(at::tensor({10, 20, 30}, at::kLong));
  auto lengths = at::tensor({2, 1}, at::kInt).reshape({1, 2});
  KeyedJaggedTensor jst({"f0"}, lengths, values);

  auto size = jst.estimatedMemorySize();
  EXPECT_GT(size, 0);
  EXPECT_GE(
      size,
      static_cast<int64_t>(3 * sizeof(int64_t) + 2 * sizeof(int32_t) + 2));
}

TEST(KeyedJaggedTensorTest, sliceManyKeysDenseEmbeddingAndWeighted) {
  constexpr int64_t kNumKeys = 256;
  constexpr int64_t kBatchSize = 8;
  constexpr int64_t kSliceStart = 2;
  constexpr int64_t kSliceLen = 4;

  std::vector<std::string> keys;
  keys.reserve(kNumKeys);
  std::vector<int32_t> lengthsData(kNumKeys * kBatchSize);
  std::vector<int64_t> valuesData;
  std::vector<float> weightsData;
  std::vector<int64_t> expectedValuesData;
  std::vector<float> expectedWeightsData;

  for (int64_t f = 0; f < kNumKeys; ++f) {
    keys.push_back("k" + std::to_string(f));
    for (int64_t b = 0; b < kBatchSize; ++b) {
      const bool inWindow = b >= kSliceStart && b < kSliceStart + kSliceLen;
      int32_t len = static_cast<int32_t>((f + b) % 4);
      if (f % 5 == 0) {
        len = 0; // Empty everywhere.
      } else if (f % 7 == 3) {
        len = inWindow ? 0 : 2; // Values only outside the window.
      }
      lengthsData[f * kBatchSize + b] = len;
      for (int32_t k = 0; k < len; ++k) {
        const int64_t val = f * 1000 + b * 10 + k;
        const float weight = static_cast<float>(f + b + k) * 0.5f;
        valuesData.push_back(val);
        weightsData.push_back(weight);
        if (inWindow) {
          expectedValuesData.push_back(val);
          expectedWeightsData.push_back(weight);
        }
      }
    }
  }

  const auto lengthsInt32 =
      at::tensor(lengthsData, at::kInt).reshape({kNumKeys, kBatchSize});
  const auto expectedValues = at::tensor(expectedValuesData, at::kLong);
  const auto expectedWeights = at::tensor(expectedWeightsData, at::kFloat);

  // 1D DenseTensor values (int32 & int64 lengths, including negative start).
  for (auto dtype : {at::kInt, at::kLong}) {
    auto values =
        std::make_shared<DenseTensor>(at::tensor(valuesData, at::kLong), 0);
    auto kjt = std::make_shared<KeyedJaggedTensor>(
        keys, lengthsInt32.to(dtype), values);
    auto sliced = kjt->slice(kSliceStart, kSliceLen);
    const auto* slicedKjt = as<const KeyedJaggedTensor>(sliced.get());
    EXPECT_EQ(slicedKjt->numKeys(), kNumKeys);
    EXPECT_EQ(slicedKjt->batchSize(), kSliceLen);
    EXPECT_TRUE(slicedKjt->lengths().equal(
        lengthsInt32.narrow(1, kSliceStart, kSliceLen).to(dtype)));
    EXPECT_TRUE(
        as<const DenseTensor>(slicedKjt->values().get())
            ->tensor()
            .equal(expectedValues));

    auto negSliced = kjt->slice(kSliceStart - kBatchSize, kSliceLen);
    EXPECT_TRUE(
        as<const DenseTensor>(
            as<const KeyedJaggedTensor>(negSliced.get())->values().get())
            ->tensor()
            .equal(expectedValues));
  }

  // 2D [V, 3] embedding DenseTensor values.
  {
    auto emb2D = at::tensor(valuesData, at::kLong).unsqueeze(1).repeat({1, 3});
    auto expectedEmb2D = expectedValues.unsqueeze(1).repeat({1, 3});
    auto kjt = std::make_shared<KeyedJaggedTensor>(
        keys, lengthsInt32, std::make_shared<DenseTensor>(emb2D, 0));
    auto sliced = kjt->slice(kSliceStart, kSliceLen);
    EXPECT_TRUE(
        as<const DenseTensor>(
            as<const KeyedJaggedTensor>(sliced.get())->values().get())
            ->tensor()
            .equal(expectedEmb2D));
  }

  // DenseWeightedTensor values (single flat N-way cat path).
  {
    auto weightedValues = std::make_shared<DenseWeightedTensor>(
        at::tensor(valuesData, at::kLong),
        at::tensor(weightsData, at::kFloat),
        0);
    auto kjt =
        std::make_shared<KeyedJaggedTensor>(keys, lengthsInt32, weightedValues);
    auto sliced = kjt->slice(kSliceStart, kSliceLen);
    const auto* slicedWeighted = as<const DenseWeightedTensor>(
        as<const KeyedJaggedTensor>(sliced.get())->values().get());
    EXPECT_TRUE(slicedWeighted->tensor().equal(expectedValues));
    EXPECT_TRUE(slicedWeighted->weights().equal(expectedWeights));
  }
}

TEST(KeyedJaggedTensorTest, sliceRejectsNegativeLengths) {
  // Construction only checks that the lengths total the values' batch size.
  KeyedJaggedTensor kjt(
      {"f0"},
      at::tensor({2, -1, 1}, at::kInt).reshape({1, 3}),
      makeValues(at::tensor({10, 20}, at::kLong)));

  EXPECT_THROW(kjt.slice(0, 1), a11::Error);
}

} // namespace
} // namespace facebook::a11
