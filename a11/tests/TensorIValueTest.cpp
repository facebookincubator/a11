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

#include <ATen/ATen.h>
#include <gtest/gtest.h>
#include <torch/custom_class.h>

#include "a11/Casts.h"
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/TensorIValue.h"
#include "a11/TorchBindUtil.h"

namespace facebook::a11 {
namespace {

void expectQualifiedNameStartsWithPrefix(
    const c10::ClassTypePtr& type,
    const std::string& prefix) {
  ASSERT_NE(type, nullptr);
  ASSERT_TRUE(type->name());

  const auto qualifiedName = type->name()->qualifiedName();
  EXPECT_EQ(qualifiedName.rfind(prefix, 0), 0) << qualifiedName;
  EXPECT_GT(qualifiedName.size(), prefix.size()) << qualifiedName;
}

TEST(
    TorchBindUtilTest,
    serializedA11TorchBindClassPrefixMatchesRegisteredClasses) {
  const auto& prefix = serializedA11TorchBindClassPrefix();
  ASSERT_FALSE(prefix.empty());
  EXPECT_EQ(prefix.back(), '.');

  expectQualifiedNameStartsWithPrefix(
      c10::getCustomClassType<c10::intrusive_ptr<TensorIValue>>(), prefix);
  expectQualifiedNameStartsWithPrefix(
      c10::getCustomClassType<c10::intrusive_ptr<DenseMaskedTensorIValue>>(),
      prefix);
  expectQualifiedNameStartsWithPrefix(
      c10::getCustomClassType<c10::intrusive_ptr<DenseTensorIValue>>(), prefix);
  expectQualifiedNameStartsWithPrefix(
      c10::getCustomClassType<c10::intrusive_ptr<DenseWeightedTensorIValue>>(),
      prefix);
  expectQualifiedNameStartsWithPrefix(
      c10::getCustomClassType<c10::intrusive_ptr<JaggedTensorIValue>>(),
      prefix);
  expectQualifiedNameStartsWithPrefix(
      c10::getCustomClassType<c10::intrusive_ptr<KeyedJaggedTensorIValue>>(),
      prefix);

  EXPECT_NE(torch::getCustomClass(prefix + "Tensor"), nullptr);
  EXPECT_NE(torch::getCustomClass(prefix + "DenseMaskedTensor"), nullptr);
  EXPECT_NE(torch::getCustomClass(prefix + "JaggedTensor"), nullptr);
  EXPECT_NE(torch::getCustomClass(prefix + "KeyedJaggedTensor"), nullptr);
}

c10::IValue makeDictTensorEntries(const std::string& key, c10::IValue value) {
  c10::impl::GenericDict entries(c10::StringType::get(), c10::AnyType::get());
  entries.insert(key, std::move(value));
  return entries;
}

c10::IValue makeDictIntTensorEntries(int64_t key, c10::IValue value) {
  c10::impl::GenericDict entries(c10::IntType::get(), c10::AnyType::get());
  entries.insert(key, std::move(value));
  return entries;
}

c10::IValue makeEmptyDictTensorEntries() {
  return c10::impl::GenericDict(c10::StringType::get(), c10::AnyType::get());
}

c10::IValue makeEmptyDictIntTensorEntries() {
  return c10::impl::GenericDict(c10::IntType::get(), c10::AnyType::get());
}

c10::IValue makeListTensorElements(std::vector<c10::IValue> values) {
  c10::impl::GenericList elements(c10::AnyType::get());
  elements.reserve(values.size());
  for (auto& value : values) {
    elements.push_back(std::move(value));
  }
  return elements;
}

c10::intrusive_ptr<ListTensorIValue> makeDedupValueList(
    const at::Tensor& lengths,
    const at::Tensor& values) {
  return c10::make_intrusive<ListTensorIValue>(makeListTensorElements({
      c10::IValue(c10::make_intrusive<DenseTensorIValue>(lengths, 0)),
      c10::IValue(c10::make_intrusive<DenseTensorIValue>(values, 0)),
  }));
}

c10::intrusive_ptr<DedupTensorIValue> makeEventDedup(
    const at::Tensor& lengths,
    const at::Tensor& values,
    const at::Tensor& indices) {
  return c10::make_intrusive<DedupTensorIValue>(
      makeDedupValueList(lengths, values), indices);
}

// --- DenseMaskedTensor ---

TEST(DenseMaskedTensorTorchbindTest, createAndAccess) {
  auto data = at::randn({3, 4});
  auto mask = at::ones({3, 4}, at::kBool);
  auto dt = c10::make_intrusive<DenseMaskedTensorIValue>(data, mask, 0);

  EXPECT_TRUE(dt->tensor().equal(data));
  EXPECT_TRUE(dt->mask().equal(mask));
  EXPECT_EQ(dt->batchDimension(), 0);
}

TEST(DenseMaskedTensorTorchbindTest, batchDimension1) {
  auto data = at::randn({3, 4});
  auto mask = at::ones({3, 4}, at::kBool);
  auto dt = c10::make_intrusive<DenseMaskedTensorIValue>(data, mask, 1);

  EXPECT_EQ(dt->batchDimension(), 1);
}

TEST(DenseMaskedTensorTorchbindTest, negativeBatchDimensionThrows) {
  auto data = at::randn({3, 4});
  auto mask = at::ones({3, 4}, at::kBool);
  EXPECT_ANY_THROW(
      (void)c10::make_intrusive<DenseMaskedTensorIValue>(data, mask, -1));
}

TEST(DenseMaskedTensorTorchbindTest, implAccessor) {
  auto data = at::randn({3, 4});
  auto mask = at::ones({3, 4}, at::kBool);
  auto dt = c10::make_intrusive<DenseMaskedTensorIValue>(data, mask, 0);

  const a11::TensorPtr& tensorPtr = dt->a11Tensor();
  ASSERT_NE(tensorPtr, nullptr);

  auto dense =
      std::dynamic_pointer_cast<const a11::DenseMaskedTensor>(tensorPtr);
  ASSERT_NE(dense, nullptr);
  EXPECT_TRUE(dense->tensor().equal(data));
  EXPECT_TRUE(dense->mask().equal(mask));
}

TEST(DenseMaskedTensorTorchbindTest, catViaTensorBase) {
  auto data1 = at::randn({2, 4});
  auto mask1 = at::ones({2, 4}, at::kBool);
  auto dt1 = c10::make_intrusive<DenseMaskedTensorIValue>(data1, mask1, 0);

  auto data2 = at::randn({3, 4});
  auto mask2 = at::ones({3, 4}, at::kBool);
  auto dt2 = c10::make_intrusive<DenseMaskedTensorIValue>(data2, mask2, 0);

  a11::TensorPtr merged = dt1->a11Tensor()->cat(dt2->a11Tensor());

  auto mergedDense =
      std::dynamic_pointer_cast<const a11::DenseMaskedTensor>(merged);
  ASSERT_NE(mergedDense, nullptr);
  EXPECT_TRUE(mergedDense->tensor().equal(at::cat({data1, data2}, 0)));
  EXPECT_TRUE(mergedDense->mask().equal(at::cat({mask1, mask2}, 0)));
}

// --- DenseTensor ---

TEST(DenseTensorTorchbindTest, createAndAccess) {
  auto data = at::randn({5, 3});
  auto dt = c10::make_intrusive<DenseTensorIValue>(data, 0);

  EXPECT_TRUE(dt->tensor().equal(data));
  EXPECT_EQ(dt->batchDimension(), 0);
}

TEST(DenseTensorTorchbindTest, batchDimension1) {
  auto data = at::randn({2, 6});
  auto dt = c10::make_intrusive<DenseTensorIValue>(data, 1);

  EXPECT_EQ(dt->batchDimension(), 1);
}

TEST(DenseTensorTorchbindTest, negativeBatchDimensionThrows) {
  auto data = at::randn({3, 4});
  EXPECT_ANY_THROW((void)c10::make_intrusive<DenseTensorIValue>(data, -1));
}

TEST(DenseTensorTorchbindTest, implAccessor) {
  auto data = at::randn({5, 3});
  auto dt = c10::make_intrusive<DenseTensorIValue>(data, 0);

  const a11::TensorPtr& tensorPtr = dt->a11Tensor();
  ASSERT_NE(tensorPtr, nullptr);

  auto noMask = std::dynamic_pointer_cast<const a11::DenseTensor>(tensorPtr);
  ASSERT_NE(noMask, nullptr);
  EXPECT_TRUE(noMask->tensor().equal(data));
}

TEST(DenseTensorTorchbindTest, catViaTensorBase) {
  auto data1 = at::randn({2, 4});
  auto dt1 = c10::make_intrusive<DenseTensorIValue>(data1, 0);

  auto data2 = at::randn({3, 4});
  auto dt2 = c10::make_intrusive<DenseTensorIValue>(data2, 0);

  a11::TensorPtr merged = dt1->a11Tensor()->cat(dt2->a11Tensor());

  auto mergedNoMask = std::dynamic_pointer_cast<const a11::DenseTensor>(merged);
  ASSERT_NE(mergedNoMask, nullptr);
  EXPECT_TRUE(mergedNoMask->tensor().equal(at::cat({data1, data2}, 0)));
}

// --- JaggedTensor ---

TEST(JaggedTensorTorchbindTest, createAndAccess) {
  auto values = at::tensor({10, 20, 30, 40, 50}, at::kLong);
  // 2 rows: [10,20], [30,40,50]
  auto offsets = at::tensor({0, 2}, at::kInt);
  auto dense = c10::make_intrusive<DenseTensorIValue>(values, 0);
  auto st = c10::make_intrusive<JaggedTensorIValue>(dense, offsets);

  auto valuesOut = dynamic_cast<DenseTensorIValue*>(st->values().get());
  ASSERT_NE(valuesOut, nullptr);
  EXPECT_TRUE(valuesOut->tensor().equal(values));
  EXPECT_TRUE(st->offsets().equal(offsets));
}

TEST(JaggedTensorTorchbindTest, emptyRows) {
  // 3 rows: row0=[1], row1=[], row2=[2]
  auto values = at::tensor({1, 2}, at::kLong);
  auto offsets = at::tensor({0, 1, 1}, at::kInt);
  auto dense = c10::make_intrusive<DenseTensorIValue>(values, 0);
  auto st = c10::make_intrusive<JaggedTensorIValue>(dense, offsets);

  auto valuesOut = dynamic_cast<DenseTensorIValue*>(st->values().get());
  ASSERT_NE(valuesOut, nullptr);
  EXPECT_TRUE(valuesOut->tensor().equal(values));
  EXPECT_TRUE(st->offsets().equal(offsets));
}

TEST(JaggedTensorTorchbindTest, implAccessor) {
  auto values = at::tensor({1, 2, 3}, at::kLong);
  // 2 rows: [1,2], [3]
  auto offsets = at::tensor({0, 2}, at::kInt);
  auto dense = c10::make_intrusive<DenseTensorIValue>(values, 0);
  auto st = c10::make_intrusive<JaggedTensorIValue>(dense, offsets);

  const a11::TensorPtr& tensorPtr = st->a11Tensor();
  ASSERT_NE(tensorPtr, nullptr);

  auto jagged = std::dynamic_pointer_cast<const a11::JaggedTensor>(tensorPtr);
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(offsets));
}

TEST(JaggedTensorTorchbindTest, catViaTensorBase) {
  // st1: 2 rows: [1,2], [3]
  auto values1 = at::tensor({1, 2, 3}, at::kLong);
  auto offsets1 = at::tensor({0, 2}, at::kInt);
  auto dense1 = c10::make_intrusive<DenseTensorIValue>(values1, 0);
  auto st1 = c10::make_intrusive<JaggedTensorIValue>(dense1, offsets1);

  // st2: 1 row: [4,5]
  auto values2 = at::tensor({4, 5}, at::kLong);
  auto offsets2 = at::tensor({0}, at::kInt);
  auto dense2 = c10::make_intrusive<DenseTensorIValue>(values2, 0);
  auto st2 = c10::make_intrusive<JaggedTensorIValue>(dense2, offsets2);

  a11::TensorPtr merged = st1->a11Tensor()->cat(st2->a11Tensor());

  // Expected: 3 rows: [1,2], [3], [4,5]
  // values={1,2,3,4,5}, offsets={0,2,3}
  auto mergedJagged =
      std::dynamic_pointer_cast<const a11::JaggedTensor>(merged);
  ASSERT_NE(mergedJagged, nullptr);

  const auto expectedValues = at::tensor({1, 2, 3, 4, 5}, at::kLong);
  const auto expectedOffsets = at::tensor({0, 2, 3}, at::kInt);
  const auto* mergedValues =
      a11::as<const a11::DenseBaseTensor>(mergedJagged->values().get());
  ASSERT_NE(mergedValues, nullptr);
  EXPECT_TRUE(mergedValues->tensor().equal(expectedValues));
  EXPECT_TRUE(mergedJagged->offsets().equal(expectedOffsets));
}

// --- KeyedJaggedTensor ---

namespace {

// 2 keys x 2 rows. f0: [1,2], [3]. f1: [4], [5,6].
c10::intrusive_ptr<KeyedJaggedTensorIValue> makeTwoKeyKeyedJagged(
    at::Tensor values,
    at::Tensor lengths) {
  const c10::List<std::string> keys({"f0", "f1"});
  auto dense = c10::make_intrusive<DenseTensorIValue>(std::move(values), 0);
  return c10::make_intrusive<KeyedJaggedTensorIValue>(
      keys, std::move(lengths), c10::IValue(dense));
}

std::vector<std::string> toVector(const c10::List<std::string>& keys) {
  return std::vector<std::string>(keys.begin(), keys.end());
}

} // namespace

TEST(KeyedJaggedTensorTorchbindTest, createAndAccess) {
  auto values = at::tensor({1, 2, 3, 4, 5, 6}, at::kLong);
  auto flatLengths = at::tensor({2, 1, 1, 2}, at::kInt);
  auto kjt = makeTwoKeyKeyedJagged(values, flatLengths);

  const std::vector<std::string> expectedKeys{"f0", "f1"};
  EXPECT_EQ(toVector(kjt->keys()), expectedKeys);
  EXPECT_TRUE(kjt->flatLengths().equal(flatLengths));
  EXPECT_TRUE(kjt->lengths().equal(flatLengths.reshape({2, 2})));
  EXPECT_TRUE(kjt->lengthPerKey().equal(at::tensor({3, 3}, at::kLong)));

  auto* valuesOut = dynamic_cast<DenseTensorIValue*>(kjt->values().get());
  ASSERT_NE(valuesOut, nullptr);
  EXPECT_TRUE(valuesOut->tensor().equal(values));
}

TEST(KeyedJaggedTensorTorchbindTest, acceptsTwoDimensionalLengths) {
  auto values = at::tensor({1, 2, 3, 4, 5, 6}, at::kLong);
  auto kjt = makeTwoKeyKeyedJagged(
      values, at::tensor({2, 1, 1, 2}, at::kInt).reshape({2, 2}));

  EXPECT_TRUE(kjt->flatLengths().equal(at::tensor({2, 1, 1, 2}, at::kInt)));
}

TEST(KeyedJaggedTensorTorchbindTest, lengthsMismatchThrows) {
  auto values = at::tensor({1, 2, 3}, at::kLong);
  EXPECT_THROW(
      makeTwoKeyKeyedJagged(values, at::tensor({2, 1, 1, 2}, at::kInt)),
      a11::Error);
}

TEST(KeyedJaggedTensorTorchbindTest, implAccessor) {
  auto values = at::tensor({1, 2, 3, 4, 5, 6}, at::kLong);
  auto flatLengths = at::tensor({2, 1, 1, 2}, at::kInt);
  auto kjt = makeTwoKeyKeyedJagged(values, flatLengths);

  const a11::TensorPtr& tensorPtr = kjt->a11Tensor();
  ASSERT_NE(tensorPtr, nullptr);

  auto keyedJagged =
      std::dynamic_pointer_cast<const a11::KeyedJaggedTensor>(tensorPtr);
  ASSERT_NE(keyedJagged, nullptr);
  EXPECT_EQ(keyedJagged->numKeys(), 2);
  EXPECT_EQ(keyedJagged->batchSize(), 2);
}

TEST(KeyedJaggedTensorTorchbindTest, downcastThroughBase) {
  auto values = at::tensor({1, 2, 3, 4, 5, 6}, at::kLong);
  auto flatLengths = at::tensor({2, 1, 1, 2}, at::kInt);
  auto kjt = makeTwoKeyKeyedJagged(values, flatLengths);

  auto base = c10::make_intrusive<TensorIValue>(kjt->a11Tensor());
  EXPECT_TRUE(base->isKeyedJagged());
  EXPECT_FALSE(base->isSparse());
  EXPECT_TRUE(base->asKeyedJagged()->flatLengths().equal(flatLengths));
}

TEST(KeyedJaggedTensorTorchbindTest, catViaTensorBase) {
  // Batch 0: f0=[1,2],[3]  f1=[4],[5,6]
  auto first = makeTwoKeyKeyedJagged(
      at::tensor({1, 2, 3, 4, 5, 6}, at::kLong),
      at::tensor({2, 1, 1, 2}, at::kInt));
  // Batch 1: f0=[7]  f1=[8,9]
  auto second = makeTwoKeyKeyedJagged(
      at::tensor({7, 8, 9}, at::kLong), at::tensor({1, 2}, at::kInt));

  a11::TensorPtr merged = first->a11Tensor()->cat(second->a11Tensor());

  auto mergedKjt =
      std::dynamic_pointer_cast<const a11::KeyedJaggedTensor>(merged);
  ASSERT_NE(mergedKjt, nullptr);

  // Re-wrap so the assertions read the merged tensor back through the
  // torchbind accessors. KeyedJaggedTensor::cat itself is covered by
  // KeyedJaggedTensorTest.
  auto wrapped =
      c10::make_intrusive<KeyedJaggedTensorIValue>(std::move(mergedKjt));

  const std::vector<std::string> expectedKeys{"f0", "f1"};
  EXPECT_EQ(toVector(wrapped->keys()), expectedKeys);
  const auto expectedFlatLengths = at::tensor({2, 1, 1, 1, 2, 2}, at::kInt);
  EXPECT_TRUE(wrapped->flatLengths().equal(expectedFlatLengths));
  EXPECT_TRUE(wrapped->lengths().equal(expectedFlatLengths.reshape({2, 3})));
  EXPECT_TRUE(wrapped->lengthPerKey().equal(at::tensor({4, 5}, at::kLong)));

  // Values stay packed by feature, so f0's batch-1 values sort before f1's
  // batch-0 values rather than appending row-major.
  auto* mergedValues =
      dynamic_cast<DenseTensorIValue*>(wrapped->values().get());
  ASSERT_NE(mergedValues, nullptr);
  EXPECT_TRUE(mergedValues->tensor().equal(
      at::tensor({1, 2, 3, 7, 4, 5, 6, 8, 9}, at::kLong)));
}

// --- DenseWeightedTensor ---

TEST(DenseWeightedTensorTorchbindTest, createAndAccess) {
  auto data = at::randn({3, 4});
  auto weights = at::randn({3, 4});
  auto dwt = c10::make_intrusive<DenseWeightedTensorIValue>(data, weights, 0);

  EXPECT_TRUE(dwt->tensor().equal(data));
  EXPECT_TRUE(dwt->weights().equal(weights));
  EXPECT_EQ(dwt->batchDimension(), 0);
}

TEST(DenseWeightedTensorTorchbindTest, negativeBatchDimensionThrows) {
  EXPECT_ANY_THROW((void)c10::make_intrusive<DenseWeightedTensorIValue>(
      at::randn({3, 4}), at::randn({3, 4}), -1));
}

TEST(DenseWeightedTensorTorchbindTest, mismatchedShapesThrows) {
  EXPECT_ANY_THROW((void)c10::make_intrusive<DenseWeightedTensorIValue>(
      at::randn({3, 4}), at::randn({3, 5}), 0));
}

TEST(DenseWeightedTensorTorchbindTest, implAccessor) {
  auto data = at::randn({3, 4});
  auto weights = at::randn({3, 4});
  auto dwt = c10::make_intrusive<DenseWeightedTensorIValue>(data, weights, 0);

  const a11::TensorPtr& tensorPtr = dwt->a11Tensor();
  ASSERT_NE(tensorPtr, nullptr);

  auto weighted =
      std::dynamic_pointer_cast<const a11::DenseWeightedTensor>(tensorPtr);
  ASSERT_NE(weighted, nullptr);
  EXPECT_TRUE(weighted->tensor().equal(data));
  EXPECT_TRUE(weighted->weights().equal(weights));
}

TEST(DenseWeightedTensorTorchbindTest, catViaTensorBase) {
  auto data1 = at::randn({2, 4});
  auto weights1 = at::randn({2, 4});
  auto dwt1 =
      c10::make_intrusive<DenseWeightedTensorIValue>(data1, weights1, 0);

  auto data2 = at::randn({3, 4});
  auto weights2 = at::randn({3, 4});
  auto dwt2 =
      c10::make_intrusive<DenseWeightedTensorIValue>(data2, weights2, 0);

  a11::TensorPtr merged = dwt1->a11Tensor()->cat(dwt2->a11Tensor());

  auto mergedWeighted =
      std::dynamic_pointer_cast<const a11::DenseWeightedTensor>(merged);
  ASSERT_NE(mergedWeighted, nullptr);
  EXPECT_TRUE(mergedWeighted->tensor().equal(at::cat({data1, data2}, 0)));
  EXPECT_TRUE(
      mergedWeighted->weights().equal(at::cat({weights1, weights2}, 0)));
}

// --- ListTensor ---

TEST(ListTensorTorchbindTest, createAndAccess) {
  auto lengths = at::tensor({2, 1}, at::kLong);
  auto values = at::tensor({10, 11, 20}, at::kLong);

  auto list = makeDedupValueList(lengths, values);

  EXPECT_EQ(list->size(), 2);
  EXPECT_TRUE(list->get(0)->asDense()->tensor().equal(lengths));
  EXPECT_TRUE(list->get(1)->asDense()->tensor().equal(values));
}

TEST(ListTensorTorchbindTest, createEmpty) {
  auto list = c10::make_intrusive<ListTensorIValue>();

  EXPECT_EQ(list->size(), 0);
}

TEST(ListTensorTorchbindTest, explicitBatchPreservesStructuralChildren) {
  auto lengths = at::tensor({2, 1}, at::kLong);
  auto values = at::tensor({10, 11, 20}, at::kLong);
  // Deliberately differ from both child lengths: ListTensor's batch describes
  // enclosing rows, not its structural payload sizes.
  auto list = c10::make_intrusive<ListTensorIValue>(
      makeListTensorElements({
          c10::IValue(c10::make_intrusive<DenseTensorIValue>(lengths, 0)),
          c10::IValue(c10::make_intrusive<DenseTensorIValue>(values, 0)),
      }),
      7);

  EXPECT_EQ(list->batchSize(), 7);
  EXPECT_TRUE(list->get(0)->asDense()->tensor().equal(lengths));
  EXPECT_TRUE(list->get(1)->asDense()->tensor().equal(values));
  EXPECT_THROW(
      (void)c10::make_intrusive<ListTensorIValue>(
          makeListTensorElements({}), -1),
      Error);
  EXPECT_THROW((void)ListTensorIValue::empty(-1), Error);
}

TEST(ListTensorTorchbindTest, implAccessor) {
  auto lengths = at::tensor({2, 1}, at::kLong);
  auto values = at::tensor({10, 11, 20}, at::kLong);
  auto list = makeDedupValueList(lengths, values);

  const a11::TensorPtr& tensorPtr = list->a11Tensor();
  ASSERT_NE(tensorPtr, nullptr);

  auto listTensor = std::dynamic_pointer_cast<const a11::ListTensor>(tensorPtr);
  ASSERT_NE(listTensor, nullptr);
  EXPECT_EQ(listTensor->size(), 2);
}

// --- DedupTensor ---

TEST(DedupTensorTorchbindTest, createAndAccess) {
  auto lengths = at::tensor({2, 1}, at::kLong);
  auto values = at::tensor({10, 11, 20}, at::kLong);
  auto indices = at::tensor({0, 1, 0}, at::kLong);

  auto dedup = makeEventDedup(lengths, values, indices);

  EXPECT_TRUE(dedup->indices().equal(indices));
  auto valuesList = dedup->values()->asList();
  EXPECT_TRUE(valuesList->get(0)->asDense()->tensor().equal(lengths));
  EXPECT_TRUE(valuesList->get(1)->asDense()->tensor().equal(values));
}

TEST(DedupTensorTorchbindTest, implAccessor) {
  auto dedup = makeEventDedup(
      at::tensor({2, 1}, at::kLong),
      at::tensor({10, 11, 20}, at::kLong),
      at::tensor({0, 1, 0}, at::kLong));

  const a11::TensorPtr& tensorPtr = dedup->a11Tensor();
  ASSERT_NE(tensorPtr, nullptr);

  auto dedupTensor =
      std::dynamic_pointer_cast<const a11::DedupTensor>(tensorPtr);
  ASSERT_NE(dedupTensor, nullptr);
}

// --- DictTensor ---

TEST(DictTensorTorchbindTest, createAndAccess) {
  auto data = at::randn({3, 4});
  auto dense = c10::make_intrusive<DenseTensorIValue>(data, 0);

  auto dt = c10::make_intrusive<DictTensorIValue>(
      makeDictTensorEntries("ad", c10::IValue(dense)));

  EXPECT_EQ(dt->size(), 1);
  EXPECT_EQ(dt->batchSize(), 3);
  EXPECT_TRUE(dt->contains("ad"));
  EXPECT_FALSE(dt->contains("user"));

  auto keys = dt->keys();
  ASSERT_EQ(keys.size(), 1);
  EXPECT_EQ(keys.get(0), "ad");

  auto value = dt->get("ad")->asDense();
  EXPECT_TRUE(value->tensor().equal(data));
}

TEST(DictTensorTorchbindTest, createEmpty) {
  auto dt = c10::make_intrusive<DictTensorIValue>();

  EXPECT_EQ(dt->size(), 0);
  EXPECT_EQ(dt->batchSize(), 0);
  EXPECT_EQ(dt->keys().size(), 0);
  EXPECT_FALSE(dt->contains("ad"));
}

TEST(DictTensorTorchbindTest, explicitBatchSize) {
  auto dt =
      c10::make_intrusive<DictTensorIValue>(makeEmptyDictTensorEntries(), 3);

  EXPECT_EQ(dt->size(), 0);
  EXPECT_EQ(dt->batchSize(), 3);

  EXPECT_EQ(DictTensorIValue::empty(4)->batchSize(), 4);
}

TEST(DictTensorTorchbindTest, explicitBatchRequiresMatchingChildBatch) {
  auto dense = c10::make_intrusive<DenseTensorIValue>(at::randn({2, 4}), 0);

  auto dt = c10::make_intrusive<DictTensorIValue>(
      makeDictTensorEntries("ad", c10::IValue(dense)), 2);

  EXPECT_EQ(dt->batchSize(), 2);
  EXPECT_EQ(dt->get("ad")->a11Tensor()->batchSize(), 2);
  EXPECT_THROW(
      (void)c10::make_intrusive<DictTensorIValue>(
          makeDictTensorEntries("ad", c10::IValue(dense)), 3),
      facebook::a11::Error);
}

TEST(DictTensorTorchbindTest, explicitBatchSizeRejectsNegativeValue) {
  EXPECT_THROW(
      (void)c10::make_intrusive<DictTensorIValue>(
          makeEmptyDictTensorEntries(), -1),
      Error);
  EXPECT_THROW((void)DictTensorIValue::empty(-1), Error);
}

TEST(DictIntTensorTorchbindTest, explicitBatchSize) {
  auto dt = c10::make_intrusive<DictIntTensorIValue>(
      makeEmptyDictIntTensorEntries(), 5);

  EXPECT_EQ(dt->size(), 0);
  EXPECT_EQ(dt->batchSize(), 5);

  EXPECT_EQ(DictIntTensorIValue::empty(6)->batchSize(), 6);
  EXPECT_EQ(DictIntTensorIValue::empty()->batchSize(), 0);
}

TEST(DictIntTensorTorchbindTest, explicitBatchRequiresMatchingChildBatch) {
  auto dense = c10::make_intrusive<DenseTensorIValue>(at::randn({2, 4}), 0);

  auto dt = c10::make_intrusive<DictIntTensorIValue>(
      makeDictIntTensorEntries(42, c10::IValue(dense)), 2);

  EXPECT_EQ(dt->batchSize(), 2);
  EXPECT_EQ(dt->get(42)->a11Tensor()->batchSize(), 2);
  EXPECT_THROW(
      (void)c10::make_intrusive<DictIntTensorIValue>(
          makeDictIntTensorEntries(42, c10::IValue(dense)), 3),
      facebook::a11::Error);
}

TEST(DictIntTensorTorchbindTest, explicitBatchSizeRejectsNegativeValue) {
  EXPECT_THROW(
      (void)c10::make_intrusive<DictIntTensorIValue>(
          makeEmptyDictIntTensorEntries(), -1),
      Error);
  EXPECT_THROW((void)DictIntTensorIValue::empty(-1), Error);
}

TEST(DictTensorTorchbindTest, implAccessor) {
  auto data = at::randn({2, 3});
  auto dense = c10::make_intrusive<DenseTensorIValue>(data, 0);

  auto dt = c10::make_intrusive<DictTensorIValue>(
      makeDictTensorEntries("ad", c10::IValue(dense)));

  const a11::TensorPtr& tensorPtr = dt->a11Tensor();
  ASSERT_NE(tensorPtr, nullptr);

  auto dict = std::dynamic_pointer_cast<const a11::DictStringTensor>(tensorPtr);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);
  EXPECT_EQ(dict->keyAt(0), "ad");
}

TEST(DictTensorTorchbindTest, catViaTensorBase) {
  auto data1 = at::randn({2, 4});
  auto data2 = at::randn({3, 4});

  auto entries1 = makeDictTensorEntries(
      "ad", c10::IValue(c10::make_intrusive<DenseTensorIValue>(data1, 0)));
  auto dt1 = c10::make_intrusive<DictTensorIValue>(std::move(entries1));

  auto entries2 = makeDictTensorEntries(
      "ad", c10::IValue(c10::make_intrusive<DenseTensorIValue>(data2, 0)));
  auto dt2 = c10::make_intrusive<DictTensorIValue>(std::move(entries2));

  a11::TensorPtr merged = dt1->a11Tensor()->cat(dt2->a11Tensor());

  auto mergedDict =
      std::dynamic_pointer_cast<const a11::DictStringTensor>(merged);
  ASSERT_NE(mergedDict, nullptr);
  const auto* mergedDense =
      a11::as<const a11::DenseTensor>(mergedDict->valueAt(0).get());
  EXPECT_TRUE(mergedDense->tensor().equal(at::cat({data1, data2}, 0)));
}

TEST(DictTensorTorchbindTest, catListOfDedupEventFeaturesViaTensorBase) {
  auto feature1 = makeEventDedup(
      at::tensor({2, 1}, at::kLong),
      at::tensor({10, 11, 20}, at::kLong),
      at::tensor({0, 1}, at::kLong));
  auto featureList1 = c10::make_intrusive<ListTensorIValue>(
      makeListTensorElements({c10::IValue(feature1)}));
  auto dt1 = c10::make_intrusive<DictTensorIValue>(
      makeDictTensorEntries("ad", c10::IValue(featureList1)));

  auto feature2 = makeEventDedup(
      at::tensor({3}, at::kLong),
      at::tensor({30, 31, 32}, at::kLong),
      at::tensor({0, 0}, at::kLong));
  auto featureList2 = c10::make_intrusive<ListTensorIValue>(
      makeListTensorElements({c10::IValue(feature2)}));
  auto dt2 = c10::make_intrusive<DictTensorIValue>(
      makeDictTensorEntries("ad", c10::IValue(featureList2)));

  a11::TensorPtr merged = dt1->a11Tensor()->cat(dt2->a11Tensor());

  auto mergedDict =
      std::dynamic_pointer_cast<const a11::DictStringTensor>(merged);
  ASSERT_NE(mergedDict, nullptr);
  auto mergedList =
      a11::as<const a11::ListTensor>(mergedDict->valueAt(0).get());
  ASSERT_EQ(mergedList->size(), 1);
  auto mergedDedup = a11::as<const a11::DedupTensor>(mergedList->at(0).get());
  EXPECT_TRUE(
      mergedDedup->indices().equal(at::tensor({0, 1, 2, 2}, at::kLong)));

  auto mergedValues =
      a11::as<const a11::ListTensor>(mergedDedup->values().get());
  auto mergedLengths =
      a11::as<const a11::DenseTensor>(mergedValues->at(0).get());
  auto mergedIds = a11::as<const a11::DenseTensor>(mergedValues->at(1).get());
  EXPECT_TRUE(mergedLengths->tensor().equal(at::tensor({2, 1, 3}, at::kLong)));
  EXPECT_TRUE(mergedIds->tensor().equal(
      at::tensor({10, 11, 20, 30, 31, 32}, at::kLong)));
}

// --- TensorIValue getState/fromState ---

TEST(TensorIValuePickleTest, denseNoMaskGetStateFromState) {
  auto data = at::tensor({1, 2, 3});
  auto original = c10::make_intrusive<DenseTensorIValue>(data, 0);

  auto state = original->getState();
  auto restored = DenseTensorIValue::fromState(std::move(state));

  EXPECT_TRUE(restored->tensor().equal(data));
  EXPECT_EQ(restored->batchDimension(), 0);
}

TEST(TensorIValuePickleTest, denseNoMaskGetStatePreservesBatchDimension) {
  auto data = at::randn({3, 4});
  auto original = c10::make_intrusive<DenseTensorIValue>(data, 1);

  auto state = original->getState();
  auto restored = DenseTensorIValue::fromState(std::move(state));

  EXPECT_TRUE(restored->tensor().equal(data));
  EXPECT_EQ(restored->batchDimension(), 1);
}

TEST(TensorIValuePickleTest, denseTensorGetStateFromState) {
  auto data = at::randn({3, 4});
  auto mask = at::ones({3, 4}, at::kBool);
  auto original = c10::make_intrusive<DenseMaskedTensorIValue>(data, mask, 0);

  auto state = original->getState();
  auto restored = DenseMaskedTensorIValue::fromState(std::move(state));

  EXPECT_TRUE(restored->tensor().equal(data));
  EXPECT_TRUE(restored->mask().equal(mask));
  EXPECT_EQ(restored->batchDimension(), 0);
}

TEST(TensorIValuePickleTest, denseTensorGetStatePreservesBatchDimension) {
  auto data = at::randn({3, 4});
  auto mask = at::ones({3, 4}, at::kBool);
  auto original = c10::make_intrusive<DenseMaskedTensorIValue>(data, mask, 1);

  auto state = original->getState();
  auto restored = DenseMaskedTensorIValue::fromState(std::move(state));

  EXPECT_EQ(restored->batchDimension(), 1);
}

TEST(TensorIValuePickleTest, denseWeightedGetStateFromState) {
  auto data = at::randn({3, 4});
  auto weights = at::randn({3, 4});
  auto original =
      c10::make_intrusive<DenseWeightedTensorIValue>(data, weights, 0);

  auto state = original->getState();
  auto restored = DenseWeightedTensorIValue::fromState(std::move(state));

  EXPECT_TRUE(restored->tensor().equal(data));
  EXPECT_TRUE(restored->weights().equal(weights));
  EXPECT_EQ(restored->batchDimension(), 0);
}

TEST(TensorIValuePickleTest, jaggedGetStateFromState) {
  auto values = at::tensor({10, 20, 30}, at::kLong);
  auto offsets = at::tensor({0, 1}, at::kInt);
  auto dense = c10::make_intrusive<DenseTensorIValue>(values, 0);
  auto original = c10::make_intrusive<JaggedTensorIValue>(dense, offsets);

  auto state = original->getState();
  auto restored = JaggedTensorIValue::fromState(state);

  EXPECT_TRUE(restored->offsets().equal(offsets));
  auto* restoredValues =
      dynamic_cast<DenseTensorIValue*>(restored->values().get());
  ASSERT_NE(restoredValues, nullptr);
  EXPECT_TRUE(restoredValues->tensor().equal(values));
}

TEST(TensorIValuePickleTest, jaggedNestedGetStateFromState) {
  auto leafValues = at::tensor({1, 2, 3, 4}, at::kLong);
  auto innerOffsets = at::tensor({0, 2}, at::kInt);
  auto outerOffsets = at::tensor({0}, at::kInt);
  auto leaf = c10::make_intrusive<DenseTensorIValue>(leafValues, 0);
  auto inner = c10::make_intrusive<JaggedTensorIValue>(leaf, innerOffsets);
  auto original = c10::make_intrusive<JaggedTensorIValue>(inner, outerOffsets);

  auto state = original->getState();
  auto restored = JaggedTensorIValue::fromState(state);

  EXPECT_TRUE(restored->offsets().equal(outerOffsets));
  auto* innerRestored =
      dynamic_cast<JaggedTensorIValue*>(restored->values().get());
  ASSERT_NE(innerRestored, nullptr);
  EXPECT_TRUE(innerRestored->offsets().equal(innerOffsets));
  auto* leafRestored =
      dynamic_cast<DenseTensorIValue*>(innerRestored->values().get());
  ASSERT_NE(leafRestored, nullptr);
  EXPECT_TRUE(leafRestored->tensor().equal(leafValues));
}

TEST(TensorIValuePickleTest, keyedJaggedGetStateFromState) {
  auto values = at::tensor({1, 2, 3, 4, 5, 6}, at::kLong);
  auto flatLengths = at::tensor({2, 1, 1, 2}, at::kInt);
  auto original = makeTwoKeyKeyedJagged(values, flatLengths);

  auto restored = KeyedJaggedTensorIValue::fromState(original->getState());

  const std::vector<std::string> expectedKeys{"f0", "f1"};
  EXPECT_EQ(toVector(restored->keys()), expectedKeys);
  EXPECT_TRUE(restored->flatLengths().equal(flatLengths));
  auto* restoredValues =
      dynamic_cast<DenseTensorIValue*>(restored->values().get());
  ASSERT_NE(restoredValues, nullptr);
  EXPECT_TRUE(restoredValues->tensor().equal(values));
}

TEST(TensorIValuePickleTest, listGetStateFromState) {
  auto lengths = at::tensor({2, 1}, at::kLong);
  auto values = at::tensor({10, 11, 20}, at::kLong);
  auto original = makeDedupValueList(lengths, values);

  auto state = original->getState();
  auto restored = ListTensorIValue::fromState(state);

  EXPECT_EQ(restored->size(), 2);
  EXPECT_TRUE(restored->get(0)->asDense()->tensor().equal(lengths));
  EXPECT_TRUE(restored->get(1)->asDense()->tensor().equal(values));
}

TEST(TensorIValuePickleTest, dedupGetStateFromState) {
  auto lengths = at::tensor({2, 1}, at::kLong);
  auto values = at::tensor({10, 11, 20}, at::kLong);
  auto indices = at::tensor({0, 1, 0}, at::kLong);
  auto original = makeEventDedup(lengths, values, indices);

  auto state = original->getState();
  auto restored = DedupTensorIValue::fromState(state);

  EXPECT_TRUE(restored->indices().equal(indices));
  auto valuesList = restored->values()->asList();
  EXPECT_TRUE(valuesList->get(0)->asDense()->tensor().equal(lengths));
  EXPECT_TRUE(valuesList->get(1)->asDense()->tensor().equal(values));
}

TEST(TensorIValuePickleTest, dictGetStateFromState) {
  auto data = at::randn({2, 3});
  auto dense = c10::make_intrusive<DenseTensorIValue>(data, 0);

  auto original = c10::make_intrusive<DictTensorIValue>(
      makeDictTensorEntries("ad", c10::IValue(dense)));

  auto state = original->getState();
  auto restored = DictTensorIValue::fromState(state);

  EXPECT_TRUE(restored->contains("ad"));
  EXPECT_TRUE(restored->get("ad")->asDense()->tensor().equal(data));
}

TEST(TensorIValuePickleTest, emptyDictPreservesExplicitBatchSize) {
  auto original =
      c10::make_intrusive<DictTensorIValue>(makeEmptyDictTensorEntries(), 7);

  auto restored = DictTensorIValue::fromState(original->getState());

  EXPECT_EQ(restored->size(), 0);
  EXPECT_EQ(restored->batchSize(), 7);
}

// DictTensor.get(), ListTensor.get() and the values() accessors return the
// base Tensor class, whose pickle must restore every tensor type.
TEST(TensorIValuePickleTest, baseGetStateFromState) {
  auto data = at::randn({2, 3});
  auto dict = c10::make_intrusive<DictTensorIValue>(makeDictTensorEntries(
      "ad", c10::IValue(c10::make_intrusive<DenseTensorIValue>(data, 0))));
  auto values = at::tensor({1, 2, 3, 4, 5, 6}, at::kLong);
  auto flatLengths = at::tensor({2, 1, 1, 2}, at::kInt);
  auto keyedJagged = c10::make_intrusive<TensorIValue>(
      makeTwoKeyKeyedJagged(values, flatLengths)->a11Tensor());

  auto restoredDense = TensorIValue::fromState(dict->get("ad")->getState());
  auto restoredKeyedJagged = TensorIValue::fromState(keyedJagged->getState());

  EXPECT_TRUE(restoredDense->asDense()->tensor().equal(data));
  EXPECT_TRUE(
      restoredKeyedJagged->asKeyedJagged()->flatLengths().equal(flatLengths));
}

} // namespace
} // namespace facebook::a11
