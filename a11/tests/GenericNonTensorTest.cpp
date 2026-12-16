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

#include <memory>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <torch/serialize.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/TensorSerialization.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

GenericNonTensorPtr makeStringList(std::vector<std::string> strings) {
  std::vector<c10::IValue> values;
  values.reserve(strings.size());
  for (auto& string : strings) {
    values.emplace_back(std::move(string));
  }
  return std::make_shared<GenericNonTensor>(std::move(values));
}

GenericNonTensorPtr makeIntList(const std::vector<int64_t>& ints) {
  std::vector<c10::IValue> values;
  values.reserve(ints.size());
  for (auto value : ints) {
    values.emplace_back(value);
  }
  return std::make_shared<GenericNonTensor>(std::move(values));
}

c10::impl::GenericList makeAnyList(std::vector<c10::IValue> values) {
  c10::impl::GenericList list(c10::AnyType::get());
  list.reserve(values.size());
  for (auto& value : values) {
    list.push_back(std::move(value));
  }
  return list;
}

c10::IValue makeTypedStringRow(
    int64_t key,
    std::string value,
    const c10::TypePtr& listType) {
  c10::impl::GenericList strings(c10::StringType::get());
  strings.push_back(std::move(value));
  c10::impl::GenericDict row(c10::IntType::get(), listType);
  row.insert(key, std::move(strings));
  return c10::IValue(row);
}

TEST(GenericNonTensorTest, construction) {
  auto tensor = makeStringList({"hello", "world", "foo"});

  EXPECT_EQ(tensor->batchSize(), 3);
  EXPECT_EQ(tensor->values().size(), 3);
  EXPECT_EQ(tensor->values()[0].toStringRef(), "hello");
  EXPECT_EQ(tensor->values()[1].toStringRef(), "world");
  EXPECT_EQ(tensor->values()[2].toStringRef(), "foo");
}

TEST(GenericNonTensorTest, constructionEmpty) {
  auto tensor = std::make_shared<GenericNonTensor>(std::vector<c10::IValue>{});

  EXPECT_EQ(tensor->batchSize(), 0);
  EXPECT_TRUE(tensor->values().empty());
  EXPECT_EQ(tensor->elementType(), nullptr);
}

TEST(GenericNonTensorTest, shapeIsGenericNonTensorShape) {
  auto tensor = makeIntList({1, 2, 3});
  EXPECT_NE(
      dynamic_cast<const GenericNonTensorShape*>(tensor->shape().get()),
      nullptr);
}

TEST(GenericNonTensorTest, catTwoTensors) {
  auto a = makeStringList({"a", "b"});
  auto b = makeStringList({"c", "d", "e"});

  auto result = a->cat(b);
  const auto* generic = as<const GenericNonTensor>(result.get());

  ASSERT_EQ(generic->batchSize(), 5);
  EXPECT_EQ(generic->values()[0].toStringRef(), "a");
  EXPECT_EQ(generic->values()[1].toStringRef(), "b");
  EXPECT_EQ(generic->values()[2].toStringRef(), "c");
  EXPECT_EQ(generic->values()[3].toStringRef(), "d");
  EXPECT_EQ(generic->values()[4].toStringRef(), "e");
}

TEST(GenericNonTensorTest, catNWay) {
  auto a = makeIntList({1, 2});
  auto b = makeIntList({3});
  auto c = makeIntList({4, 5, 6});

  std::vector<TensorPtr> others = {b, c};
  auto result = a->cat(std::span<const TensorPtr>(others));
  const auto* generic = as<const GenericNonTensor>(result.get());

  ASSERT_EQ(generic->batchSize(), 6);
  for (int64_t i = 0; i < 6; ++i) {
    EXPECT_EQ(generic->values()[i].toInt(), i + 1);
  }
}

TEST(GenericNonTensorTest, catTypeMismatchThrows) {
  auto generic = makeStringList({"hello"});
  auto dense = std::make_shared<DenseTensor>(at::tensor({1.0f}), 0);

  EXPECT_THROW(generic->cat(dense), a11::Error);
}

TEST(GenericNonTensorTest, typedDictRowsCatRowMajor) {
  const auto listType = c10::ListType::create(c10::StringType::get());
  const auto rowType = c10::DictType::create(c10::IntType::get(), listType);
  auto a = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{makeTypedStringRow(10, "a", listType)}, rowType);
  auto b = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{makeTypedStringRow(20, "b", listType)}, rowType);

  auto concatenated = a->cat(b);
  const auto* result = as<const GenericNonTensor>(concatenated.get());

  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->values().size(), 2);
  EXPECT_EQ(*result->elementType(), *rowType);
  EXPECT_TRUE(result->values()[0].toGenericDict().contains(c10::IValue(10)));
  EXPECT_TRUE(result->values()[1].toGenericDict().contains(c10::IValue(20)));
}

TEST(GenericNonTensorTest, typedValuesPreserveTypeThroughCatAndSlice) {
  auto a = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(1), c10::IValue()},
      c10::IntType::get());
  auto b = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(3)}, c10::IntType::get());

  auto concatenated = a->cat(b);
  const auto* concatenatedGeneric =
      as<const GenericNonTensor>(concatenated.get());
  ASSERT_NE(concatenatedGeneric, nullptr);
  EXPECT_EQ(*concatenatedGeneric->elementType(), *c10::IntType::get());
  EXPECT_EQ(concatenatedGeneric->values().size(), 3);

  auto sliced = concatenated->slice(1, 2);
  const auto* slicedGeneric = as<const GenericNonTensor>(sliced.get());
  ASSERT_NE(slicedGeneric, nullptr);
  EXPECT_EQ(*slicedGeneric->elementType(), *c10::IntType::get());
  EXPECT_TRUE(slicedGeneric->values()[0].isNone());
  EXPECT_EQ(slicedGeneric->values()[1].toInt(), 3);
}

TEST(GenericNonTensorTest, typedCatRejectsDifferentElementTypes) {
  auto ints = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(1)}, c10::IntType::get());
  auto floats = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(1.0)}, c10::FloatType::get());

  EXPECT_THROW(ints->cat(floats), a11::Error);
}

TEST(GenericNonTensorTest, typedCatRejectsUntypedInput) {
  auto typed = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(1)}, c10::IntType::get());
  auto untyped = makeIntList({2});

  EXPECT_THROW(typed->cat(untyped), a11::Error);
}

TEST(GenericNonTensorTest, defaultGenericListKeepsDictRowsRowMajor) {
  c10::impl::GenericDict dictA(
      c10::IntType::get(), c10::ListType::create(c10::AnyType::get()));
  dictA.insert(10, makeAnyList({c10::IValue(1)}));
  c10::impl::GenericDict dictB(
      c10::IntType::get(), c10::ListType::create(c10::AnyType::get()));
  dictB.insert(11, makeAnyList({c10::IValue(2)}));
  auto a = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(dictA)});
  auto b = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(dictB)});

  auto concatenated = a->cat(b);
  const auto* result = as<const GenericNonTensor>(concatenated.get());

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->elementType(), nullptr);
  ASSERT_EQ(result->values().size(), 2);
  EXPECT_TRUE(result->values()[0].toGenericDict().contains(c10::IValue(10)));
  EXPECT_TRUE(result->values()[1].toGenericDict().contains(c10::IValue(11)));
}

TEST(GenericNonTensorTest, slice) {
  auto tensor = makeStringList({"a", "b", "c", "d", "e"});

  auto result = tensor->slice(1, 3);
  const auto* generic = as<const GenericNonTensor>(result.get());

  EXPECT_EQ(generic->batchSize(), 3);
  EXPECT_EQ(generic->values()[0].toStringRef(), "b");
  EXPECT_EQ(generic->values()[1].toStringRef(), "c");
  EXPECT_EQ(generic->values()[2].toStringRef(), "d");
}

TEST(GenericNonTensorTest, sliceNegativeStart) {
  auto tensor = makeIntList({10, 20, 30, 40});

  auto result = tensor->slice(-2, 2);
  const auto* generic = as<const GenericNonTensor>(result.get());

  EXPECT_EQ(generic->batchSize(), 2);
  EXPECT_EQ(generic->values()[0].toInt(), 30);
  EXPECT_EQ(generic->values()[1].toInt(), 40);
}

TEST(GenericNonTensorTest, sliceStartBeyondBatchThrows) {
  auto tensor = makeIntList({1, 2, 3});
  EXPECT_THROW(tensor->slice(4, 1), a11::Error);
}

TEST(GenericNonTensorTest, sliceLengthBeyondBatchThrows) {
  auto tensor = makeIntList({1, 2, 3});
  EXPECT_THROW(tensor->slice(1, 3), a11::Error);
}

TEST(GenericNonTensorTest, collateThrows) {
  auto tensor = makeStringList({"hello"});
  EXPECT_THROW(tensor->collate(), a11::Error);
}

TEST(GenericNonTensorTest, toStringBasic) {
  auto tensor = makeIntList({1, 2, 3});
  auto string = tensor->toString();
  EXPECT_NE(string.find("GenericNonTensor"), std::string::npos);
  EXPECT_NE(string.find("batchSize=3"), std::string::npos);
}

TEST(GenericNonTensorTest, estimatedMemorySize) {
  auto tensor = makeIntList({1, 2, 3});
  EXPECT_GT(tensor->estimatedMemorySize(), 0);
}

TEST(GenericNonTensorTest, serializationRoundTrip) {
  auto original = makeStringList({"hello", "world"});

  auto result = tensorFromIValue(original->toIValue().deepcopy());
  const auto* reconstructed = as<const GenericNonTensor>(result.get());

  ASSERT_EQ(reconstructed->batchSize(), 2);
  EXPECT_EQ(reconstructed->elementType(), nullptr);
  EXPECT_EQ(reconstructed->values()[0].toStringRef(), "hello");
  EXPECT_EQ(reconstructed->values()[1].toStringRef(), "world");
}

TEST(GenericNonTensorTest, serializationRoundTripEmpty) {
  auto original =
      std::make_shared<GenericNonTensor>(std::vector<c10::IValue>{});

  auto result = tensorFromIValue(original->toIValue().deepcopy());
  const auto* reconstructed = as<const GenericNonTensor>(result.get());

  EXPECT_EQ(reconstructed->batchSize(), 0);
  EXPECT_EQ(reconstructed->elementType(), nullptr);
}

TEST(GenericNonTensorTest, serializationPreservesTypedEmptyRows) {
  const auto elementType = c10::DictType::create(
      c10::IntType::get(), c10::ListType::create(c10::StringType::get()));
  auto original = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{}, elementType);

  auto result = tensorFromIValue(original->toIValue().deepcopy());
  const auto* reconstructed = as<const GenericNonTensor>(result.get());

  ASSERT_NE(reconstructed, nullptr);
  EXPECT_EQ(reconstructed->batchSize(), 0);
  ASSERT_NE(reconstructed->elementType(), nullptr);
  EXPECT_EQ(*reconstructed->elementType(), *elementType);
}

TEST(GenericNonTensorTest, serializationPreservesTypedAllNullRows) {
  auto original = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(), c10::IValue()},
      c10::StringType::get());

  auto result = tensorFromIValue(original->toIValue().deepcopy());
  const auto* reconstructed = as<const GenericNonTensor>(result.get());

  ASSERT_NE(reconstructed, nullptr);
  EXPECT_EQ(*reconstructed->elementType(), *c10::StringType::get());
  ASSERT_EQ(reconstructed->values().size(), 2);
  EXPECT_TRUE(reconstructed->values()[0].isNone());
  EXPECT_TRUE(reconstructed->values()[1].isNone());
}

TEST(GenericNonTensorTest, picklePreservesTypedAllNullRows) {
  auto original = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue(), c10::IValue()},
      c10::StringType::get());

  auto result = tensorFromIValue(
      torch::pickle_load(torch::pickle_save(original->toIValue())));
  const auto* reconstructed = as<const GenericNonTensor>(result.get());

  ASSERT_NE(reconstructed, nullptr);
  EXPECT_EQ(*reconstructed->elementType(), *c10::StringType::get());
  ASSERT_EQ(reconstructed->values().size(), 2);
  EXPECT_TRUE(reconstructed->values()[0].isNone());
  EXPECT_TRUE(reconstructed->values()[1].isNone());
}

TEST(GenericNonTensorTest, serializationAcceptsTypedTwoElementState) {
  const auto elementType = c10::DictType::create(
      c10::IntType::get(), c10::ListType::create(c10::StringType::get()));
  c10::impl::GenericList values(elementType);
  const auto state =
      c10::ivalue::Tuple::create({std::string(kGenericNonTensorTag), values});

  auto result = tensorFromIValue(state);
  const auto* reconstructed = as<const GenericNonTensor>(result.get());

  ASSERT_NE(reconstructed, nullptr);
  EXPECT_EQ(reconstructed->batchSize(), 0);
  ASSERT_NE(reconstructed->elementType(), nullptr);
  EXPECT_EQ(*reconstructed->elementType(), *elementType);
}

// A trailing field is what a newer writer's append looks like to this reader,
// so it is ignored rather than rejected.
TEST(GenericNonTensorTest, serializationIgnoresTrailingField) {
  c10::impl::GenericList values(c10::AnyType::get());
  values.push_back(std::string("a"));
  const auto state = c10::ivalue::Tuple::create(
      {std::string(kGenericNonTensorTag), values, int64_t{0}});

  const auto result = tensorFromIValue(state);
  EXPECT_EQ(as<const GenericNonTensor>(result.get())->batchSize(), 1);
}

TEST(GenericNonTensorTest, typedConstructionReliesOnProducerForValueTypes) {
  auto tensor = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{c10::IValue("not an int")}, c10::IntType::get());

  EXPECT_EQ(tensor->values()[0].toStringRef(), "not an int");
  EXPECT_EQ(*tensor->elementType(), *c10::IntType::get());
}

TEST(GenericNonTensorTest, toIValueUsesTwoElementWire) {
  auto tensor = makeIntList({1});

  auto tuple = tensor->toIValue().toTuple();

  ASSERT_EQ(tuple->elements().size(), 2);
  EXPECT_EQ(tuple->elements()[0].toStringRef(), "GENERIC_NON_TENSOR");
  EXPECT_EQ(
      tuple->elements()[1].toList().elementType()->kind(),
      c10::TypeKind::AnyType);
}

TEST(GenericNonTensorTest, sliceCatRoundTrip) {
  auto original = makeIntList({10, 20, 30, 40, 50});

  auto reconstructed = original->slice(0, 2)->cat(original->slice(2, 3));
  const auto* generic = as<const GenericNonTensor>(reconstructed.get());

  ASSERT_EQ(generic->batchSize(), 5);
  for (int64_t i = 0; i < 5; ++i) {
    EXPECT_EQ(generic->values()[i].toInt(), (i + 1) * 10);
  }
}

TEST(GenericNonTensorTest, complexIValues) {
  std::vector<c10::IValue> values;
  c10::List<std::string> list1;
  list1.push_back("a");
  list1.push_back("b");
  values.emplace_back(list1);

  c10::List<std::string> list2;
  list2.push_back("c");
  values.emplace_back(list2);

  auto tensor = std::make_shared<GenericNonTensor>(std::move(values));

  EXPECT_EQ(tensor->batchSize(), 2);
  auto row0 = tensor->values()[0].toList();
  EXPECT_EQ(row0.size(), 2);
  EXPECT_EQ(row0.get(0).toStringRef(), "a");
  EXPECT_EQ(row0.get(1).toStringRef(), "b");
}

} // namespace
} // namespace facebook::a11
