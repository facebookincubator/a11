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

#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/TensorSerialization.h"

namespace facebook::a11 {
namespace {

// Round-trips a TensorPtr through the IValue encoding via deep copy.
// deepcopy() creates an entirely independent copy of the IValue graph
// (new tensors, new tuples, etc.), exercising the same structural
// invariants as wire serialization without pulling in libtorch.
TensorPtr ivalueRoundTrip(const TensorBase& tensor) {
  auto wire = tensor.toIValue();
  EXPECT_EQ(
      tensor.serializationTag(), wire.toTupleRef().elements()[0].toStringRef());
  auto copy = wire.deepcopy();
  return tensorFromIValue(copy);
}

// ---------------------------------------------------------------------------
// DenseMaskedTensor serialization tests
// ---------------------------------------------------------------------------

TEST(A11SerializationTest, denseTensorRoundTrip) {
  auto original = std::make_shared<DenseMaskedTensor>(
      at::tensor({1, 2, 3}), at::ones({3}, at::kBool), 0);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const DenseMaskedTensor>(result.get());

  EXPECT_TRUE(reconstructed->tensor().equal(original->tensor()));
  EXPECT_TRUE(reconstructed->mask().equal(original->mask()));
  const auto* originalShape = as<const DenseBaseShape>(original->shape().get());
  const auto* reconstructedShape =
      as<const DenseBaseShape>(reconstructed->shape().get());
  EXPECT_EQ(
      reconstructedShape->batchDimension(), originalShape->batchDimension());
}

TEST(A11SerializationTest, denseTensorWithPartialMaskRoundTrip) {
  auto tensor = at::tensor({10, 20, 30, 40});
  auto mask = at::tensor({1, 0, 1, 0}).to(at::kBool);
  auto original = std::make_shared<DenseMaskedTensor>(tensor, mask, 0);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const DenseMaskedTensor>(result.get());

  EXPECT_TRUE(reconstructed->tensor().equal(original->tensor()));
  EXPECT_TRUE(reconstructed->mask().equal(original->mask()));
}

TEST(A11SerializationTest, denseTensor2dRoundTrip) {
  auto tensor = at::tensor({1, 2, 3, 4, 5, 6}).reshape({3, 2});
  auto mask = at::ones({3, 2}, at::kBool);
  auto original = std::make_shared<DenseMaskedTensor>(tensor, mask, 0);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const DenseMaskedTensor>(result.get());

  EXPECT_TRUE(reconstructed->tensor().equal(original->tensor()));
  EXPECT_TRUE(reconstructed->mask().equal(original->mask()));
  const auto* reconstructedShape =
      as<const DenseBaseShape>(reconstructed->shape().get());
  EXPECT_EQ(reconstructedShape->batchDimension(), 0);
  EXPECT_EQ(reconstructedShape->numDimensions(), 2);
}

// ---------------------------------------------------------------------------
// DenseTensor serialization tests
// ---------------------------------------------------------------------------

TEST(A11SerializationTest, denseNoMaskTensorRoundTrip) {
  auto original = std::make_shared<DenseTensor>(at::tensor({7, 8, 9}), 0);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const DenseTensor>(result.get());

  EXPECT_TRUE(reconstructed->tensor().equal(original->tensor()));
  const auto* reconstructedShape =
      as<const DenseBaseShape>(reconstructed->shape().get());
  EXPECT_EQ(reconstructedShape->batchDimension(), 0);
}

TEST(A11SerializationTest, denseNoMaskTensor2dRoundTrip) {
  auto tensor = at::tensor({1, 2, 3, 4}).reshape({2, 2});
  auto original = std::make_shared<DenseTensor>(tensor, 0);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const DenseTensor>(result.get());

  EXPECT_TRUE(reconstructed->tensor().equal(original->tensor()));
  const auto* reconstructedShape =
      as<const DenseBaseShape>(reconstructed->shape().get());
  EXPECT_EQ(reconstructedShape->numDimensions(), 2);
}

// ---------------------------------------------------------------------------
// JaggedTensor serialization tests
// ---------------------------------------------------------------------------

TEST(A11SerializationTest, jaggedTensorRoundTrip) {
  auto values = std::make_shared<DenseMaskedTensor>(
      at::tensor({10, 20, 30, 40, 50}), at::ones({5}, at::kBool), 0);
  auto offsets = at::tensor({0, 2, 5}, at::kInt);
  auto original = std::make_shared<JaggedTensor>(values, offsets);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const JaggedTensor>(result.get());

  EXPECT_TRUE(reconstructed->offsets().equal(original->offsets()));
  const auto* recValues =
      as<const DenseMaskedTensor>(reconstructed->values().get());
  const auto* origValues =
      as<const DenseMaskedTensor>(original->values().get());
  EXPECT_TRUE(recValues->tensor().equal(origValues->tensor()));
  EXPECT_TRUE(recValues->mask().equal(origValues->mask()));
}

// The representation is part of the wire form: a column encoded as lengths
// must come back as lengths, or the reader would hand cumulative offsets to a
// consumer expecting per-row counts.
TEST(A11SerializationTest, jaggedTensorLengthsReprRoundTrip) {
  auto values = std::make_shared<DenseTensor>(at::tensor({1, 2, 3, 4, 5}), 0);
  auto lengths = at::tensor({2, 1, 2}, at::kInt);
  auto original =
      std::make_shared<JaggedTensor>(values, lengths, JaggedRepr::Lengths);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const JaggedTensor>(result.get());

  EXPECT_EQ(reconstructed->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(reconstructed->lengths().equal(lengths));
  EXPECT_THROW(reconstructed->offsets(), a11::Error);
}

TEST(A11SerializationTest, jaggedTensorOffsetsReprRoundTrip) {
  auto values = std::make_shared<DenseTensor>(at::tensor({1, 2, 3}), 0);
  auto original =
      std::make_shared<JaggedTensor>(values, at::tensor({0, 1}, at::kInt));

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const JaggedTensor>(result.get());

  EXPECT_EQ(reconstructed->repr(), JaggedRepr::Offsets);
  EXPECT_TRUE(reconstructed->offsets().equal(original->offsets()));
}

// A writer that predates the representation element emits a three-element
// JAGGED tuple.  It must still parse, as cumulative offsets -- that is the
// only thing such a writer could have produced.
TEST(A11SerializationTest, jaggedTensorLegacyThreeElementTupleParses) {
  auto values = std::make_shared<DenseTensor>(at::tensor({7, 8, 9}), 0);
  auto offsets = at::tensor({0, 2}, at::kInt);
  auto current = JaggedTensor(values, offsets).toIValue();

  // Drop the trailing repr element to reproduce the older wire form.
  const auto& elements = current.toTupleRef().elements();
  ASSERT_EQ(elements.size(), 4);
  auto legacy =
      c10::ivalue::Tuple::create({elements[0], elements[1], elements[2]});

  auto result = tensorFromIValue(legacy);
  const auto* reconstructed = as<const JaggedTensor>(result.get());
  ASSERT_NE(reconstructed, nullptr);
  EXPECT_EQ(reconstructed->repr(), JaggedRepr::Offsets);
  EXPECT_TRUE(reconstructed->offsets().equal(offsets));
}

TEST(A11SerializationTest, jaggedTensorWithNoMaskValuesRoundTrip) {
  auto values = std::make_shared<DenseTensor>(at::tensor({1, 2, 3}), 0);
  auto offsets = at::tensor({0, 1, 3}, at::kInt);
  auto original = std::make_shared<JaggedTensor>(values, offsets);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const JaggedTensor>(result.get());

  EXPECT_TRUE(reconstructed->offsets().equal(original->offsets()));
  const auto* recValues = as<const DenseTensor>(reconstructed->values().get());
  EXPECT_TRUE(recValues->tensor().equal(
      as<const DenseTensor>(original->values().get())->tensor()));
}

// ---------------------------------------------------------------------------
// DictTensor (int-keyed) serialization tests
// ---------------------------------------------------------------------------

TEST(A11SerializationTest, dictTensorRoundTrip) {
  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.emplace_back(
      100,
      std::make_shared<DenseMaskedTensor>(
          at::tensor({1, 2, 3}), at::ones({3}, at::kBool), 0));
  entries.emplace_back(
      200,
      std::make_shared<DenseMaskedTensor>(
          at::tensor({4, 5, 6}), at::ones({3}, at::kBool), 0));
  auto original = std::make_shared<DictIntTensor>(std::move(entries));

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const DictIntTensor>(result.get());

  ASSERT_EQ(reconstructed->size(), 2);
  EXPECT_EQ(reconstructed->keyAt(0), 100);
  EXPECT_EQ(reconstructed->keyAt(1), 200);

  const auto* val0 =
      as<const DenseMaskedTensor>(reconstructed->valueAt(0).get());
  const auto* val1 =
      as<const DenseMaskedTensor>(reconstructed->valueAt(1).get());
  EXPECT_TRUE(val0->tensor().equal(at::tensor({1, 2, 3})));
  EXPECT_TRUE(val1->tensor().equal(at::tensor({4, 5, 6})));
}

TEST(A11SerializationTest, emptyDictTensorPreservesExplicitBatchSize) {
  DictIntTensor original(std::vector<DictIntTensor::TEntry>{}, 3);

  auto wireElements = original.toIValue().toTuple()->elements();
  ASSERT_EQ(wireElements.size(), 5);
  EXPECT_EQ(wireElements[2].toInt(), 3);

  auto result = ivalueRoundTrip(original);
  const auto* reconstructed = as<const DictIntTensor>(result.get());
  EXPECT_EQ(reconstructed->batchSize(), 3);
  EXPECT_EQ(reconstructed->size(), 0);
}

TEST(A11SerializationTest, dictTensorWithJaggedChildRoundTrip) {
  auto jaggedValues =
      std::make_shared<DenseTensor>(at::tensor({10, 20, 30}), 0);
  auto jaggedChild = std::make_shared<JaggedTensor>(
      jaggedValues, at::tensor({0, 2, 3}, at::kInt));

  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.emplace_back(42, jaggedChild);
  auto original = std::make_shared<DictIntTensor>(std::move(entries));

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const DictIntTensor>(result.get());

  ASSERT_EQ(reconstructed->size(), 1);
  EXPECT_EQ(reconstructed->keyAt(0), 42);

  const auto* recJagged =
      as<const JaggedTensor>(reconstructed->valueAt(0).get());
  EXPECT_TRUE(recJagged->offsets().equal(at::tensor({0, 2, 3}, at::kInt)));

  const auto* recValues = as<const DenseTensor>(recJagged->values().get());
  EXPECT_TRUE(recValues->tensor().equal(at::tensor({10, 20, 30})));
}

// --- Helper for DenseMaskedTensor serialization ---

std::shared_ptr<DenseMaskedTensor> makeDense1D(at::Tensor tensor) {
  auto mask = at::ones_like(tensor, at::kBool);
  return std::make_shared<DenseMaskedTensor>(
      std::move(tensor), std::move(mask), 0);
}

// --- DICT_OF_TENSOR_1D cat equivalence tests ---

TEST(A11CatEquivalenceTest, dictOfTensor1dCat) {
  auto dict1 =
      std::make_shared<DictStringTensor>(std::vector<DictStringTensor::TEntry>{
          {"x", makeDense1D(at::tensor({1, 2, 3}))},
          {"y", makeDense1D(at::tensor({4, 5, 6}))}});

  auto dict2 =
      std::make_shared<DictStringTensor>(std::vector<DictStringTensor::TEntry>{
          {"x", makeDense1D(at::tensor({6, 7, 8}))},
          {"y", makeDense1D(at::tensor({9, 10, 11}))}});

  auto result = dict1->cat(dict2);
  auto resultDict = std::dynamic_pointer_cast<const DictStringTensor>(result);
  ASSERT_NE(resultDict, nullptr);

  ASSERT_EQ(resultDict->size(), 2);
  EXPECT_EQ(resultDict->keyAt(0), "x");
  EXPECT_EQ(resultDict->keyAt(1), "y");

  auto xDense = std::dynamic_pointer_cast<const DenseMaskedTensor>(
      resultDict->valueAt(0));
  auto yDense = std::dynamic_pointer_cast<const DenseMaskedTensor>(
      resultDict->valueAt(1));
  ASSERT_NE(xDense, nullptr);
  ASSERT_NE(yDense, nullptr);

  EXPECT_TRUE(xDense->tensor().equal(at::tensor({1, 2, 3, 6, 7, 8})));
  EXPECT_TRUE(yDense->tensor().equal(at::tensor({4, 5, 6, 9, 10, 11})));
}

TEST(A11CatEquivalenceTest, dictOfTensor1dDifferentNamesThrows) {
  auto dict1 =
      std::make_shared<DictStringTensor>(std::vector<DictStringTensor::TEntry>{
          {"x", makeDense1D(at::tensor({1, 2}))}});

  auto dict2 =
      std::make_shared<DictStringTensor>(std::vector<DictStringTensor::TEntry>{
          {"z", makeDense1D(at::tensor({3, 4}))}});

  EXPECT_THROW(dict1->cat(dict2), facebook::a11::Error);
}

// --- DICT_OF_TENSOR_1D serialization round-trip test ---

TEST(A11SerializationTest, stringDictTensorRoundTrip) {
  auto original =
      std::make_shared<DictStringTensor>(std::vector<DictStringTensor::TEntry>{
          {"x", makeDense1D(at::tensor({1, 2, 3}))},
          {"y", makeDense1D(at::tensor({4, 5, 6}))}});

  auto reconstructed = std::dynamic_pointer_cast<const DictStringTensor>(
      ivalueRoundTrip(*original));
  ASSERT_NE(reconstructed, nullptr);

  ASSERT_EQ(reconstructed->size(), 2);
  EXPECT_EQ(reconstructed->keyAt(0), "x");
  EXPECT_EQ(reconstructed->keyAt(1), "y");

  auto xDense = std::dynamic_pointer_cast<const DenseMaskedTensor>(
      reconstructed->valueAt(0));
  auto yDense = std::dynamic_pointer_cast<const DenseMaskedTensor>(
      reconstructed->valueAt(1));
  ASSERT_NE(xDense, nullptr);
  ASSERT_NE(yDense, nullptr);

  EXPECT_TRUE(xDense->tensor().equal(at::tensor({1, 2, 3})));
  EXPECT_TRUE(yDense->tensor().equal(at::tensor({4, 5, 6})));
}

// ---------------------------------------------------------------------------
// DictTensor deserialization error tests
// ---------------------------------------------------------------------------

TEST(A11SerializationTest, dictTensorInt64TagWithStringKeysThrows) {
  // Construct malformed IValue: tag says "INT64" but keys are strings
  c10::List<std::string> wrongTypeKeys;
  wrongTypeKeys.push_back("foo");
  wrongTypeKeys.push_back("bar");

  c10::impl::GenericList childIValues(c10::AnyType::get());
  childIValues.push_back(makeDense1D(at::tensor({1, 2, 3}))->toIValue());
  childIValues.push_back(makeDense1D(at::tensor({4, 5, 6}))->toIValue());

  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kDictTag),
      std::string(KeyTypeTag<int64_t>::value), // "INT64"
      3,
      c10::IValue(wrongTypeKeys), // but keys are strings
      c10::IValue(childIValues),
  });

  // Should throw when trying to deserialize
  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, dictTensorStringTagWithIntKeysThrows) {
  // Construct malformed IValue: tag says "STRING" but keys are ints
  c10::List<int64_t> wrongTypeKeys;
  wrongTypeKeys.push_back(100);
  wrongTypeKeys.push_back(200);

  c10::impl::GenericList childIValues(c10::AnyType::get());
  childIValues.push_back(makeDense1D(at::tensor({1, 2, 3}))->toIValue());
  childIValues.push_back(makeDense1D(at::tensor({4, 5, 6}))->toIValue());

  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kDictTag),
      std::string(KeyTypeTag<std::string>::value), // "STRING"
      3,
      c10::IValue(wrongTypeKeys), // but keys are ints
      c10::IValue(childIValues),
  });

  // Should throw when trying to deserialize
  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, dictTensorUnknownKeyTypeThrows) {
  // Construct IValue with unknown key type tag
  c10::List<double> someKeys;
  someKeys.push_back(1.5);

  c10::impl::GenericList childIValues(c10::AnyType::get());
  childIValues.push_back(makeDense1D(at::tensor({1, 2, 3}))->toIValue());

  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kDictTag),
      std::string("FLOAT"), // unknown key type
      3,
      c10::IValue(someKeys),
      c10::IValue(childIValues),
  });

  // Should throw with specific error message
  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

// Wire revision 1 omitted the batch size. It stays decodable while packages
// emitting it are still in the fleet.
TEST(A11SerializationTest, dictTensorLegacyFourFieldWireDecodes) {
  c10::List<int64_t> keys;
  c10::impl::GenericList children(c10::AnyType::get());
  auto legacyIValue = c10::ivalue::Tuple::create({
      std::string(kDictTag),
      std::string(KeyTypeTag<int64_t>::value),
      c10::IValue(keys),
      c10::IValue(children),
  });

  auto result = tensorFromIValue(legacyIValue);
  const auto* dict = as<const DictIntTensor>(result.get());
  EXPECT_EQ(dict->size(), 0);
  EXPECT_EQ(dict->batchSize(), 0);
}

TEST(A11SerializationTest, dictTensorNegativeBatchSizeThrows) {
  c10::List<int64_t> keys;
  c10::impl::GenericList children(c10::AnyType::get());
  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kDictTag),
      std::string(KeyTypeTag<int64_t>::value),
      int64_t{-1},
      c10::IValue(keys),
      c10::IValue(children),
  });

  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, dictTensorKeyChildCountMismatchThrows) {
  c10::List<int64_t> keys;
  keys.push_back(1);
  c10::impl::GenericList children(c10::AnyType::get());
  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kDictTag),
      std::string(KeyTypeTag<int64_t>::value),
      int64_t{3},
      c10::IValue(keys),
      c10::IValue(children),
  });

  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, dictTensorFiveFieldWireRejectsUnequalChildBatch) {
  c10::List<int64_t> keys;
  keys.push_back(1);
  c10::impl::GenericList children(c10::AnyType::get());
  children.push_back(makeDense1D(at::tensor({1, 2}))->toIValue());
  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kDictTag),
      std::string(KeyTypeTag<int64_t>::value),
      int64_t{3},
      c10::IValue(keys),
      c10::IValue(children),
  });

  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

// ---------------------------------------------------------------------------
// ListTensor serialization tests
// ---------------------------------------------------------------------------

TEST(A11SerializationTest, listTensorRoundTrip) {
  std::vector<TensorPtr> elements;
  elements.push_back(
      std::make_shared<DenseMaskedTensor>(
          at::tensor({1, 2, 3}), at::ones({3}, at::kBool), 0));
  elements.push_back(std::make_shared<DenseTensor>(at::tensor({4, 5, 6}), 0));
  auto original = std::make_shared<ListTensor>(std::move(elements));

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const ListTensor>(result.get());

  ASSERT_EQ(reconstructed->size(), 2);

  const auto* val0 = as<const DenseMaskedTensor>(reconstructed->at(0).get());
  EXPECT_TRUE(val0->tensor().equal(at::tensor({1, 2, 3})));

  const auto* val1 = as<const DenseTensor>(reconstructed->at(1).get());
  EXPECT_TRUE(val1->tensor().equal(at::tensor({4, 5, 6})));
}

TEST(A11SerializationTest, listTensorWithJaggedChildRoundTrip) {
  auto jaggedValues =
      std::make_shared<DenseTensor>(at::tensor({10, 20, 30}), 0);
  auto jaggedChild = std::make_shared<JaggedTensor>(
      jaggedValues, at::tensor({0, 2, 3}, at::kInt));

  std::vector<TensorPtr> elements;
  elements.push_back(jaggedChild);
  auto original = std::make_shared<ListTensor>(std::move(elements));

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const ListTensor>(result.get());

  ASSERT_EQ(reconstructed->size(), 1);

  const auto* recJagged = as<const JaggedTensor>(reconstructed->at(0).get());
  EXPECT_TRUE(recJagged->offsets().equal(at::tensor({0, 2, 3}, at::kInt)));

  const auto* recValues = as<const DenseTensor>(recJagged->values().get());
  EXPECT_TRUE(recValues->tensor().equal(at::tensor({10, 20, 30})));
}

TEST(A11SerializationTest, emptyListTensorRoundTrip) {
  auto original = std::make_shared<ListTensor>(std::vector<TensorPtr>{}, 3);

  auto wireElements = original->toIValue().toTuple()->elements();
  ASSERT_EQ(wireElements.size(), 3);
  EXPECT_EQ(wireElements[1].toInt(), 3);

  auto result = ivalueRoundTrip(*original);
  const auto* reconstructed = as<const ListTensor>(result.get());

  EXPECT_EQ(reconstructed->size(), 0);
  EXPECT_EQ(reconstructed->batchSize(), 3);
}

// The [0, B] lengths of a KeyedJaggedTensor without keys travel as they are,
// so it keeps its rows.
TEST(A11SerializationTest, keyedJaggedTensorWithoutKeysRoundTrip) {
  KeyedJaggedTensor original(
      {},
      at::zeros({0, 3}, at::kLong),
      std::make_shared<DenseTensor>(at::zeros({0}, at::kLong), 0));

  auto result = ivalueRoundTrip(original);
  const auto* reconstructed = as<const KeyedJaggedTensor>(result.get());

  EXPECT_EQ(reconstructed->numKeys(), 0);
  EXPECT_EQ(reconstructed->batchSize(), 3);
}

TEST(A11SerializationTest, listTensorLegacyTwoFieldWireThrows) {
  c10::impl::GenericList children(c10::AnyType::get());
  auto legacyIValue = c10::ivalue::Tuple::create(
      {std::string(kListTag), c10::IValue(children)});

  EXPECT_THROW(tensorFromIValue(legacyIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, listTensorNegativeBatchSizeThrows) {
  c10::impl::GenericList children(c10::AnyType::get());
  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kListTag),
      int64_t{-1},
      c10::IValue(children),
  });

  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, listTensorWrongPayloadTypeThrows) {
  // Construct malformed IValue: tag is "LIST" but payload is not a list
  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kListTag),
      int64_t{0},
      c10::IValue(42), // should be a list, not an int
  });

  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, listTensorWrongArityThrows) {
  // Construct malformed IValue: tag is "LIST" but tuple has wrong arity
  auto malformedIValue = c10::ivalue::Tuple::create({
      std::string(kListTag),
  });

  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, nonTupleWireThrowsA11Error) {
  EXPECT_THROW(
      tensorFromIValue(c10::IValue(int64_t{42})), facebook::a11::Error);
}

TEST(A11SerializationTest, emptyTupleWireThrowsA11Error) {
  auto malformedIValue = c10::ivalue::Tuple::create({});
  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, shortTupleWireThrowsA11Error) {
  auto malformedIValue =
      c10::ivalue::Tuple::create({std::string(kDenseTag), at::tensor({1})});
  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

// A trailing field is what a newer writer's append looks like to this reader,
// so it is ignored rather than rejected.
TEST(A11SerializationTest, longTupleWireIgnoresTrailingField) {
  auto wire = c10::ivalue::Tuple::create(
      {std::string(kDenseTag), at::tensor({1}), int64_t{0}, int64_t{0}});

  auto result = tensorFromIValue(wire);
  EXPECT_TRUE(
      as<const DenseTensor>(result.get())->tensor().equal(at::tensor({1})));
}

TEST(A11SerializationTest, nonStringTagThrowsA11Error) {
  auto malformedIValue = c10::ivalue::Tuple::create({int64_t{1}});
  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

TEST(A11SerializationTest, wrongFieldTypeThrowsA11Error) {
  auto malformedIValue = c10::ivalue::Tuple::create(
      {std::string(kDenseTag), int64_t{1}, int64_t{0}});
  EXPECT_THROW(tensorFromIValue(malformedIValue), facebook::a11::Error);
}

} // namespace
} // namespace facebook::a11
