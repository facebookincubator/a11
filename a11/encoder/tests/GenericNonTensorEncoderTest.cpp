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

#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "a11/Casts.h"
#include "a11/DictTensor.h"
#include "a11/GenericNonTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

class GenericNonTensorEncoderTest : public ::testing::Test,
                                    public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    // Poison fresh CPU allocations so a kernel that fails to write an
    // output position is caught here rather than reading a stale zero.
    test::installPoisoningAllocator();
    velox::memory::MemoryManager::testingSetInstance({});
  }

  void expectSingleOutputSchemaSupport(
      const velox::TypePtr& type,
      bool expectedSupport) {
    SCOPED_TRACE(
        ::testing::Message() << "schema=" << type->toString()
                             << ", expectedSupport=" << expectedSupport);
    auto vector = velox::BaseVector::create(type, 0, pool());
    auto meta = PassthroughFeature().build();
    if (!expectedSupport) {
      EXPECT_ANY_THROW(encode(vector, &meta));
      return;
    }

    TensorPtr result;
    EXPECT_NO_THROW({ result = encode(vector, &meta); });
    ASSERT_NE(result, nullptr);
    const auto* gnt = as<const GenericNonTensor>(result.get());
    ASSERT_NE(gnt, nullptr);
    EXPECT_EQ(gnt->batchSize(), 0);
  }

  template <typename TKey, typename TValue>
  void expectFlatNumericMapValues() {
    auto vector = makeMapVector<TKey, TValue>({
        {{static_cast<TKey>(10), static_cast<TValue>(1.5)},
         {static_cast<TKey>(20), static_cast<TValue>(2.5)}},
        {{static_cast<TKey>(30), static_cast<TValue>(3.5)}},
    });
    auto meta = PassthroughFeature().build();
    auto result = encode(vector, &meta);

    const auto* gnt = as<const GenericNonTensor>(result.get());
    ASSERT_NE(gnt, nullptr);
    ASSERT_EQ(gnt->batchSize(), 2);
    const auto row0 = gnt->values().at(0).toGenericDict();
    EXPECT_DOUBLE_EQ(row0.at(c10::IValue(10)).toDouble(), 1.5);
    EXPECT_DOUBLE_EQ(row0.at(c10::IValue(20)).toDouble(), 2.5);
    const auto row1 = gnt->values().at(1).toGenericDict();
    EXPECT_DOUBLE_EQ(row1.at(c10::IValue(30)).toDouble(), 3.5);
  }

  // Encodes `elements` as the values of one map entry per row, the arrays
  // splitting the stream at `offsets`, and checks every array's
  // Tuple(data, mask) against `expected`.
  template <typename T>
  void expectNumericArraysFromOneStream(
      const velox::VectorPtr& elements,
      const std::vector<velox::vector_size_t>& offsets,
      const std::vector<std::optional<T>>& expected) {
    const auto numRows = static_cast<velox::vector_size_t>(offsets.size());
    std::vector<velox::vector_size_t> mapOffsets(numRows);
    std::iota(mapOffsets.begin(), mapOffsets.end(), 0);
    auto vector = makeMapVector(
        mapOffsets,
        makeFlatVector<int32_t>(numRows, [](auto row) { return row; }),
        makeArrayVector(offsets, elements));
    auto meta = PassthroughFeature().build();
    auto result = encode(vector, &meta);

    const auto* gnt = as<const GenericNonTensor>(result.get());
    ASSERT_NE(gnt, nullptr);
    ASSERT_EQ(gnt->batchSize(), numRows);
    for (velox::vector_size_t row = 0; row < numRows; ++row) {
      SCOPED_TRACE(::testing::Message() << "row " << row);
      const auto begin = offsets[row];
      const auto end = row + 1 < numRows
          ? offsets[row + 1]
          : static_cast<velox::vector_size_t>(expected.size());
      std::vector<T> data;
      std::vector<bool> mask;
      for (auto i = begin; i < end; ++i) {
        data.push_back(expected[i].value_or(T{}));
        mask.push_back(expected[i].has_value());
      }
      const auto tuple =
          gnt->values().at(row).toGenericDict().at(c10::IValue(row)).toTuple();
      const auto actualData = tuple->elements()[0].toTensor();
      const auto actualMask = tuple->elements()[1].toTensor();
      ASSERT_EQ(actualData.numel(), end - begin);
      for (velox::vector_size_t i = 0; i < end - begin; ++i) {
        EXPECT_EQ(actualData.template data_ptr<T>()[i], data[i])
            << "element " << i;
        EXPECT_EQ(actualMask.template data_ptr<bool>()[i], mask[i])
            << "element " << i;
      }
    }
  }
};

namespace {

c10::impl::GenericDict rowDictAt(const GenericNonTensor& gnt, size_t row) {
  // Map-valued passthrough encodes one GenericDict IValue per batch row. These
  // helpers keep the tests focused on row contents.
  const auto& value = gnt.values().at(row);
  EXPECT_TRUE(value.isGenericDict());
  return value.toGenericDict();
}

c10::List<c10::IValue> dictListAt(
    const c10::impl::GenericDict& dict,
    int64_t key) {
  return dict.at(c10::IValue(key)).toList();
}

} // namespace

TEST_F(GenericNonTensorEncoderTest, singleFlatStrings) {
  auto vector = makeFlatVector<velox::StringView>({"hello", "world", "foo"});
  auto meta = GenericFeature().singleOutput().build();
  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  EXPECT_EQ(gnt->batchSize(), 3);
  EXPECT_EQ(gnt->values()[0].toStringRef(), "hello");
  EXPECT_EQ(gnt->values()[1].toStringRef(), "world");
  EXPECT_EQ(gnt->values()[2].toStringRef(), "foo");
}

TEST_F(GenericNonTensorEncoderTest, singleFlatStringsWithNulls) {
  auto vector = makeNullableFlatVector<velox::StringView>(
      {velox::StringView("abc"), std::nullopt, velox::StringView("def")});
  auto meta = GenericFeature().singleOutput().build();
  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  EXPECT_EQ(gnt->batchSize(), 3);
  EXPECT_EQ(gnt->values()[0].toStringRef(), "abc");
  EXPECT_TRUE(gnt->values()[1].isNone());
  EXPECT_EQ(gnt->values()[2].toStringRef(), "def");
}

TEST_F(GenericNonTensorEncoderTest, singleEmptyVector) {
  auto vector =
      makeFlatVector<velox::StringView>(std::vector<velox::StringView>{});
  auto meta = GenericFeature().singleOutput().build();
  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  EXPECT_EQ(gnt->batchSize(), 0);
}

TEST_F(GenericNonTensorEncoderTest, singleRejectsMapOfArrayStrings) {
  auto vector = makeMapVector(
      {0},
      makeFlatVector<int64_t>({10}),
      makeArrayVector<velox::StringView>({{velox::StringView("value")}}));
  auto meta = GenericFeature().singleOutput().build();

  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, passthroughMapOfArrayStrings) {
  // MAP<BIGINT, ARRAY<VARCHAR>> with two features across two batch rows.
  // The arrayVector is the flattened map value vector:
  //   row 0: 10 -> ["a", "b"], 20 -> ["c"]
  //   row 1: 10 -> ["d", "e"], 20 -> ["f"]
  auto arrayVector = makeArrayVector<velox::StringView>(
      {{velox::StringView("a"), velox::StringView("b")},
       {velox::StringView("c")},
       {velox::StringView("d"), velox::StringView("e")},
       {velox::StringView("f")}});

  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto mapOffsets = velox::allocateOffsets(2, pool());
  auto mapSizes = velox::allocateSizes(2, pool());
  auto rawOffsets = mapOffsets->asMutable<velox::vector_size_t>();
  auto rawSizes = mapSizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 0;
  rawSizes[0] = 2;
  rawOffsets[1] = 2;
  rawSizes[1] = 2;

  auto mapVector = std::make_shared<velox::MapVector>(
      pool(),
      velox::MAP(velox::BIGINT(), velox::ARRAY(velox::VARCHAR())),
      nullptr,
      2,
      mapOffsets,
      mapSizes,
      mapKeys,
      arrayVector);

  auto meta = PassthroughFeature().build();
  auto result = encode(mapVector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 2);

  auto row0 = rowDictAt(*gnt, 0);
  EXPECT_EQ(row0.size(), 2);
  auto row0Feature10 = dictListAt(row0, 10);
  EXPECT_EQ(row0Feature10.size(), 2);
  EXPECT_EQ(row0Feature10.get(0).toStringRef(), "a");
  EXPECT_EQ(row0Feature10.get(1).toStringRef(), "b");
  auto row0Feature20 = dictListAt(row0, 20);
  EXPECT_EQ(row0Feature20.size(), 1);
  EXPECT_EQ(row0Feature20.get(0).toStringRef(), "c");

  auto row1 = rowDictAt(*gnt, 1);
  EXPECT_EQ(row1.size(), 2);
  auto row1Feature10 = dictListAt(row1, 10);
  EXPECT_EQ(row1Feature10.size(), 2);
  EXPECT_EQ(row1Feature10.get(0).toStringRef(), "d");
  EXPECT_EQ(row1Feature10.get(1).toStringRef(), "e");
  auto row1Feature20 = dictListAt(row1, 20);
  EXPECT_EQ(row1Feature20.size(), 1);
  EXPECT_EQ(row1Feature20.get(0).toStringRef(), "f");
}

TEST_F(
    GenericNonTensorEncoderTest,
    passthroughMapOfDictionaryWrappedArrayStrings) {
  // The map values can be dictionary-wrapped independently from the map rows.
  // This verifies recursive passthrough follows decoded value indices instead
  // of reading the array value vector positionally. The "wrong" base value at
  // index 0 should never appear in the encoded result.
  auto baseArrayVector = makeArrayVector<velox::StringView>(
      {{velox::StringView("wrong")},
       {velox::StringView("a"), velox::StringView("b")},
       {velox::StringView("c")},
       {velox::StringView("d"), velox::StringView("e")},
       {velox::StringView("f")}});
  auto indices = makeIndices({1, 2, 3, 4});
  auto dictionaryArrayVector =
      velox::BaseVector::wrapInDictionary(nullptr, indices, 4, baseArrayVector);

  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto mapOffsets = velox::allocateOffsets(2, pool());
  auto mapSizes = velox::allocateSizes(2, pool());
  auto rawOffsets = mapOffsets->asMutable<velox::vector_size_t>();
  auto rawSizes = mapSizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 0;
  rawSizes[0] = 2;
  rawOffsets[1] = 2;
  rawSizes[1] = 2;

  auto mapVector = std::make_shared<velox::MapVector>(
      pool(),
      velox::MAP(velox::BIGINT(), velox::ARRAY(velox::VARCHAR())),
      nullptr,
      2,
      mapOffsets,
      mapSizes,
      mapKeys,
      dictionaryArrayVector);

  auto meta = PassthroughFeature().build();
  auto result = encode(mapVector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 2);
  auto row0 = rowDictAt(*gnt, 0);
  auto row0Feature10 = dictListAt(row0, 10);
  EXPECT_EQ(row0Feature10.size(), 2);
  EXPECT_EQ(row0Feature10.get(0).toStringRef(), "a");
  EXPECT_EQ(row0Feature10.get(1).toStringRef(), "b");
  auto row0Feature20 = dictListAt(row0, 20);
  EXPECT_EQ(row0Feature20.size(), 1);
  EXPECT_EQ(row0Feature20.get(0).toStringRef(), "c");

  auto row1 = rowDictAt(*gnt, 1);
  auto row1Feature10 = dictListAt(row1, 10);
  EXPECT_EQ(row1Feature10.size(), 2);
  EXPECT_EQ(row1Feature10.get(0).toStringRef(), "d");
  EXPECT_EQ(row1Feature10.get(1).toStringRef(), "e");
  auto row1Feature20 = dictListAt(row1, 20);
  EXPECT_EQ(row1Feature20.size(), 1);
  EXPECT_EQ(row1Feature20.get(0).toStringRef(), "f");
}

TEST_F(
    GenericNonTensorEncoderTest,
    passthroughMapDistinguishesPresentEmptyArrayFromMissingKey) {
  // Three rows for the same key:
  //   row 0 has key 10 with an empty array value
  //   row 1 has no key 10 entry at all
  //   row 2 has key 10 with one string
  // Present empty arrays must remain present as empty lists, while missing keys
  // are omitted from that row's dict.
  auto arrayVector = makeArrayVector<velox::StringView>(
      std::vector<std::vector<velox::StringView>>{
          {}, {velox::StringView("a")}});

  auto mapKeys = makeFlatVector<int64_t>({10, 10});
  auto mapOffsets = velox::allocateOffsets(3, pool());
  auto mapSizes = velox::allocateSizes(3, pool());
  auto rawOffsets = mapOffsets->asMutable<velox::vector_size_t>();
  auto rawSizes = mapSizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 0;
  rawSizes[0] = 1;
  rawOffsets[1] = 1;
  rawSizes[1] = 0;
  rawOffsets[2] = 1;
  rawSizes[2] = 1;

  auto mapVector = std::make_shared<velox::MapVector>(
      pool(),
      velox::MAP(velox::BIGINT(), velox::ARRAY(velox::VARCHAR())),
      nullptr,
      3,
      mapOffsets,
      mapSizes,
      mapKeys,
      arrayVector);

  auto meta = PassthroughFeature().build();
  auto result = encode(mapVector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 3);

  auto row0 = rowDictAt(*gnt, 0);
  ASSERT_EQ(row0.size(), 1);
  auto presentEmpty = dictListAt(row0, 10);
  EXPECT_EQ(presentEmpty.size(), 0);

  auto row1 = rowDictAt(*gnt, 1);
  EXPECT_FALSE(row1.contains(c10::IValue(10)));

  auto row2 = rowDictAt(*gnt, 2);
  ASSERT_EQ(row2.size(), 1);
  auto presentValue = dictListAt(row2, 10);
  ASSERT_EQ(presentValue.size(), 1);
  EXPECT_EQ(presentValue.get(0).toStringRef(), "a");
}

TEST_F(
    GenericNonTensorEncoderTest,
    passthroughMapTreatsNullArraysAsMissingAndPreservesNullStrings) {
  // Null ARRAY<VARCHAR> map values are treated like missing keys, matching
  // legacy behavior. Null VARCHAR elements inside a present array are kept as
  // None values because the array itself is still present.
  auto arrayVector = makeNullableArrayVector<std::string>({
      {{std::string("a"), std::nullopt}},
      std::nullopt,
      std::nullopt,
      {{std::string("b")}},
      {{std::nullopt, std::string("c")}},
  });
  auto mapKeys = makeFlatVector<int64_t>({10, 20, 30, 10, 20});
  auto mapVector = makeMapVector({0, 3}, mapKeys, arrayVector);

  auto meta = PassthroughFeature().build();
  auto result = encode(mapVector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 2);

  auto row0 = rowDictAt(*gnt, 0);
  auto row0Feature10 = dictListAt(row0, 10);
  ASSERT_EQ(row0Feature10.size(), 2);
  EXPECT_EQ(row0Feature10.get(0).toStringRef(), "a");
  EXPECT_TRUE(row0Feature10.get(1).isNone());
  EXPECT_FALSE(row0.contains(c10::IValue(20)));
  EXPECT_FALSE(row0.contains(c10::IValue(30)));

  auto row1 = rowDictAt(*gnt, 1);
  auto row1Feature10 = dictListAt(row1, 10);
  ASSERT_EQ(row1Feature10.size(), 1);
  EXPECT_EQ(row1Feature10.get(0).toStringRef(), "b");
  auto row1Feature20 = dictListAt(row1, 20);
  ASSERT_EQ(row1Feature20.size(), 2);
  EXPECT_TRUE(row1Feature20.get(0).isNone());
  EXPECT_EQ(row1Feature20.get(1).toStringRef(), "c");
  EXPECT_FALSE(row1.contains(c10::IValue(30)));
}

TEST_F(GenericNonTensorEncoderTest, passthroughMapUsesSchemaTypedValues) {
  const std::vector<std::vector<std::optional<std::string>>> arrays = {
      {std::string("a"), std::nullopt},
  };
  auto arrayVector = makeNullableArrayVector<std::string>(arrays);
  auto mapVector =
      makeMapVector({0}, makeFlatVector<int64_t>({10}), std::move(arrayVector));
  auto meta = PassthroughFeature().build();

  auto result = encode(mapVector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  const auto row = rowDictAt(*gnt, 0);
  EXPECT_EQ(*row.valueType(), *c10::ListType::create(c10::StringType::get()));

  const auto strings = dictListAt(row, 10);
  EXPECT_EQ(*strings.elementType(), *c10::StringType::get());
  ASSERT_EQ(strings.size(), 2);
  EXPECT_EQ(strings.get(0).toStringRef(), "a");
  EXPECT_TRUE(strings.get(1).isNone());
}

TEST_F(GenericNonTensorEncoderTest, singleWithInputOffset) {
  auto vector = makeFlatVector<velox::StringView>({"skip", "hello", "world"});
  auto meta = GenericFeature().singleOutput().build();
  auto result = encode(vector, &meta, 1, 2);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  EXPECT_EQ(gnt->batchSize(), 2);
  EXPECT_EQ(gnt->values()[0].toStringRef(), "hello");
  EXPECT_EQ(gnt->values()[1].toStringRef(), "world");
}

TEST_F(GenericNonTensorEncoderTest, passthroughMapWithInputOffset) {
  // Slicing the input range should renumber output rows starting at zero while
  // still reading the correct map entries from the original Velox vector.
  auto arrayVector = makeArrayVector<velox::StringView>(
      {{velox::StringView("skip")},
       {velox::StringView("hello")},
       {velox::StringView("world")}});
  auto mapKeys = makeFlatVector<int64_t>({10, 10, 10});
  auto mapVector = makeMapVector({0, 1, 2}, mapKeys, arrayVector);

  auto meta = PassthroughFeature().build();
  auto result = encode(mapVector, &meta, 1, 2);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 2);
  auto row0 = rowDictAt(*gnt, 0);
  auto row0Feature10 = dictListAt(row0, 10);
  ASSERT_EQ(row0Feature10.size(), 1);
  EXPECT_EQ(row0Feature10.get(0).toStringRef(), "hello");
  auto row1 = rowDictAt(*gnt, 1);
  auto row1Feature10 = dictListAt(row1, 10);
  ASSERT_EQ(row1Feature10.size(), 1);
  EXPECT_EQ(row1Feature10.get(0).toStringRef(), "world");
}

TEST_F(GenericNonTensorEncoderTest, passthroughFlatNumericMapPerRow) {
  auto vector = makeMapVector<int64_t, double>({
      {{10, 1.5}, {20, 2.5}},
      {},
      {{30, 3.5}},
  });
  auto meta = PassthroughFeature().build();
  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 3);
  auto row0 = rowDictAt(*gnt, 0);
  EXPECT_DOUBLE_EQ(row0.at(c10::IValue(10)).toDouble(), 1.5);
  EXPECT_DOUBLE_EQ(row0.at(c10::IValue(20)).toDouble(), 2.5);
  EXPECT_TRUE(rowDictAt(*gnt, 1).empty());
  EXPECT_DOUBLE_EQ(rowDictAt(*gnt, 2).at(c10::IValue(30)).toDouble(), 3.5);
}

TEST_F(
    GenericNonTensorEncoderTest,
    passthroughTopLevelBooleanUsesDeclaredIntPayload) {
  auto vector = makeNullableFlatVector<bool>({true, false, std::nullopt});
  auto meta = PassthroughFeature().build();

  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_NE(gnt, nullptr);
  EXPECT_EQ(*gnt->elementType(), *c10::IntType::get());
  ASSERT_EQ(gnt->values().size(), 3);
  EXPECT_EQ(gnt->values()[0].toInt(), 1);
  EXPECT_EQ(gnt->values()[1].toInt(), 0);
  EXPECT_TRUE(gnt->values()[2].isNone());
}

TEST_F(
    GenericNonTensorEncoderTest,
    passthroughTopLevelVarbinaryRowsAreOptionalTensors) {
  auto vector = makeNullableFlatVector<velox::StringView>(
      {velox::StringView("ab"), std::nullopt}, velox::VARBINARY());
  auto meta = PassthroughFeature().build();

  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_NE(gnt, nullptr);
  EXPECT_EQ(
      *gnt->elementType(), *c10::OptionalType::create(c10::TensorType::get()));
  ASSERT_EQ(gnt->values().size(), 2);
  EXPECT_TRUE(
      at::equal(
          gnt->values()[0].toTensor(),
          at::tensor({uint8_t{'a'}, uint8_t{'b'}}, at::kByte)));
  EXPECT_TRUE(gnt->values()[1].isNone());
}

TEST_F(GenericNonTensorEncoderTest, passthroughBooleanMapKeysMatchLegacy) {
  auto vector = makeMapVector(
      {0},
      makeFlatVector<bool>({true, false}),
      makeFlatVector<velox::StringView>({"yes", "no"}));
  auto meta = PassthroughFeature().build();

  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_NE(gnt, nullptr);
  const auto row = rowDictAt(*gnt, 0);
  EXPECT_EQ(*row.keyType(), *c10::IntType::get());
  ASSERT_EQ(row.size(), 2);
  EXPECT_EQ(row.at(c10::IValue(true)).toStringRef(), "yes");
  EXPECT_EQ(row.at(c10::IValue(false)).toStringRef(), "no");
}

TEST_F(GenericNonTensorEncoderTest, passthroughRejectsFeatureSelectors) {
  auto vector = makeFlatVector<int64_t>({1});
  auto idMetadata = GenericFeature().singleOutput().featureIds({10}).build();
  idMetadata.encoding()->set_passthrough(PassthroughMetadata{});
  EXPECT_THROW(encode(vector, &idMetadata), facebook::a11::Error);

  auto nameMetadata = GenericFeature()
                          .singleOutput()
                          .featureNameToId({{"feature", 10}})
                          .build();
  nameMetadata.encoding()->set_passthrough(PassthroughMetadata{});
  EXPECT_THROW(encode(vector, &nameMetadata), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, flatNumericMapValueTypeMatrix) {
  // Exercise representative integral-key and floating-value widths with
  // populated vectors rather than relying only on schema acceptance checks.
  expectFlatNumericMapValues<int32_t, float>();
  expectFlatNumericMapValues<int32_t, double>();
  expectFlatNumericMapValues<int64_t, float>();
  expectFlatNumericMapValues<int64_t, double>();
}

TEST_F(GenericNonTensorEncoderTest, flatMapPhysicalEncoding) {
  auto vector = makeNullableFlatMapVector<int32_t, double>({
      std::vector<std::pair<int32_t, std::optional<double>>>{
          {10, 1.5}, {20, std::nullopt}},
      std::nullopt,
      std::vector<std::pair<int32_t, std::optional<double>>>{},
  });
  auto meta = PassthroughFeature().build();
  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 3);
  const auto row0 = rowDictAt(*gnt, 0);
  ASSERT_EQ(row0.size(), 1);
  EXPECT_DOUBLE_EQ(row0.at(c10::IValue(10)).toDouble(), 1.5);
  EXPECT_TRUE(gnt->values().at(1).isNone());
  EXPECT_TRUE(rowDictAt(*gnt, 2).empty());
}

TEST_F(GenericNonTensorEncoderTest, singleNestedNumericMapPerRow) {
  auto innerKeys = makeFlatVector<int32_t>({100, 101, 200});
  auto innerValues = makeFlatVector<float>({1.0f, 1.5f, 2.0f});
  auto innerMaps = makeMapVector({0, 2}, innerKeys, innerValues);
  auto outerKeys = makeFlatVector<int32_t>({10, 20});
  auto vector = makeMapVector({0, 1}, outerKeys, innerMaps);
  auto meta = PassthroughFeature().build();
  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 2);
  auto row0 = rowDictAt(*gnt, 0);
  auto feature10 = row0.at(c10::IValue(10)).toGenericDict();
  EXPECT_DOUBLE_EQ(feature10.at(c10::IValue(100)).toDouble(), 1.0);
  EXPECT_DOUBLE_EQ(feature10.at(c10::IValue(101)).toDouble(), 1.5);
  auto row1 = rowDictAt(*gnt, 1);
  auto feature20 = row1.at(c10::IValue(20)).toGenericDict();
  EXPECT_DOUBLE_EQ(feature20.at(c10::IValue(200)).toDouble(), 2.0);
}

TEST_F(GenericNonTensorEncoderTest, nestedMapOmitsNullValuesLikeLegacy) {
  auto innerMaps = makeMapVector(
      {0},
      makeFlatVector<int32_t>({100, 101}),
      makeNullableFlatVector<double>({1.0, std::nullopt}));
  auto vector = makeMapVector({0}, makeFlatVector<int32_t>({10}), innerMaps);
  auto meta = PassthroughFeature().build();

  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  const auto inner = rowDictAt(*gnt, 0).at(c10::IValue(10)).toGenericDict();
  ASSERT_EQ(inner.size(), 1);
  EXPECT_DOUBLE_EQ(inner.at(c10::IValue(100)).toDouble(), 1.0);
  EXPECT_FALSE(inner.contains(c10::IValue(101)));
}

TEST_F(GenericNonTensorEncoderTest, eventBasedFeaturesNestedArrayMapPerRow) {
  // Two map values of type ARRAY<ARRAY<BIGINT>>:
  //   row 0: 10 -> [[1, null], [3]]
  //   row 1: 20 -> [[4]]
  // Numeric leaf arrays must remain per-event Tuple(data, mask) values.
  auto innerElements = makeNullableFlatVector<int64_t>(
      {int64_t{1}, std::nullopt, int64_t{3}, int64_t{4}});
  auto innerOffsets = velox::allocateOffsets(3, pool());
  auto innerSizes = velox::allocateSizes(3, pool());
  auto* rawInnerOffsets = innerOffsets->asMutable<velox::vector_size_t>();
  auto* rawInnerSizes = innerSizes->asMutable<velox::vector_size_t>();
  rawInnerOffsets[0] = 0;
  rawInnerSizes[0] = 2;
  rawInnerOffsets[1] = 2;
  rawInnerSizes[1] = 1;
  rawInnerOffsets[2] = 3;
  rawInnerSizes[2] = 1;
  auto innerArrays = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      3,
      innerOffsets,
      innerSizes,
      innerElements);

  auto outerOffsets = velox::allocateOffsets(2, pool());
  auto outerSizes = velox::allocateSizes(2, pool());
  auto* rawOuterOffsets = outerOffsets->asMutable<velox::vector_size_t>();
  auto* rawOuterSizes = outerSizes->asMutable<velox::vector_size_t>();
  rawOuterOffsets[0] = 0;
  rawOuterSizes[0] = 2;
  rawOuterOffsets[1] = 2;
  rawOuterSizes[1] = 1;
  auto outerArrays = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::ARRAY(velox::BIGINT())),
      nullptr,
      2,
      outerOffsets,
      outerSizes,
      innerArrays);

  auto vector =
      makeMapVector({0, 1}, makeFlatVector<int32_t>({10, 20}), outerArrays);
  auto meta = PassthroughFeature().build();
  auto result = encode(vector, &meta);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_NE(gnt, nullptr);
  ASSERT_EQ(gnt->batchSize(), 2);
  const auto row0Events = rowDictAt(*gnt, 0).at(c10::IValue(10)).toList();
  ASSERT_EQ(row0Events.size(), 2);
  const auto firstEvent = row0Events.get(0).toTuple();
  EXPECT_TRUE(firstEvent->elements()[0].toTensor().equal(
      at::tensor({int64_t{1}, int64_t{0}})));
  EXPECT_TRUE(firstEvent->elements()[1].toTensor().equal(
      at::tensor({int64_t{1}, int64_t{0}}, at::kLong).to(at::kBool)));
  const auto secondEvent = row0Events.get(1).toTuple();
  EXPECT_TRUE(
      secondEvent->elements()[0].toTensor().equal(at::tensor({int64_t{3}})));
  EXPECT_TRUE(secondEvent->elements()[1].toTensor().equal(
      at::tensor({int64_t{1}}, at::kLong).to(at::kBool)));

  const auto row1Events = rowDictAt(*gnt, 1).at(c10::IValue(20)).toList();
  ASSERT_EQ(row1Events.size(), 1);
  EXPECT_TRUE(row1Events.get(0).toTuple()->elements()[0].toTensor().equal(
      at::tensor({int64_t{4}})));
}

TEST_F(GenericNonTensorEncoderTest, numericArraysShareOneElementStream) {
  // Every numeric array reads the same element stream at its own offset, so
  // the first one's view of that stream is reused by the rest. Covers the
  // inputs whose view is built rather than borrowed: a dictionary over a
  // nullable base, and booleans, which are unpacked. The empty array and the
  // arrays after it check the offsets past the first.
  const std::vector<velox::vector_size_t> offsets{0, 3, 3, 5};

  // The indices reverse the base, so element i reads base element 7 - i.
  auto base = makeNullableFlatVector<int64_t>(
      {0, std::nullopt, 2, 3, std::nullopt, 5, 6, std::nullopt});
  auto dictionary = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices(8, [](auto row) { return 7 - row; }), 8, base);
  expectNumericArraysFromOneStream<int64_t>(
      dictionary,
      offsets,
      {std::nullopt, 6, 5, std::nullopt, 3, 2, std::nullopt, 0});

  const std::vector<std::optional<bool>> booleans{
      true, false, std::nullopt, true, true, std::nullopt, false, true};
  expectNumericArraysFromOneStream<bool>(
      makeNullableFlatVector<bool>(booleans), offsets, booleans);
}

TEST_F(GenericNonTensorEncoderTest, singleNumericRowPerRow) {
  auto vector = makeRowVector(
      {" 10", "20"},
      {
          makeNullableFlatVector<double>({1.0, std::nullopt, 3.0}),
          makeNullableFlatVector<double>({2.0, 4.0, std::nullopt}),
      });
  auto meta = PassthroughFeature().build();
  auto result = encode(vector, &meta, 1, 2);

  const auto* gnt = as<const GenericNonTensor>(result.get());
  ASSERT_EQ(gnt->batchSize(), 2);
  auto row0 = rowDictAt(*gnt, 0);
  EXPECT_FALSE(row0.contains(c10::IValue(10)));
  EXPECT_DOUBLE_EQ(row0.at(c10::IValue(20)).toDouble(), 4.0);
  auto row1 = rowDictAt(*gnt, 1);
  EXPECT_DOUBLE_EQ(row1.at(c10::IValue(10)).toDouble(), 3.0);
  EXPECT_FALSE(row1.contains(c10::IValue(20)));
}

TEST_F(GenericNonTensorEncoderTest, emptyRowRejectsNonEmptyBatch) {
  auto vector = makeRowVector(velox::ROW({}, {}), 1);
  auto meta = PassthroughFeature().build();

  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, rowRejectsDuplicateParsedFeatureIds) {
  auto vector = makeRowVector(
      {"10", "010"},
      {makeFlatVector<double>({1.0}), makeFlatVector<double>({2.0})});
  auto meta = PassthroughFeature().build();

  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, flatNumericMapSchemaMatrix) {
  const std::vector<std::pair<velox::TypePtr, bool>> keyTypes = {
      {velox::BOOLEAN(), true},
      {velox::TINYINT(), true},
      {velox::SMALLINT(), true},
      {velox::INTEGER(), true},
      {velox::BIGINT(), true},
      {velox::REAL(), true},
      {velox::DOUBLE(), true},
      {velox::VARCHAR(), true},
      {velox::VARBINARY(), false},
      {velox::ARRAY(velox::VARCHAR()), false},
      {velox::MAP(velox::INTEGER(), velox::DOUBLE()), false},
      {velox::ROW({"10"}, {velox::DOUBLE()}), false},
  };
  const std::vector<velox::TypePtr> valueTypes = {
      velox::BOOLEAN(),
      velox::INTEGER(),
      velox::BIGINT(),
      velox::REAL(),
      velox::DOUBLE(),
      velox::VARCHAR(),
      velox::VARBINARY(),
  };

  for (const auto& [keyType, expectedSupport] : keyTypes) {
    for (const auto& valueType : valueTypes) {
      expectSingleOutputSchemaSupport(
          velox::MAP(keyType, valueType), expectedSupport);
    }
  }
}

TEST_F(GenericNonTensorEncoderTest, arrayValueMapSchemaMatrix) {
  const std::vector<std::pair<velox::TypePtr, bool>> keyTypes = {
      {velox::SMALLINT(), true},
      {velox::INTEGER(), true},
      {velox::BIGINT(), true},
      {velox::VARCHAR(), true},
      {velox::VARBINARY(), false},
  };
  const std::vector<velox::TypePtr> elementTypes = {
      velox::VARCHAR(),
      velox::VARBINARY(),
      velox::INTEGER(),
      velox::ARRAY(velox::VARCHAR()),
  };

  for (const auto& [keyType, expectedSupport] : keyTypes) {
    for (const auto& elementType : elementTypes) {
      expectSingleOutputSchemaSupport(
          velox::MAP(keyType, velox::ARRAY(elementType)), expectedSupport);
    }
  }
}

TEST_F(GenericNonTensorEncoderTest, nestedMapSchemaMatrix) {
  const std::vector<velox::TypePtr> keyTypes = {
      velox::INTEGER(),
      velox::BIGINT(),
  };
  const std::vector<velox::TypePtr> valueTypes = {
      velox::REAL(),
      velox::DOUBLE(),
  };

  // The recursive generic path accepts all numeric key/leaf-width variants;
  // the former exact FME layout is one member of this matrix.
  for (const auto& outerKeyType : keyTypes) {
    for (const auto& innerKeyType : keyTypes) {
      for (const auto& innerValueType : valueTypes) {
        expectSingleOutputSchemaSupport(
            velox::MAP(outerKeyType, velox::MAP(innerKeyType, innerValueType)),
            true);
      }
    }
  }

  expectSingleOutputSchemaSupport(
      velox::MAP(
          velox::INTEGER(),
          velox::MAP(
              velox::INTEGER(), velox::MAP(velox::INTEGER(), velox::REAL()))),
      true);
  expectSingleOutputSchemaSupport(
      velox::MAP(
          velox::INTEGER(),
          velox::ARRAY(velox::MAP(velox::INTEGER(), velox::REAL()))),
      true);
  expectSingleOutputSchemaSupport(
      velox::MAP(velox::INTEGER(), velox::ROW({"10"}, {velox::DOUBLE()})),
      true);
}

TEST_F(GenericNonTensorEncoderTest, rowAndTopLevelSchemaMatrix) {
  const std::vector<std::pair<velox::TypePtr, bool>> schemas = {
      {velox::VARCHAR(), true},
      {velox::VARBINARY(), true},
      {velox::BOOLEAN(), true},
      {velox::INTEGER(), true},
      {velox::DOUBLE(), true},
      {velox::ARRAY(velox::VARCHAR()), true},
      {velox::ARRAY(velox::BIGINT()), true},
      {velox::ARRAY(velox::ARRAY(velox::BIGINT())), true},
      {velox::ARRAY(
           velox::MAP(velox::VARCHAR(), velox::ARRAY(velox::DOUBLE()))),
       true},
      {velox::ARRAY(velox::MAP(velox::VARBINARY(), velox::DOUBLE())), false},
      {velox::ROW({"10"}, {velox::DOUBLE()}), true},
      {velox::ROW(
           {"10", "20", "30"},
           {velox::DOUBLE(), velox::DOUBLE(), velox::DOUBLE()}),
       true},
      {velox::ROW({}, {}), false},
      {velox::ROW({"not_an_id"}, {velox::DOUBLE()}), false},
      {velox::ROW({"10"}, {velox::REAL()}), true},
      {velox::ROW({"10", "20"}, {velox::DOUBLE(), velox::REAL()}), true},
      {velox::ROW({"10", "20"}, {velox::VARCHAR(), velox::VARBINARY()}), false},
      {velox::ROW({"10", "010"}, {velox::DOUBLE(), velox::DOUBLE()}), false},
      {velox::ROW({"10"}, {velox::MAP(velox::INTEGER(), velox::DOUBLE())}),
       true},
      {velox::ROW({"10"}, {velox::ARRAY(velox::ARRAY(velox::BIGINT()))}), true},
      {velox::ARRAY(velox::ROW({"10"}, {velox::DOUBLE()})), true},
  };

  for (const auto& [type, supported] : schemas) {
    expectSingleOutputSchemaSupport(type, supported);
  }
}

TEST_F(GenericNonTensorEncoderTest, configuredGenericRejectsRecursiveShapes) {
  auto vector = makeMapVector<int32_t, double>({{{10, 1.0}}});
  auto meta = GenericFeature().singleOutput().build();
  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, rejectsUnsupportedOutputFormat) {
  auto vector = makeFlatVector<velox::StringView>({"hello"});
  auto meta = GenericFeature().combinedOutput().build();
  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, rejectsDictOutputForFlatString) {
  auto vector = makeFlatVector<velox::StringView>({"hello"});
  auto meta = GenericFeature().dictOutput().featureIds({10}).build();
  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(
    GenericNonTensorEncoderTest,
    dictMapScalarStringsPreservesSchemaAndNulls) {
  // Metadata order is part of the DictTensor contract. Feature 30 never
  // appears, but it still gets a length-B GenericNonTensor full of None.
  // Duplicate map keys use the last non-null value; null keys and values are
  // skipped, so the trailing null for feature 10 in row 2 does not erase the
  // earlier string.
  auto keys =
      makeNullableFlatVector<int64_t>({10, std::nullopt, 99, 10, 20, 10, 10});
  auto values = makeNullableFlatVector<velox::StringView>(
      {velox::StringView("first"),
       velox::StringView("ignored"),
       velox::StringView("unselected"),
       velox::StringView("last"),
       std::nullopt,
       velox::StringView("before"),
       std::nullopt});
  auto vector = makeMapVector({0, 5, 5}, keys, values, {1});
  auto meta = GenericFeature().dictOutput().featureIds({20, 10, 30}).build();

  auto result = encode(vector, &meta);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->batchSize(), 3);
  ASSERT_EQ(dict->size(), 3);
  EXPECT_EQ(dict->keyAt(0), 20);
  EXPECT_EQ(dict->keyAt(1), 10);
  EXPECT_EQ(dict->keyAt(2), 30);
  EXPECT_FALSE(dict->get(99));

  const auto* feature20 = as<const GenericNonTensor>(dict->get(20).get());
  const auto* feature10 = as<const GenericNonTensor>(dict->get(10).get());
  const auto* feature30 = as<const GenericNonTensor>(dict->get(30).get());
  ASSERT_EQ(feature20->batchSize(), 3);
  ASSERT_EQ(feature10->batchSize(), 3);
  ASSERT_EQ(feature30->batchSize(), 3);
  EXPECT_TRUE(feature20->values()[0].isNone());
  EXPECT_TRUE(feature20->values()[1].isNone());
  EXPECT_TRUE(feature20->values()[2].isNone());
  EXPECT_EQ(feature10->values()[0].toStringRef(), "last");
  EXPECT_TRUE(feature10->values()[1].isNone());
  EXPECT_EQ(feature10->values()[2].toStringRef(), "before");
  EXPECT_TRUE(feature30->values()[0].isNone());
  EXPECT_TRUE(feature30->values()[1].isNone());
  EXPECT_TRUE(feature30->values()[2].isNone());
}

TEST_F(GenericNonTensorEncoderTest, dictMapSupportsIntegerKeys) {
  auto keys = makeFlatVector<int32_t>({7});
  auto values = makeFlatVector<velox::StringView>({velox::StringView("seven")});
  auto vector = makeMapVector({0}, keys, values);
  auto meta = GenericFeature().dictOutput().featureIds({7}).build();

  auto result = encode(vector, &meta);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->batchSize(), 1);
  ASSERT_EQ(dict->size(), 1);
  const auto* feature7 = as<const GenericNonTensor>(dict->get(7).get());
  ASSERT_EQ(feature7->batchSize(), 1);
  EXPECT_EQ(feature7->values()[0].toStringRef(), "seven");
}

TEST_F(GenericNonTensorEncoderTest, listMapSingletonPreservesFeatureAxis) {
  auto vector =
      makeMapVector<int64_t, std::string>({{{10, "present"}}, {}, {{10, ""}}});
  auto meta = GenericFeature().listOutput().featureIds({10}).build();

  auto result = encode(vector, &meta);
  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->batchSize(), 3);
  ASSERT_EQ(list->size(), 1);

  const auto* feature10 = as<const GenericNonTensor>(list->at(0).get());
  ASSERT_EQ(feature10->batchSize(), 3);
  ASSERT_EQ(feature10->values().size(), 3);
  EXPECT_EQ(feature10->values()[0].toStringRef(), "present");
  EXPECT_TRUE(feature10->values()[1].isNone());
  ASSERT_TRUE(feature10->values()[2].isString());
  EXPECT_EQ(feature10->values()[2].toStringRef(), "");
}

TEST_F(
    GenericNonTensorEncoderTest,
    listMapScalarStringsPreservesMetadataOrderAndNulls) {
  auto keys = makeFlatVector<int64_t>({10, 20, 10});
  auto values = makeFlatVector<velox::StringView>(
      {velox::StringView("ten-0"),
       velox::StringView("twenty-0"),
       velox::StringView("ten-1")});
  auto vector = makeMapVector({0, 2}, keys, values);
  auto meta = GenericFeature().listOutput().featureIds({20, 30, 10}).build();

  auto result = encode(vector, &meta);
  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->batchSize(), 2);
  ASSERT_EQ(list->size(), 3);

  const auto* feature20 = as<const GenericNonTensor>(list->at(0).get());
  const auto* feature30 = as<const GenericNonTensor>(list->at(1).get());
  const auto* feature10 = as<const GenericNonTensor>(list->at(2).get());
  EXPECT_EQ(feature20->values()[0].toStringRef(), "twenty-0");
  EXPECT_TRUE(feature20->values()[1].isNone());
  EXPECT_TRUE(feature30->values()[0].isNone());
  EXPECT_TRUE(feature30->values()[1].isNone());
  EXPECT_EQ(feature10->values()[0].toStringRef(), "ten-0");
  EXPECT_EQ(feature10->values()[1].toStringRef(), "ten-1");
}

TEST_F(GenericNonTensorEncoderTest, listRowKeepsEmptyProjectionBatchSize) {
  auto vector = makeRowVector(
      {"10"},
      {makeFlatVector<velox::StringView>(
          {velox::StringView("a"), velox::StringView("b")})});
  auto meta = GenericFeature().listOutput().featureIds({}).build();

  auto result = encode(vector, &meta);
  const auto* list = as<const ListTensor>(result.get());
  EXPECT_EQ(list->batchSize(), 2);
  EXPECT_EQ(list->size(), 0);
}

TEST_F(
    GenericNonTensorEncoderTest,
    listRowUsesMetadataOrderAndMissingChildren) {
  auto vector = makeRowVector(
      {"10", "20"},
      {makeNullableFlatVector<velox::StringView>(
           {velox::StringView("a"), std::nullopt, velox::StringView("c")}),
       makeFlatVector<velox::StringView>(
           {velox::StringView("x"),
            velox::StringView("ignored-parent-null"),
            velox::StringView("z")})},
      [](velox::vector_size_t row) { return row == 1; });
  auto meta = GenericFeature().listOutput().featureIds({20, 30, 10}).build();

  auto result = encode(vector, &meta);
  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->batchSize(), 3);
  ASSERT_EQ(list->size(), 3);
  const auto* feature20 = as<const GenericNonTensor>(list->at(0).get());
  const auto* feature30 = as<const GenericNonTensor>(list->at(1).get());
  const auto* feature10 = as<const GenericNonTensor>(list->at(2).get());
  EXPECT_EQ(feature20->values()[0].toStringRef(), "x");
  EXPECT_TRUE(feature20->values()[1].isNone());
  EXPECT_EQ(feature20->values()[2].toStringRef(), "z");
  EXPECT_TRUE(feature30->values()[0].isNone());
  EXPECT_TRUE(feature30->values()[1].isNone());
  EXPECT_TRUE(feature30->values()[2].isNone());
  EXPECT_EQ(feature10->values()[0].toStringRef(), "a");
  EXPECT_TRUE(feature10->values()[1].isNone());
  EXPECT_EQ(feature10->values()[2].toStringRef(), "c");
}

TEST_F(
    GenericNonTensorEncoderTest,
    dictRowUsesMetadataOrderAndMissingChildren) {
  auto vector = makeRowVector(
      {"10", "20"},
      {makeNullableFlatVector<velox::StringView>(
           {velox::StringView("a"), std::nullopt, velox::StringView("c")}),
       makeFlatVector<velox::StringView>(
           {velox::StringView("x"),
            velox::StringView("ignored-parent-null"),
            velox::StringView("z")})},
      [](velox::vector_size_t row) { return row == 1; });
  auto meta = GenericFeature().dictOutput().featureIds({20, 30, 10}).build();

  auto result = encode(vector, &meta);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->batchSize(), 3);
  ASSERT_EQ(dict->size(), 3);
  EXPECT_EQ(dict->keyAt(0), 20);
  EXPECT_EQ(dict->keyAt(1), 30);
  EXPECT_EQ(dict->keyAt(2), 10);

  const auto* feature20 = as<const GenericNonTensor>(dict->get(20).get());
  const auto* feature30 = as<const GenericNonTensor>(dict->get(30).get());
  const auto* feature10 = as<const GenericNonTensor>(dict->get(10).get());
  EXPECT_EQ(feature20->values()[0].toStringRef(), "x");
  EXPECT_TRUE(feature20->values()[1].isNone());
  EXPECT_EQ(feature20->values()[2].toStringRef(), "z");
  EXPECT_TRUE(feature30->values()[0].isNone());
  EXPECT_TRUE(feature30->values()[1].isNone());
  EXPECT_TRUE(feature30->values()[2].isNone());
  EXPECT_EQ(feature10->values()[0].toStringRef(), "a");
  EXPECT_TRUE(feature10->values()[1].isNone());
  EXPECT_EQ(feature10->values()[2].toStringRef(), "c");
}

TEST_F(GenericNonTensorEncoderTest, dictRequiresExplicitFeatureIds) {
  auto map = makeMapVector(
      {0},
      makeFlatVector<int64_t>({10}),
      makeFlatVector<velox::StringView>({velox::StringView("a")}));
  auto row = makeRowVector(
      {"10"}, {makeFlatVector<velox::StringView>({velox::StringView("a")})});
  auto meta = GenericFeature().dictOutput().build();

  EXPECT_THROW(encode(map, &meta), facebook::a11::Error);
  EXPECT_THROW(encode(row, &meta), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, dictExplicitEmptySchemaKeepsRootBatch) {
  auto vector = makeMapVector(
      {0, 1},
      makeFlatVector<int64_t>({10}),
      makeFlatVector<velox::StringView>({velox::StringView("a")}));
  auto meta = GenericFeature().dictOutput().featureIds({}).build();

  auto result = encode(vector, &meta);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  EXPECT_EQ(dict->batchSize(), 2);
  EXPECT_EQ(dict->size(), 0);
}

TEST_F(
    GenericNonTensorEncoderTest,
    dictMapHandlesWrappedSlicedAndConstantRows) {
  auto keyIndices = makeIndices({1, 1, 2});
  auto keys = velox::BaseVector::wrapInDictionary(
      nullptr, keyIndices, 3, makeFlatVector<int64_t>({999, 10, 20}));
  auto valueIndices = makeIndices({1, 2, 3});
  auto values = velox::BaseVector::wrapInDictionary(
      nullptr,
      valueIndices,
      3,
      makeFlatVector<velox::StringView>(
          {velox::StringView("wrong"),
           velox::StringView("zero"),
           velox::StringView(""),
           velox::StringView("two")}));
  auto base = makeMapVector({0, 1, 2}, keys, values);

  // Logical rows are {base row 2, null, base row 1, base row 2}. Encoding the
  // middle slice must produce None followed by the exact present empty string.
  auto indices = makeIndices({2, 0, 1, 2});
  auto nulls = makeNulls({false, true, false, false});
  auto wrapped = velox::BaseVector::wrapInDictionary(nulls, indices, 4, base);
  auto meta = GenericFeature().dictOutput().featureIds({20, 10}).build();
  auto slicedResult = encode(wrapped, &meta, 1, 2);
  const auto* sliced = as<const DictTensor<int64_t>>(slicedResult.get());
  ASSERT_EQ(sliced->batchSize(), 2);
  const auto* sliced20 = as<const GenericNonTensor>(sliced->get(20).get());
  const auto* sliced10 = as<const GenericNonTensor>(sliced->get(10).get());
  EXPECT_TRUE(sliced20->values()[0].isNone());
  EXPECT_TRUE(sliced20->values()[1].isNone());
  EXPECT_TRUE(sliced10->values()[0].isNone());
  ASSERT_TRUE(sliced10->values()[1].isString());
  EXPECT_EQ(sliced10->values()[1].toStringRef(), "");

  // A constant-wrapped complex vector must translate every logical row back
  // to the selected base map row before reading map offsets.
  auto constant = velox::BaseVector::wrapInConstant(3, 2, base);
  auto constantMeta = GenericFeature().dictOutput().featureIds({20}).build();
  auto constantResult = encode(constant, &constantMeta);
  const auto* constantDict =
      as<const DictTensor<int64_t>>(constantResult.get());
  const auto* constant20 =
      as<const GenericNonTensor>(constantDict->get(20).get());
  ASSERT_EQ(constant20->batchSize(), 3);
  EXPECT_EQ(constant20->values()[0].toStringRef(), "two");
  EXPECT_EQ(constant20->values()[1].toStringRef(), "two");
  EXPECT_EQ(constant20->values()[2].toStringRef(), "two");
}

TEST_F(GenericNonTensorEncoderTest, dictRowHandlesWrappedSlicedChildren) {
  auto child10 = velox::BaseVector::wrapInDictionary(
      nullptr,
      makeIndices({1, 2, 1}),
      3,
      makeFlatVector<velox::StringView>(
          {velox::StringView("wrong"),
           velox::StringView("a"),
           velox::StringView("b")}));
  auto child20 = velox::BaseVector::wrapInConstant(
      3, 0, makeFlatVector<velox::StringView>({velox::StringView("constant")}));
  auto base = makeRowVector({"10", "20"}, {child10, child20});
  auto wrapped = velox::BaseVector::wrapInDictionary(
      makeNulls({false, true, false}), makeIndices({2, 0, 1}), 3, base);
  auto meta = GenericFeature().dictOutput().featureIds({20, 30, 10}).build();

  auto result = encode(wrapped, &meta, 1, 2);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->batchSize(), 2);
  const auto* feature20 = as<const GenericNonTensor>(dict->get(20).get());
  const auto* feature30 = as<const GenericNonTensor>(dict->get(30).get());
  const auto* feature10 = as<const GenericNonTensor>(dict->get(10).get());
  EXPECT_TRUE(feature20->values()[0].isNone());
  EXPECT_EQ(feature20->values()[1].toStringRef(), "constant");
  EXPECT_TRUE(feature30->values()[0].isNone());
  EXPECT_TRUE(feature30->values()[1].isNone());
  EXPECT_TRUE(feature10->values()[0].isNone());
  EXPECT_EQ(feature10->values()[1].toStringRef(), "b");

  auto emptyMeta = GenericFeature().dictOutput().featureIds({}).build();
  auto emptyResult = encode(wrapped, &emptyMeta, 0, 2);
  const auto* empty = as<const DictTensor<int64_t>>(emptyResult.get());
  EXPECT_EQ(empty->batchSize(), 2);
  EXPECT_EQ(empty->size(), 0);
}

TEST_F(GenericNonTensorEncoderTest, dictZeroRowsKeepsExplicitBatch) {
  auto vector = velox::BaseVector::create(
      velox::MAP(velox::BIGINT(), velox::VARCHAR()), 0, pool());
  auto meta = GenericFeature().dictOutput().featureIds({}).build();

  auto result = encode(vector, &meta);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  EXPECT_EQ(dict->batchSize(), 0);
  EXPECT_EQ(dict->size(), 0);
}

TEST_F(GenericNonTensorEncoderTest, dictRejectsDuplicateConfiguredIds) {
  auto vector = makeMapVector(
      {0},
      makeFlatVector<int64_t>({10}),
      makeFlatVector<velox::StringView>({velox::StringView("a")}));
  auto meta = GenericFeature().dictOutput().featureIds({10, 10}).build();

  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, listValidatesFeatureIds) {
  auto map = makeMapVector(
      {0},
      makeFlatVector<int64_t>({10}),
      makeFlatVector<velox::StringView>({velox::StringView("a")}));

  auto missingIds = GenericFeature().listOutput().build();
  EXPECT_THROW(encode(map, &missingIds), facebook::a11::Error);

  auto duplicateIds =
      GenericFeature().listOutput().featureIds({10, 10}).build();
  EXPECT_THROW(encode(map, &duplicateIds), facebook::a11::Error);
}

namespace {

using OptionalStrings = std::vector<std::optional<std::string>>;
using NullableStringArrays = std::vector<std::optional<OptionalStrings>>;

// One row of an ARRAY<VARCHAR> feature: a List[Optional[str]], typed as such
// even when empty.
void expectStringList(
    const c10::IValue& value,
    const OptionalStrings& expected) {
  ASSERT_TRUE(value.isList());
  EXPECT_EQ(value.type()->repr_str(), "List[Optional[str]]");
  EXPECT_EQ(value.to<OptionalStrings>(), expected);
}

} // namespace

TEST_F(GenericNonTensorEncoderTest, dictMapStringListsKeepNullsAndEmptyLists) {
  // Multi-valued text. Row 0 has a null element and an empty array; row 1 is a
  // null map; in row 2 the later null array of feature 10 is absent rather
  // than erasing the earlier list, and key 99 is not selected.
  auto keys = makeFlatVector<int64_t>({10, 20, 10, 10, 99});
  auto values = makeNullableArrayVector<std::string>(NullableStringArrays{
      OptionalStrings{"a", std::nullopt, ""},
      OptionalStrings{},
      OptionalStrings{"b"},
      std::nullopt,
      OptionalStrings{"unselected"},
  });
  auto vector = makeMapVector({0, 2, 2}, keys, values, {1});
  auto meta = GenericFeature().dictOutput().featureIds({10, 20, 30}).build();

  auto result = encode(vector, &meta);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->batchSize(), 3);
  ASSERT_EQ(dict->size(), 3);
  const auto& feature10 =
      as<const GenericNonTensor>(dict->get(10).get())->values();
  const auto& feature20 =
      as<const GenericNonTensor>(dict->get(20).get())->values();
  const auto& feature30 =
      as<const GenericNonTensor>(dict->get(30).get())->values();
  ASSERT_EQ(feature10.size(), 3);
  ASSERT_EQ(feature20.size(), 3);
  ASSERT_EQ(feature30.size(), 3);
  expectStringList(feature10[0], {"a", std::nullopt, ""});
  EXPECT_TRUE(feature10[1].isNone());
  expectStringList(feature10[2], {"b"});
  expectStringList(feature20[0], {});
  EXPECT_TRUE(feature20[1].isNone());
  EXPECT_TRUE(feature20[2].isNone());
  for (const auto& value : feature30) {
    EXPECT_TRUE(value.isNone());
  }
}

TEST_F(GenericNonTensorEncoderTest, listRowStringListsReadEachChild) {
  // Row 1's parent is null, so both features stay None there even though the
  // children hold values.
  auto vector = makeRowVector(
      {"10", "20"},
      {makeNullableArrayVector<std::string>(NullableStringArrays{
           OptionalStrings{"a"}, OptionalStrings{"hidden"}, std::nullopt}),
       makeNullableArrayVector<std::string>(NullableStringArrays{
           OptionalStrings{},
           OptionalStrings{"hidden"},
           OptionalStrings{"c", std::nullopt}})},
      [](velox::vector_size_t row) { return row == 1; });
  auto meta = GenericFeature().listOutput().featureIds({20, 10}).build();

  auto result = encode(vector, &meta);
  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->batchSize(), 3);
  ASSERT_EQ(list->size(), 2);
  const auto& feature20 =
      as<const GenericNonTensor>(list->at(0).get())->values();
  const auto& feature10 =
      as<const GenericNonTensor>(list->at(1).get())->values();
  expectStringList(feature20[0], {});
  EXPECT_TRUE(feature20[1].isNone());
  expectStringList(feature20[2], {"c", std::nullopt});
  expectStringList(feature10[0], {"a"});
  EXPECT_TRUE(feature10[1].isNone());
  EXPECT_TRUE(feature10[2].isNone());
}

TEST_F(GenericNonTensorEncoderTest, singleWithOneIdReturnsThatFeature) {
  auto strings = makeMapVector<int32_t, std::string>(
      {{{10, "ten"}, {20, "twenty"}}, {}, {{20, ""}}});
  auto meta = GenericFeature().singleOutput().featureIds({20}).build();
  auto result = encode(strings, &meta);
  const auto& values = as<const GenericNonTensor>(result.get())->values();
  ASSERT_EQ(values.size(), 3);
  EXPECT_EQ(values[0].toStringRef(), "twenty");
  EXPECT_TRUE(values[1].isNone());
  EXPECT_EQ(values[2].toStringRef(), "");

  auto lists = makeMapVector(
      {0, 1},
      makeFlatVector<int32_t>({10, 20}),
      makeNullableArrayVector<std::string>(
          NullableStringArrays{OptionalStrings{"x", "y"}, std::nullopt}));
  auto listMeta = GenericFeature().singleOutput().featureIds({10}).build();
  auto listResult = encode(lists, &listMeta);
  const auto& listValues =
      as<const GenericNonTensor>(listResult.get())->values();
  ASSERT_EQ(listValues.size(), 2);
  expectStringList(listValues[0], {"x", "y"});
  EXPECT_TRUE(listValues[1].isNone());

  auto row = makeRowVector(
      {"10"}, {makeNullableFlatVector<std::string>({"a", std::nullopt})});
  auto rowResult = encode(row, &listMeta);
  const auto& rowValues = as<const GenericNonTensor>(rowResult.get())->values();
  ASSERT_EQ(rowValues.size(), 2);
  EXPECT_EQ(rowValues[0].toStringRef(), "a");
  EXPECT_TRUE(rowValues[1].isNone());
}

TEST_F(GenericNonTensorEncoderTest, singleRejectsSeveralIds) {
  auto vector = makeMapVector<int32_t, std::string>({{{10, "a"}, {20, "b"}}});
  auto meta = GenericFeature().singleOutput().featureIds({10, 20}).build();
  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(GenericNonTensorEncoderTest, dictRejectsNonStringArrayValues) {
  auto vector = makeMapVector(
      {0}, makeFlatVector<int32_t>({10}), makeArrayVector<int64_t>({{1, 2}}));
  auto meta = GenericFeature().dictOutput().featureIds({10}).build();
  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

} // namespace facebook::a11::encoder
