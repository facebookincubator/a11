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
#include <optional>
#include <string>
#include <vector>

#include <ATen/ATen.h>
#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/WeightedStringEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

namespace {

void expectWeightedStringJagged(
    const TensorBase& tensor,
    const std::vector<int64_t>& expectedBoundaries,
    const std::vector<std::string>& expectedKeys,
    const at::Tensor& expectedWeights,
    JaggedRepr expectedRepr = JaggedRepr::Offsets) {
  const auto* jagged = as<const JaggedTensor>(&tensor);
  EXPECT_EQ(jagged->repr(), expectedRepr);
  EXPECT_TRUE(
      jagged->boundaries().equal(at::tensor(expectedBoundaries, at::kLong)));

  const auto* list = as<const ListTensor>(jagged->values().get());
  ASSERT_EQ(list->size(), 2u);
  EXPECT_EQ(list->batchSize(), static_cast<int64_t>(expectedKeys.size()));

  const auto* keys = as<const GenericNonTensor>(list->at(0).get());
  ASSERT_NE(keys->elementType(), nullptr);
  EXPECT_EQ(*keys->elementType(), *c10::StringType::get());
  ASSERT_EQ(keys->values().size(), expectedKeys.size());
  for (size_t i = 0; i < expectedKeys.size(); ++i) {
    ASSERT_TRUE(keys->values()[i].isString());
    EXPECT_EQ(keys->values()[i].toStringRef(), expectedKeys[i]);
  }

  const auto* weights = as<const DenseTensor>(list->at(1).get());
  EXPECT_EQ(weights->tensor().scalar_type(), expectedWeights.scalar_type());
  EXPECT_TRUE(weights->tensor().equal(expectedWeights));
}

} // namespace

class WeightedStringEncoderTest : public ::testing::Test,
                                  public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    test::installPoisoningAllocator();
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
  }
};

TEST_F(WeightedStringEncoderTest, mapDictAndLengthsWithNulls) {
  // 3 rows:
  //   row 0: {1: {"a": 1.0, null: 2.0, "b": null, "c": 3.0}, 2: {"x": 4.0}}
  //   row 1: null outer row
  //   row 2: {1: {"d": 5.0}, 2: null inner map}
  auto innerMap = makeMapVector(
      {0, 4, 5, 6},
      makeNullableFlatVector<std::string>(
          {"a", std::nullopt, "b", "c", "x", "d"}),
      makeNullableFlatVector<float>(
          {1.0f, 2.0f, std::nullopt, 3.0f, 4.0f, 5.0f}),
      {3});
  auto outerMap = makeMapVector(
      {0, 2, 2}, makeFlatVector<int32_t>({1, 2, 1, 2}), innerMap, {1});

  auto offsetsMeta = JaggedFeature()
                         .dictOutput()
                         .featureIds({1, 2, 99})
                         .valueEncoding(WeightedStringFeature())
                         .build();
  auto offsetsResult = encode(outerMap, &offsetsMeta);
  const auto* dict = as<const DictIntTensor>(offsetsResult.get());
  ASSERT_EQ(dict->batchSize(), 3);
  ASSERT_EQ(dict->size(), 3u);
  EXPECT_EQ(dict->keyAt(0), 1);
  EXPECT_EQ(dict->keyAt(1), 2);
  EXPECT_EQ(dict->keyAt(2), 99);
  expectWeightedStringJagged(
      *dict->valueAt(0),
      {0, 2, 2},
      {"a", "c", "d"},
      at::tensor({1.0f, 3.0f, 5.0f}, at::kFloat));
  expectWeightedStringJagged(
      *dict->valueAt(1), {0, 1, 1}, {"x"}, at::tensor({4.0f}, at::kFloat));
  expectWeightedStringJagged(
      *dict->valueAt(2), {0, 0, 0}, {}, at::empty({0}, at::kFloat));

  auto lengthsMeta = JaggedFeature()
                         .dictOutput()
                         .lengths()
                         .featureIds({1, 2})
                         .valueEncoding(WeightedStringFeature())
                         .build();
  auto lengthsResult = encode(outerMap, &lengthsMeta);
  const auto* lengthsDict = as<const DictIntTensor>(lengthsResult.get());
  expectWeightedStringJagged(
      *lengthsDict->valueAt(0),
      {2, 0, 1},
      {"a", "c", "d"},
      at::tensor({1.0f, 3.0f, 5.0f}, at::kFloat),
      JaggedRepr::Lengths);
  expectWeightedStringJagged(
      *lengthsDict->valueAt(1),
      {1, 0, 0},
      {"x"},
      at::tensor({4.0f}, at::kFloat),
      JaggedRepr::Lengths);
}

TEST_F(WeightedStringEncoderTest, mapListSingleAndEmptyFeatureIds) {
  auto innerMap = makeMapVector(
      {0, 2},
      makeFlatVector<std::string>({"k1", "k2", "k3"}),
      makeFlatVector<double>({1.5, 2.5, 3.5}));
  auto outerMap =
      makeMapVector({0, 1}, makeFlatVector<int64_t>({10, 20}), innerMap);

  auto listMeta = JaggedFeature()
                      .listOutput()
                      .featureIds({20, 10})
                      .valueEncoding(WeightedStringFeature())
                      .build();
  auto listResult = encode(outerMap, &listMeta);
  const auto* list = as<const ListTensor>(listResult.get());
  ASSERT_EQ(list->batchSize(), 2);
  ASSERT_EQ(list->size(), 2u);
  expectWeightedStringJagged(
      *list->at(0), {0, 0}, {"k3"}, at::tensor({3.5}, at::kDouble));
  expectWeightedStringJagged(
      *list->at(1), {0, 2}, {"k1", "k2"}, at::tensor({1.5, 2.5}, at::kDouble));

  auto singleMeta = JaggedFeature()
                        .singleOutput()
                        .featureIds({10})
                        .valueEncoding(WeightedStringFeature())
                        .build();
  auto singleResult = encode(outerMap, &singleMeta);
  expectWeightedStringJagged(
      *singleResult, {0, 2}, {"k1", "k2"}, at::tensor({1.5, 2.5}, at::kDouble));

  auto emptyDictMeta = JaggedFeature()
                           .dictOutput()
                           .featureIds({})
                           .valueEncoding(WeightedStringFeature())
                           .build();
  auto emptyDictResult = encode(outerMap, &emptyDictMeta);
  const auto* emptyDict = as<const DictIntTensor>(emptyDictResult.get());
  EXPECT_EQ(emptyDict->batchSize(), 2);
  EXPECT_EQ(emptyDict->size(), 0u);

  auto emptyListMeta = JaggedFeature()
                           .listOutput()
                           .featureIds({})
                           .valueEncoding(WeightedStringFeature())
                           .build();
  auto emptyListResult = encode(outerMap, &emptyListMeta);
  const auto* emptyList = as<const ListTensor>(emptyListResult.get());
  EXPECT_EQ(emptyList->batchSize(), 2);
  EXPECT_EQ(emptyList->size(), 0u);
}

TEST_F(WeightedStringEncoderTest, mapRepeatedOuterKeyConcatenatesInOrder) {
  // Row 0 repeats outer key 1 twice: {"a": 1.0, "b": 2.0} then {"c": 3.0}.
  // Row 1 has key 1 once: {"d": 4.0}.
  auto innerMap = makeMapVector(
      {0, 2, 3},
      makeFlatVector<std::string>({"a", "b", "c", "d"}),
      makeFlatVector<float>({1.0f, 2.0f, 3.0f, 4.0f}));
  auto outerMap =
      makeMapVector({0, 2}, makeFlatVector<int64_t>({1, 1, 1}), innerMap);

  auto offsetsMeta = JaggedFeature()
                         .singleOutput()
                         .featureIds({1})
                         .valueEncoding(WeightedStringFeature())
                         .build();
  expectWeightedStringJagged(
      *encode(outerMap, &offsetsMeta),
      {0, 3},
      {"a", "b", "c", "d"},
      at::tensor({1.0f, 2.0f, 3.0f, 4.0f}, at::kFloat));

  auto lengthsMeta = JaggedFeature()
                         .singleOutput()
                         .lengths()
                         .featureIds({1})
                         .valueEncoding(WeightedStringFeature())
                         .build();
  expectWeightedStringJagged(
      *encode(outerMap, &lengthsMeta),
      {3, 1},
      {"a", "b", "c", "d"},
      at::tensor({1.0f, 2.0f, 3.0f, 4.0f}, at::kFloat),
      JaggedRepr::Lengths);
}

TEST_F(WeightedStringEncoderTest, mapReadsDictionaryWrappedInnerMaps) {
  // Inner maps {"a": 1} and {"b": 2, "c": 3}, read in reverse through a
  // dictionary: row 0 is {1: {"b": 2, "c": 3}}, row 1 is {1: {"a": 1}}.
  auto innerMaps = makeMapVector(
      {0, 1},
      makeFlatVector<std::string>({"a", "b", "c"}),
      makeFlatVector<float>({1.0f, 2.0f, 3.0f}));
  auto reversedInner = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndicesInReverse(2), 2, innerMaps);
  auto outerMap =
      makeMapVector({0, 1}, makeFlatVector<int32_t>({1, 1}), reversedInner);

  auto meta = JaggedFeature()
                  .singleOutput()
                  .featureIds({1})
                  .valueEncoding(WeightedStringFeature())
                  .build();
  expectWeightedStringJagged(
      *encode(outerMap, &meta),
      {0, 2},
      {"b", "c", "a"},
      at::tensor({2.0f, 3.0f, 1.0f}, at::kFloat));
}

TEST_F(WeightedStringEncoderTest, singleBareMapDictionaryAndSlicing) {
  auto baseMap = makeMapVector(
      {0, 2, 2},
      makeNullableFlatVector<std::string>({"cat", std::nullopt, "dog"}),
      makeNullableFlatVector<int64_t>({10, 20, 30}));
  auto indices = makeIndices({2, 0, 1, 0});
  auto nulls = makeNulls({false, true, false, false});
  auto wrapped =
      velox::BaseVector::wrapInDictionary(nulls, indices, 4, baseMap);

  auto meta = JaggedFeature()
                  .singleOutput()
                  .valueEncoding(WeightedStringFeature())
                  .build();
  auto full = encode(wrapped, &meta);
  expectWeightedStringJagged(
      *full, {0, 1, 1, 1}, {"dog", "cat"}, at::tensor({30, 10}, at::kLong));

  auto sliced = encode(wrapped, &meta, /*inputOffset=*/1, /*inputLength=*/3);
  expectWeightedStringJagged(
      *sliced, {0, 0, 0}, {"cat"}, at::tensor({10}, at::kLong));

  auto lengthsMeta = JaggedFeature()
                         .singleOutput()
                         .lengths()
                         .valueEncoding(WeightedStringFeature())
                         .build();
  expectWeightedStringJagged(
      *encode(wrapped, &lengthsMeta),
      {1, 0, 0, 1},
      {"dog", "cat"},
      at::tensor({30, 10}, at::kLong),
      JaggedRepr::Lengths);

  // Zero-length slice still preserves the weight scalar dtype.
  auto emptySlice =
      encode(wrapped, &meta, /*inputOffset=*/2, /*inputLength=*/0);
  expectWeightedStringJagged(*emptySlice, {}, {}, at::empty({0}, at::kLong));
}

TEST_F(WeightedStringEncoderTest, rowMixedWeightTypesAndMissingFeature) {
  auto child10 = makeMapVector(
      {0, 1, 2},
      makeFlatVector<std::string>({"p", "hidden", "q"}),
      makeFlatVector<double>({1.0, 9.0, 2.0}));
  auto child20 = makeMapVector(
      {0, 1, 1},
      makeFlatVector<std::string>({"r", "s"}),
      makeFlatVector<float>({3.0f, 4.0f}),
      {0});
  // Row 1 is a null outer ROW, so child10's "hidden" entry must be skipped.
  auto row = makeRowVector(
      {"10", "20"}, {child10, child20}, [](velox::vector_size_t r) {
        return r == 1;
      });

  // Select {20, 99} (skipping child 10): missing feature 99 still takes the
  // ROW's first weighted string child's weight type (double, from child 10).
  auto meta = JaggedFeature()
                  .dictOutput()
                  .featureIds({20, 99})
                  .valueEncoding(WeightedStringFeature())
                  .build();
  auto result = encode(row, &meta);
  const auto* dict = as<const DictIntTensor>(result.get());
  ASSERT_EQ(dict->batchSize(), 3);
  ASSERT_EQ(dict->size(), 2u);
  EXPECT_EQ(dict->keyAt(0), 20);
  EXPECT_EQ(dict->keyAt(1), 99);
  expectWeightedStringJagged(
      *dict->valueAt(0), {0, 0, 0}, {"s"}, at::tensor({4.0f}, at::kFloat));
  expectWeightedStringJagged(
      *dict->valueAt(1), {0, 0, 0}, {}, at::empty({0}, at::kDouble));

  // The same in a LIST with LENGTHS: the null child map (row 0) and the null
  // outer row (row 1) hold no entries.
  auto listMeta = JaggedFeature()
                      .listOutput()
                      .lengths()
                      .featureIds({20, 99})
                      .valueEncoding(WeightedStringFeature())
                      .build();
  auto listResult = encode(row, &listMeta);
  const auto* list = as<const ListTensor>(listResult.get());
  ASSERT_EQ(list->size(), 2u);
  expectWeightedStringJagged(
      *list->at(0),
      {0, 0, 1},
      {"s"},
      at::tensor({4.0f}, at::kFloat),
      JaggedRepr::Lengths);
  expectWeightedStringJagged(
      *list->at(1),
      {0, 0, 0},
      {},
      at::empty({0}, at::kDouble),
      JaggedRepr::Lengths);

  // A dictionary-wrapped ROW reads its children through its indices: reversed,
  // row 0 is the original row 2 and row 2 the original row 0.
  auto reversed = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndicesInReverse(3), 3, row);
  auto reversedResult = encode(reversed, &meta);
  expectWeightedStringJagged(
      *as<const DictIntTensor>(reversedResult.get())->valueAt(0),
      {0, 1, 1},
      {"s"},
      at::tensor({4.0f}, at::kFloat));

  auto allMeta = JaggedFeature()
                     .dictOutput()
                     .featureIds({10, 20})
                     .valueEncoding(WeightedStringFeature())
                     .build();
  auto allResult = encode(row, &allMeta);
  const auto* allDict = as<const DictIntTensor>(allResult.get());
  expectWeightedStringJagged(
      *allDict->valueAt(0),
      {0, 1, 1},
      {"p", "q"},
      at::tensor({1.0, 2.0}, at::kDouble));

  auto singleRow = makeRowVector({"10"}, {child10});
  auto singleMeta = JaggedFeature()
                        .singleOutput()
                        .valueEncoding(WeightedStringFeature())
                        .build();
  expectWeightedStringJagged(
      *encode(singleRow, &singleMeta),
      {0, 1, 2},
      {"p", "hidden", "q"},
      at::tensor({1.0, 9.0, 2.0}, at::kDouble));

  // featureNameToId support on ROW.
  auto namedRow = makeRowVector({"feat_a"}, {child20});
  auto namedMeta = JaggedFeature()
                       .dictOutput()
                       .featureIds({42})
                       .featureNameToId({{"feat_a", 42}})
                       .valueEncoding(WeightedStringFeature())
                       .build();
  auto namedResult = encode(namedRow, &namedMeta);
  const auto* namedDict = as<const DictIntTensor>(namedResult.get());
  ASSERT_EQ(namedDict->size(), 1u);
  EXPECT_EQ(namedDict->keyAt(0), 42);
  expectWeightedStringJagged(
      *namedDict->valueAt(0), {0, 0, 0}, {"s"}, at::tensor({4.0f}, at::kFloat));

  // Empty featureIds on ROW with DICT/LIST returns an empty container.
  auto emptyRowDictMeta = JaggedFeature()
                              .dictOutput()
                              .featureIds({})
                              .valueEncoding(WeightedStringFeature())
                              .build();
  auto emptyRowDict = encode(row, &emptyRowDictMeta);
  EXPECT_EQ(as<const DictIntTensor>(emptyRowDict.get())->size(), 0u);
  EXPECT_EQ(emptyRowDict->batchSize(), 3);
}

TEST_F(WeightedStringEncoderTest, missingWeightedStringWeightTypeRule) {
  auto emptyRowType = velox::ROW({}, {});
  EXPECT_EQ(
      detail::missingWeightedStringWeightType(*emptyRowType), std::nullopt);

  auto noWeightedType = velox::ROW(
      {"a", "b"},
      {velox::VARCHAR(), velox::MAP(velox::INTEGER(), velox::REAL())});
  EXPECT_EQ(
      detail::missingWeightedStringWeightType(*noWeightedType), std::nullopt);

  auto mixedRowType = velox::ROW(
      {"skip", "first", "second"},
      {velox::VARCHAR(),
       velox::MAP(velox::VARCHAR(), velox::DOUBLE()),
       velox::MAP(velox::VARCHAR(), velox::REAL())});
  EXPECT_EQ(
      detail::missingWeightedStringWeightType(*mixedRowType), at::kDouble);
}

TEST_F(WeightedStringEncoderTest, rejectsInvalidInputs) {
  auto innerMap = makeMapVector(
      {0}, makeFlatVector<std::string>({"a"}), makeFlatVector<float>({1.0f}));
  auto outerMap = makeMapVector({0}, makeFlatVector<int32_t>({1}), innerMap);

  // Top-level WeightedStringFeature is rejected.
  auto topLevelMeta = WeightedStringFeature().build();
  EXPECT_THROW(encode(innerMap, &topLevelMeta), facebook::a11::Error);

  // COMBINED output is rejected.
  auto combinedMeta = JaggedFeature()
                          .combinedOutput()
                          .lengths()
                          .featureIds({1})
                          .valueEncoding(WeightedStringFeature())
                          .build();
  EXPECT_THROW(encode(outerMap, &combinedMeta), facebook::a11::Error);

  // deduplicateFeatureIds is rejected.
  auto dedupMeta = JaggedFeature()
                       .dictOutput()
                       .featureIds({1})
                       .deduplicateFeatureIds({1})
                       .valueEncoding(WeightedStringFeature())
                       .build();
  EXPECT_THROW(encode(outerMap, &dedupMeta), facebook::a11::Error);

  // Int-keyed inner map is rejected (both bare SINGLE and nested MAP).
  auto intKeyInnerMap = makeMapVector(
      {0}, makeFlatVector<int64_t>({1}), makeFlatVector<float>({1.0f}));
  auto intKeyOuterMap =
      makeMapVector({0}, makeFlatVector<int32_t>({1}), intKeyInnerMap);
  auto singleMeta = JaggedFeature()
                        .singleOutput()
                        .valueEncoding(WeightedStringFeature())
                        .build();
  auto dictMeta = JaggedFeature()
                      .dictOutput()
                      .featureIds({1})
                      .valueEncoding(WeightedStringFeature())
                      .build();
  EXPECT_THROW(encode(intKeyInnerMap, &singleMeta), facebook::a11::Error);
  EXPECT_THROW(encode(intKeyOuterMap, &dictMeta), facebook::a11::Error);

  // String-weighted inner map is rejected (both bare SINGLE and nested MAP).
  auto strWeightInnerMap = makeMapVector(
      {0},
      makeFlatVector<std::string>({"a"}),
      makeFlatVector<std::string>({"w"}));
  auto strWeightOuterMap =
      makeMapVector({0}, makeFlatVector<int32_t>({1}), strWeightInnerMap);
  EXPECT_THROW(encode(strWeightInnerMap, &singleMeta), facebook::a11::Error);
  EXPECT_THROW(encode(strWeightOuterMap, &dictMeta), facebook::a11::Error);

  // Text-keyed outer map is rejected.
  auto textOuterMap =
      makeMapVector({0}, makeFlatVector<std::string>({"1"}), innerMap);
  EXPECT_THROW(encode(textOuterMap, &dictMeta), facebook::a11::Error);

  // Bare MAP<VARCHAR, scalar> with featureIds is rejected.
  auto singleWithIdsMeta = JaggedFeature()
                               .singleOutput()
                               .featureIds({1})
                               .valueEncoding(WeightedStringFeature())
                               .build();
  EXPECT_THROW(encode(innerMap, &singleWithIdsMeta), facebook::a11::Error);

  // Outer MAP without featureIds is rejected.
  auto dictNoIdsMeta = JaggedFeature()
                           .dictOutput()
                           .valueEncoding(WeightedStringFeature())
                           .build();
  EXPECT_THROW(encode(outerMap, &dictNoIdsMeta), facebook::a11::Error);

  // SINGLE with empty featureIds is rejected on MAP and ROW.
  auto singleEmptyIdsMeta = JaggedFeature()
                                .singleOutput()
                                .featureIds({})
                                .valueEncoding(WeightedStringFeature())
                                .build();
  EXPECT_THROW(encode(outerMap, &singleEmptyIdsMeta), facebook::a11::Error);
  auto validRow = makeRowVector({"1"}, {innerMap});
  EXPECT_THROW(encode(validRow, &singleEmptyIdsMeta), facebook::a11::Error);

  // ROW with missing feature and no weighted string map child is rejected.
  auto nonWeightedRow =
      makeRowVector({"1"}, {makeFlatVector<std::string>({"x"})});
  auto missingFeatMeta = JaggedFeature()
                             .dictOutput()
                             .featureIds({99})
                             .valueEncoding(WeightedStringFeature())
                             .build();
  EXPECT_THROW(encode(nonWeightedRow, &missingFeatMeta), facebook::a11::Error);

  // A ROW feature whose child is not MAP<VARCHAR, scalar> is rejected, whether
  // requested by id or read positionally without featureIds.
  EXPECT_THROW(encode(nonWeightedRow, &dictMeta), facebook::a11::Error);
  auto mixedRow =
      makeRowVector({"1", "2"}, {innerMap, makeFlatVector<std::string>({"x"})});
  EXPECT_THROW(encode(mixedRow, &dictNoIdsMeta), facebook::a11::Error);

  // SINGLE with more than one feature is rejected on MAP and ROW.
  auto singleTwoIdsMeta = JaggedFeature()
                              .singleOutput()
                              .featureIds({1, 2})
                              .valueEncoding(WeightedStringFeature())
                              .build();
  EXPECT_THROW(encode(outerMap, &singleTwoIdsMeta), facebook::a11::Error);
  auto twoFeatureRow = makeRowVector({"1", "2"}, {innerMap, innerMap});
  EXPECT_THROW(encode(twoFeatureRow, &singleMeta), facebook::a11::Error);

  // Non-MAP / non-ROW input is rejected.
  auto strVec = makeFlatVector<std::string>({"a"});
  EXPECT_THROW(encode(strVec, &singleMeta), facebook::a11::Error);
}

} // namespace facebook::a11::encoder
