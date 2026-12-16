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

#include "a11/Exceptions.h"
#include "a11/encoder/InputStream.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

// Tests for InputStream, RowInputStream and MapInputStream, the per-input state
// a rebatching encoder reads its columns through: built once per input and
// reused by the input's later slices.
class InputStreamTest : public ::testing::Test,
                        public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
  }
};

namespace {

// Reads the view the way a kernel would, so the assertions are about observed
// values rather than about which pointers happen to be set.
template <typename T>
std::vector<std::optional<T>> readView(
    const detail::SourceView<T>& view,
    int32_t size) {
  std::vector<std::optional<T>> out;
  for (int32_t position = 0; position < size; ++position) {
    if (detail::isNullAt(view, position)) {
      out.emplace_back(std::nullopt);
    } else {
      out.emplace_back(detail::valueAt(view, position));
    }
  }
  return out;
}

} // namespace

// ---- InputStream -----------------------------------------------------------

TEST_F(InputStreamTest, viewsFlatVectorWithNulls) {
  auto vector = makeNullableFlatVector<float>({1.5f, std::nullopt, 3.5f});
  detail::InputStream inputStream;
  inputStream.reset(vector.get());

  const std::vector<std::optional<float>> expected{1.5f, std::nullopt, 3.5f};
  EXPECT_EQ(readView(inputStream.getView<float>(), 3), expected);
}

TEST_F(InputStreamTest, flatViewBorrowsVectorValues) {
  auto vector = makeFlatVector<float>({1.0f, 2.0f});
  detail::InputStream inputStream;
  inputStream.reset(vector.get());
  EXPECT_EQ(inputStream.getView<float>().values(), vector->rawValues());
}

TEST_F(InputStreamTest, viewsDictionaryVector) {
  auto vector = velox::BaseVector::wrapInDictionary(
      nullptr,
      makeIndices({2, 0, 1}),
      3,
      makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f}));
  detail::InputStream inputStream;
  inputStream.reset(vector.get());

  const std::vector<std::optional<float>> expected{3.0f, 1.0f, std::nullopt};
  EXPECT_EQ(readView(inputStream.getView<float>(), 3), expected);
}

TEST_F(InputStreamTest, viewsConstantVector) {
  auto vector = makeConstant<float>(2.5f, 4);
  detail::InputStream inputStream;
  inputStream.reset(vector.get());

  const std::vector<std::optional<float>> expected(4, 2.5f);
  EXPECT_EQ(readView(inputStream.getView<float>(), 4), expected);
}

TEST_F(InputStreamTest, viewsBoolVector) {
  auto vector = makeNullableFlatVector<bool>({true, std::nullopt, false});
  detail::InputStream inputStream;
  inputStream.reset(vector.get());

  const std::vector<std::optional<bool>> expected{true, std::nullopt, false};
  EXPECT_EQ(readView(inputStream.getView<bool>(), 3), expected);
}

TEST_F(InputStreamTest, buildsOncePerReset) {
  const float values[] = {1.0f, 2.0f};
  detail::InputStream inputStream;
  int builds = 0;
  const auto build = [&](detail::SourceArena&) {
    ++builds;
    return detail::SourceView<float>::clean(values);
  };

  EXPECT_EQ(inputStream.getView<float>(build).values(), values);
  EXPECT_EQ(inputStream.getView<float>(build).values(), values);
  EXPECT_EQ(builds, 1);

  inputStream.reset(nullptr);
  inputStream.getView<float>(build);
  EXPECT_EQ(builds, 2);
}

TEST_F(InputStreamTest, keepsAllNullView) {
  detail::InputStream inputStream;
  int builds = 0;
  const auto build = [&](detail::SourceArena&) {
    ++builds;
    return detail::SourceView<float>::allNull();
  };
  EXPECT_TRUE(inputStream.getView<float>(build).isAllNull());
  EXPECT_TRUE(inputStream.getView<float>(build).isAllNull());
  EXPECT_EQ(builds, 1);
}

TEST_F(InputStreamTest, rejectsSameWidthType) {
  const float values[] = {1.0f};
  detail::InputStream inputStream;
  inputStream.getView<float>([&](detail::SourceArena&) {
    return detail::SourceView<float>::clean(values);
  });
  EXPECT_THROW(
      inputStream.getView<int32_t>([&](detail::SourceArena&) {
        return detail::SourceView<int32_t>::allNull();
      }),
      Error);
}

TEST_F(InputStreamTest, readWithoutInputThrows) {
  detail::InputStream inputStream;
  EXPECT_THROW(inputStream.getView<float>(), Error);
}

// ---- RowInputStream --------------------------------------------------------

TEST_F(InputStreamTest, rowTypeOfWrappedRow) {
  auto base = makeRowVector(
      {"a", "b"},
      {makeFlatVector<float>({1.0f, 2.0f}),
       makeFlatVector<float>({3.0f, 4.0f})});
  auto row = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({1, 0}), 2, base);
  detail::RowInputStream rowInputStream(*row);
  EXPECT_EQ(rowInputStream.rowType(), base->type()->asRow());
}

TEST_F(InputStreamTest, mergesDictionaryParentIntoChildView) {
  // Three rows over a four-row base, in a new order, the second of them null.
  auto base =
      makeRowVector({"0"}, {makeFlatVector<float>({1.0f, 2.0f, 3.0f, 4.0f})});
  auto row = velox::BaseVector::wrapInDictionary(
      makeNulls(3, [](auto position) { return position == 1; }),
      makeIndices({3, 2, 0}),
      3,
      base);
  detail::RowInputStream rowInputStream(*row);

  const std::vector<std::optional<float>> expected{4.0f, std::nullopt, 1.0f};
  // One slice covering the whole input, built just for this read.
  EXPECT_EQ(
      readView(rowInputStream.getChildView<float>(0, {0, 3}), 3), expected);
  // A slice short of the end keeps the view for the input's later slices,
  // still spanning the whole input.
  rowInputStream.reset(*row);
  EXPECT_EQ(
      readView(rowInputStream.getChildView<float>(0, {0, 2}), 3), expected);
  EXPECT_EQ(
      readView(rowInputStream.getChildView<float>(0, {2, 1}), 3), expected);
}

TEST_F(InputStreamTest, mergesFlatParentNullsIntoChildView) {
  auto row = makeRowVector(
      {"0"}, {makeFlatVector<float>({1.0f, 2.0f, 3.0f})}, [](auto position) {
        return position == 0;
      });
  detail::RowInputStream rowInputStream(*row);

  const std::vector<std::optional<float>> expected{std::nullopt, 2.0f, 3.0f};
  EXPECT_EQ(
      readView(rowInputStream.getChildView<float>(0, {0, 3}), 3), expected);
}

TEST_F(InputStreamTest, readsConstantParent) {
  auto base = makeRowVector({"0"}, {makeFlatVector<float>({1.0f, 2.0f})});
  auto row = velox::BaseVector::wrapInConstant(3, 1, base);
  detail::RowInputStream rowInputStream(*row);

  const std::vector<std::optional<float>> expected(3, 2.0f);
  EXPECT_EQ(
      readView(rowInputStream.getChildView<float>(0, {0, 3}), 3), expected);
}

TEST_F(InputStreamTest, flatChildBorrowsChildValues) {
  auto child = makeFlatVector<float>({1.0f, 2.0f, 3.0f});
  auto row = makeRowVector({"0"}, {child});
  detail::RowInputStream rowInputStream(*row);
  EXPECT_EQ(
      rowInputStream.getChildView<float>(0, {0, 2}).values(),
      child->rawValues());
}

TEST_F(InputStreamTest, reusesChildViewAcrossSlices) {
  // A bool child is unpacked into the stream's arena, so a reused view hands
  // back the same buffer on the input's later slices.
  auto row =
      makeRowVector({"0"}, {makeFlatVector<bool>({true, false, true, false})});
  detail::RowInputStream rowInputStream(*row);

  const auto first = rowInputStream.getChildView<bool>(0, {0, 2});
  const auto second = rowInputStream.getChildView<bool>(0, {2, 2});
  EXPECT_EQ(first.values(), second.values());
  const std::vector<std::optional<bool>> expected{true, false, true, false};
  EXPECT_EQ(readView(second, 4), expected);
}

TEST_F(InputStreamTest, resetReadsNewInput) {
  auto first = makeRowVector({"0"}, {makeFlatVector<bool>({true, true})});
  auto second = makeRowVector({"0"}, {makeFlatVector<bool>({false, false})});
  detail::RowInputStream rowInputStream(*first);
  rowInputStream.getChildView<bool>(0, {0, 1});

  rowInputStream.reset(*second);
  const std::vector<std::optional<bool>> expected{false, false};
  EXPECT_EQ(
      readView(rowInputStream.getChildView<bool>(0, {0, 1}), 2), expected);
}

TEST_F(InputStreamTest, rejectsOutOfRangeChild) {
  auto row = makeRowVector({"0"}, {makeFlatVector<float>({1.0f})});
  detail::RowInputStream rowInputStream(*row);
  EXPECT_THROW(rowInputStream.getChildView<float>(1, {0, 1}), Error);
}

TEST_F(InputStreamTest, getChildViewsReadsDirectAndIndexedChildren) {
  // A flat child, a dictionary over a flat one and a missing one, read
  // together: the dictionary's view keeps its indices, and every view stays
  // live.
  auto row = makeRowVector(
      {"a", "b"},
      {makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
       wrapInDictionary(
           makeIndices({2, 0, 1}),
           3,
           makeFlatVector<float>({4.0f, 5.0f, 6.0f}))});
  detail::RowInputStream input(*row);
  const std::vector<std::optional<velox::column_index_t>> children{
      0, 1, std::nullopt};

  const auto views = input.getChildViews<float>({0, 3}, children);

  using Values = std::vector<std::optional<float>>;
  ASSERT_EQ(views.size(), 3);
  EXPECT_NE(views[1].indices, nullptr);
  EXPECT_EQ(readView(views[0], 3), (Values{1.0f, 2.0f, 3.0f}));
  EXPECT_EQ(readView(views[1], 3), (Values{6.0f, 4.0f, 5.0f}));
  EXPECT_EQ(readView(views[2], 3), (Values(3, std::nullopt)));
}

TEST_F(InputStreamTest, getChildViewsKeepEveryArenaBackedViewLive) {
  // Two constant children, each expanded into the shared arena by a one-slice
  // read: the first view must survive building the second.
  auto row = makeRowVector(
      {"a", "b"}, {makeConstant<float>(1.5f, 3), makeConstant<float>(2.5f, 3)});
  detail::RowInputStream input(*row);
  const std::vector<std::optional<velox::column_index_t>> children{0, 1};

  const auto views = input.getChildViews<float>({0, 3}, children);

  using Values = std::vector<std::optional<float>>;
  EXPECT_EQ(readView(views[0], 3), (Values(3, 1.5f)));
  EXPECT_EQ(readView(views[1], 3), (Values(3, 2.5f)));
}

TEST_F(InputStreamTest, getChildViewsReadThroughAMappedRow) {
  // A mapped ROW, read in one slice and in two: each child's view reads
  // through the ROW's indices.
  auto base = makeRowVector(
      {"a", "b"},
      {makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
       makeFlatVector<float>({4.0f, 5.0f, 6.0f})});
  auto mapped = wrapInDictionary(makeIndices({2, 0, 1}), 3, base);
  const std::vector<std::optional<velox::column_index_t>> children{0, 1};
  using Values = std::vector<std::optional<float>>;

  detail::RowInputStream oneSlice(*mapped);
  const auto whole = oneSlice.getChildViews<float>({0, 3}, children);
  EXPECT_EQ(readView(whole[0], 3), (Values{3.0f, 1.0f, 2.0f}));
  EXPECT_EQ(readView(whole[1], 3), (Values{6.0f, 4.0f, 5.0f}));

  detail::RowInputStream twoSlices(*mapped);
  twoSlices.getChildViews<float>({0, 1}, children);
  const auto second = twoSlices.getChildViews<float>({1, 2}, children);
  EXPECT_EQ(readView(second[0], 3), (Values{3.0f, 1.0f, 2.0f}));
  EXPECT_EQ(readView(second[1], 3), (Values{6.0f, 4.0f, 5.0f}));
}

// ---- MapInputStream --------------------------------------------------------

TEST_F(InputStreamTest, mapDecodesFlatMap) {
  auto map =
      makeMapVector<int64_t, float>({{{1, 1.0f}, {2, 2.0f}}, {{3, 3.0f}}});
  detail::MapInputStream mapInputStream(*map);

  EXPECT_TRUE(mapInputStream.decoded().isIdentityMapping());
  for (int32_t entry = 0; entry < 3; ++entry) {
    EXPECT_EQ(mapInputStream.keys().valueAt<int64_t>(entry), entry + 1);
    EXPECT_EQ(mapInputStream.values().valueAt<float>(entry), entry + 1.0f);
  }
  EXPECT_FALSE(mapInputStream.valuesHaveNulls());
}

TEST_F(InputStreamTest, mapDecodesDictionaryWrappedMap) {
  auto base = makeMapVector<int64_t, float>({{{1, 1.0f}}, {{2, 2.0f}}});
  auto map = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({1, 0}), 2, base);
  detail::MapInputStream mapInputStream(*map);

  EXPECT_FALSE(mapInputStream.decoded().isIdentityMapping());
  EXPECT_EQ(mapInputStream.decoded().index(0), 1);
  EXPECT_EQ(mapInputStream.decoded().index(1), 0);
  EXPECT_EQ(mapInputStream.keys().valueAt<int64_t>(1), 2);
}

TEST_F(InputStreamTest, mapDecodesDictionaryEncodedValues) {
  auto values = velox::BaseVector::wrapInDictionary(
      nullptr,
      makeIndices({2, 1, 0}),
      3,
      makeFlatVector<float>({10.0f, 20.0f, 30.0f}));
  auto map = makeMapVector({0, 2}, makeFlatVector<int64_t>({1, 2, 3}), values);
  detail::MapInputStream mapInputStream(*map);

  EXPECT_EQ(mapInputStream.values().valueAt<float>(0), 30.0f);
  EXPECT_EQ(mapInputStream.values().valueAt<float>(2), 10.0f);
}

TEST_F(InputStreamTest, mapValuesHaveNulls) {
  auto map = makeMapVector(
      {0, 2},
      makeFlatVector<int64_t>({1, 2, 3}),
      makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f}));
  detail::MapInputStream mapInputStream(*map);
  EXPECT_TRUE(mapInputStream.valuesHaveNulls());
}

TEST_F(InputStreamTest, mapNullRows) {
  auto map = makeMapVector(
      {0, 1, 2},
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
      {1});
  detail::MapInputStream mapInputStream(*map);
  EXPECT_FALSE(mapInputStream.decoded().isNullAt(0));
  EXPECT_TRUE(mapInputStream.decoded().isNullAt(1));
}

TEST_F(InputStreamTest, mapResetReadsNewInput) {
  auto first = makeMapVector<int64_t, float>({{{1, 1.0f}}});
  auto second = makeMapVector(
      {0},
      makeFlatVector<int64_t>({7}),
      makeNullableFlatVector<float>({std::nullopt}));
  detail::MapInputStream mapInputStream(*first);
  EXPECT_FALSE(mapInputStream.valuesHaveNulls());

  mapInputStream.reset(*second);
  EXPECT_EQ(mapInputStream.keys().valueAt<int64_t>(0), 7);
  EXPECT_TRUE(mapInputStream.valuesHaveNulls());
}

TEST_F(InputStreamTest, mapKeysHaveNulls) {
  // A null key is the consumer's call, so the stream reports it rather than
  // rejecting it, per input.
  auto clean = makeMapVector<int64_t, float>({{{1, 1.0f}}});
  auto withNullKey = makeMapVector(
      {0},
      makeNullableFlatVector<int64_t>({std::nullopt, 2}),
      makeFlatVector<float>({1.0f, 2.0f}));
  detail::MapInputStream mapInputStream(*clean);
  EXPECT_FALSE(mapInputStream.keysHaveNulls());

  mapInputStream.reset(*withNullKey);
  EXPECT_TRUE(mapInputStream.keysHaveNulls());
}

TEST_F(InputStreamTest, mapValueArraysAreTheValues) {
  // ARRAY values read as arrays, for each input's own values.
  auto firstValues = makeArrayVector<float>({{1.0f}, {2.0f, 3.0f}});
  auto first = makeMapVector({0}, makeFlatVector<int64_t>({1, 2}), firstValues);
  auto secondValues = makeArrayVector<float>({{4.0f}});
  auto second = makeMapVector({0}, makeFlatVector<int64_t>({1}), secondValues);
  detail::MapInputStream mapInputStream(*first);

  EXPECT_EQ(&mapInputStream.getValueArrays().base(), firstValues.get());
  mapInputStream.reset(*second);
  EXPECT_EQ(&mapInputStream.getValueArrays().base(), secondValues.get());
}

TEST_F(InputStreamTest, mapScalarValuesReadAsArraysThrow) {
  auto map = makeMapVector<int64_t, float>({{{1, 1.0f}}});
  detail::MapInputStream mapInputStream(*map);
  EXPECT_THROW(mapInputStream.getValueArrays(), Error);
}

TEST_F(InputStreamTest, mapReadWithoutInputThrows) {
  detail::MapInputStream mapInputStream;
  EXPECT_THROW(mapInputStream.decoded(), Error);
  EXPECT_THROW(mapInputStream.getValueArrays(), Error);
}

TEST_F(InputStreamTest, arrayElementsAreTheElementsDecode) {
  // The elements' decode, wrapper and all, for each input.
  auto base = makeFlatVector<int64_t>({10, 20, 30});
  auto first = makeArrayVector(
      {0},
      velox::BaseVector::wrapInDictionary(
          nullptr, makeIndices({2, 1, 0}), 3, base));
  auto secondElements = makeFlatVector<int64_t>({40});
  auto second = makeArrayVector({0}, secondElements);
  detail::ArrayInputStream arrayInputStream(*first);

  EXPECT_EQ(arrayInputStream.elements().base(), base.get());
  EXPECT_EQ(arrayInputStream.elements().valueAt<int64_t>(0), 30);

  arrayInputStream.reset(*second);
  EXPECT_EQ(arrayInputStream.elements().base(), secondElements.get());
  EXPECT_TRUE(arrayInputStream.elements().isIdentityMapping());
}

TEST_F(InputStreamTest, arrayElementArraysAreTheElements) {
  // ARRAY elements read as arrays, through their wrapper, for each input's own
  // elements.
  auto firstElements = makeArrayVector<int64_t>({{1}, {2, 3}});
  auto first = makeArrayVector(
      {0},
      velox::BaseVector::wrapInDictionary(
          nullptr, makeIndices({1, 0}), 2, firstElements));
  auto secondElements = makeArrayVector<int64_t>({{4}});
  auto second = makeArrayVector({0}, secondElements);
  detail::ArrayInputStream arrayInputStream(*first);

  auto& elementArrays = arrayInputStream.getElementArrays();
  EXPECT_EQ(&elementArrays.base(), firstElements.get());
  EXPECT_EQ(elementArrays.decoded().index(0), 1);
  arrayInputStream.reset(*second);
  EXPECT_EQ(&arrayInputStream.getElementArrays().base(), secondElements.get());
}

TEST_F(InputStreamTest, arrayScalarElementsReadAsArraysThrow) {
  auto array = makeArrayVector<int64_t>({{1}});
  detail::ArrayInputStream arrayInputStream(*array);
  EXPECT_THROW(arrayInputStream.getElementArrays(), std::exception);
}

TEST_F(InputStreamTest, arrayReadsAMapsKeysWeightedByItsValues) {
  // A MAP reads as arrays of its keys, its values their weights; an ARRAY's
  // elements carry none.
  auto map = makeMapVector(
      {0, 2},
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<float>({0.1f, 0.2f, 0.3f}));
  detail::ArrayInputStream arrayInputStream(*map);
  EXPECT_EQ(&arrayInputStream.base(), map.get());
  EXPECT_EQ(arrayInputStream.elements().base(), map->mapKeys().get());
  ASSERT_TRUE(arrayInputStream.hasWeights());
  EXPECT_EQ(arrayInputStream.weights().base(), map->mapValues().get());

  // The next input, an ARRAY, has no weights.
  auto array = makeArrayVector<int64_t>({{1}});
  arrayInputStream.reset(*array);
  EXPECT_FALSE(arrayInputStream.hasWeights());
  EXPECT_THROW(arrayInputStream.weights(), Error);
}

TEST_F(InputStreamTest, arrayReadsPairsFirstFieldsWeightedBySecond) {
  // An ARRAY of ROW<K, V> pairs reads as arrays of the pairs' first fields,
  // their second fields the weights, as a MAP's keys and values do.
  auto pairs = makeRowVector(
      {makeFlatVector<int64_t>({1, 2, 3}),
       makeFlatVector<float>({0.1f, 0.2f, 0.3f})});
  auto array = makeArrayVector({0, 2}, pairs);
  detail::ArrayInputStream arrayInputStream(*array);
  EXPECT_EQ(&arrayInputStream.base(), array.get());
  EXPECT_EQ(arrayInputStream.elements().base(), pairs->childAt(0).get());
  ASSERT_TRUE(arrayInputStream.hasWeights());
  EXPECT_EQ(arrayInputStream.weights().base(), pairs->childAt(1).get());
}

TEST_F(InputStreamTest, arrayDecodesFlatArray) {
  auto array = makeArrayVector<float>({{1.0f, 2.0f}, {3.0f}});
  detail::ArrayInputStream arrayInputStream(*array);

  EXPECT_TRUE(arrayInputStream.decoded().isIdentityMapping());
  const auto elements = arrayInputStream.elementsView<float>();
  for (int32_t element = 0; element < 3; ++element) {
    EXPECT_EQ(detail::valueAt(elements, element), element + 1.0f);
  }
  EXPECT_FALSE(arrayInputStream.hasNulls());
  EXPECT_FALSE(elements.hasNulls());
}

TEST_F(InputStreamTest, arrayDecodesDictionaryWrappedArray) {
  auto base = makeArrayVector<float>({{1.0f}, {2.0f, 3.0f}, {4.0f}});
  auto array = velox::BaseVector::wrapInDictionary(
      makeNulls(2, [](auto row) { return row == 1; }),
      makeIndices({2, 0}),
      2,
      base);
  detail::ArrayInputStream arrayInputStream(*array);

  EXPECT_FALSE(arrayInputStream.decoded().isIdentityMapping());
  EXPECT_EQ(arrayInputStream.decoded().index(0), 2);
  EXPECT_TRUE(arrayInputStream.decoded().isNullAt(1));
  EXPECT_TRUE(arrayInputStream.hasNulls());
  EXPECT_FALSE(arrayInputStream.elementsView<float>().hasNulls());
}

TEST_F(InputStreamTest, arrayElementsHaveNulls) {
  auto array = makeNullableArrayVector<float>(
      std::vector<std::optional<std::vector<std::optional<float>>>>{
          {{1.0f, std::nullopt}}});
  detail::ArrayInputStream arrayInputStream(*array);

  const auto elements = arrayInputStream.elementsView<float>();
  EXPECT_FALSE(arrayInputStream.hasNulls());
  EXPECT_TRUE(elements.hasNulls());
  EXPECT_TRUE(detail::isNullAt(elements, 1));
}

TEST_F(InputStreamTest, arrayResetReadsNewInput) {
  auto first = makeArrayVector<float>({{1.0f}});
  auto second = makeNullableArrayVector<float>(
      std::vector<std::optional<std::vector<std::optional<float>>>>{
          std::nullopt, {{7.0f}}});
  detail::ArrayInputStream arrayInputStream(*first);
  EXPECT_FALSE(arrayInputStream.hasNulls());

  arrayInputStream.reset(*second);
  EXPECT_TRUE(arrayInputStream.hasNulls());
  EXPECT_EQ(detail::valueAt(arrayInputStream.elementsView<float>(), 0), 7.0f);
}

TEST_F(InputStreamTest, arrayReadWithoutInputThrows) {
  detail::ArrayInputStream arrayInputStream;
  EXPECT_THROW(arrayInputStream.decoded(), Error);
  EXPECT_THROW(arrayInputStream.hasNulls(), Error);
  EXPECT_THROW(arrayInputStream.base(), Error);
  EXPECT_THROW(arrayInputStream.elementsView<float>(), Error);
  EXPECT_THROW(arrayInputStream.getElementArrays(), Error);
}

TEST_F(InputStreamTest, arrayBaseIsTheArrayVectorUnderTheDecode) {
  // A flat array is its own base; a wrapped one maps onto the vector inside.
  auto flat = makeArrayVector<float>({{1.0f}, {2.0f, 3.0f}});
  detail::ArrayInputStream flatStream(*flat);
  EXPECT_EQ(&flatStream.base(), flat.get());

  auto wrapped = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({1, 0}), 2, flat);
  detail::ArrayInputStream wrappedStream(*wrapped);
  EXPECT_EQ(&wrappedStream.base(), flat.get());
  EXPECT_EQ(wrappedStream.decoded().index(0), 1);
}

TEST_F(InputStreamTest, arrayDecodesConstantWrappedArray) {
  // Every row maps onto the constant's one array.
  auto base = makeArrayVector<float>({{1.0f}, {2.0f, 3.0f}});
  auto array = velox::BaseVector::wrapInConstant(3, 1, base);
  detail::ArrayInputStream arrayInputStream(*array);

  for (int32_t row = 0; row < 3; ++row) {
    EXPECT_EQ(arrayInputStream.decoded().index(row), 1);
  }
  EXPECT_EQ(&arrayInputStream.base(), base.get());
  EXPECT_FALSE(arrayInputStream.hasNulls());
}

TEST_F(InputStreamTest, arrayViewsDictionaryEncodedElements) {
  // The elements are a dictionary over three values: the view reads through
  // its indices.
  auto elements = velox::BaseVector::wrapInDictionary(
      nullptr,
      makeIndices({2, 0, 1, 2}),
      4,
      makeFlatVector<float>({1.0f, 2.0f, 3.0f}));
  auto array = makeArrayVector({0, 2}, elements);
  detail::ArrayInputStream arrayInputStream(*array);

  const auto view = arrayInputStream.elementsView<float>();
  EXPECT_NE(view.indices, nullptr);
  EXPECT_EQ(
      readView(view, 4),
      (std::vector<std::optional<float>>{3.0f, 1.0f, 2.0f, 3.0f}));
}

TEST_F(InputStreamTest, arrayBuildsElementsViewOncePerReset) {
  // Bool elements are unpacked into the stream's arena: later reads share
  // that one view, and a reset builds the next input's.
  auto first = makeArrayVector<bool>({{true, false}, {true}});
  detail::ArrayInputStream arrayInputStream(*first);
  const auto* unpacked = arrayInputStream.elementsView<bool>().values();
  EXPECT_EQ(arrayInputStream.elementsView<bool>().values(), unpacked);

  auto second = makeArrayVector<bool>({{false}});
  arrayInputStream.reset(*second);
  EXPECT_EQ(
      readView(arrayInputStream.elementsView<bool>(), 1),
      (std::vector<std::optional<bool>>{false}));
}

// ---- RowInputStream: ARRAY children ---------------------------------------

namespace {

// The (output row, array) pairs ARRAY child `childIdx` reads from the current
// slice, the way an encoder walks them.
std::vector<std::pair<int64_t, velox::vector_size_t>> readRows(
    detail::RowInputStream& input,
    velox::column_index_t childIdx) {
  std::vector<std::pair<int64_t, velox::vector_size_t>> pairs;
  detail::forEachPresentRow<false, true>(
      input.rows(),
      input.getChildArrays(childIdx).decoded(),
      [&](int64_t row, velox::vector_size_t arrayIdx) {
        pairs.emplace_back(row, arrayIdx);
      });
  return pairs;
}

} // namespace

TEST_F(InputStreamTest, rowChildArraysAreTheChildren) {
  auto a = makeArrayVector<float>({{1.0f}});
  auto b = makeArrayVector<float>({{2.0f}});
  auto row = makeRowVector({"a", "b"}, {a, b});
  detail::RowInputStream input(*row);

  EXPECT_EQ(&input.getChildArrays(1).base(), b.get());
  EXPECT_EQ(&input.getChildArrays(0).base(), a.get());
}

TEST_F(InputStreamTest, rowLeafChildReadAsArraysThrows) {
  auto row = makeRowVector({"a"}, {makeFlatVector<float>({1.0f})});
  detail::RowInputStream input(*row);
  EXPECT_THROW(input.getChildArrays(0), Error);
}

TEST_F(InputStreamTest, rowContiguousSliceRowsAreTheSlice) {
  // A flat, null-free ROW: each slice's rows are the slice itself, for this
  // slice and the next one of the same input.
  auto row = makeRowVector(
      {"a", "b"},
      {makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}, {4.0f}}),
       makeArrayVector<float>({{5.0f}, {6.0f}, {7.0f}, {8.0f}})});
  detail::RowInputStream input(*row);

  input.beginSlice({1, 2});
  EXPECT_FALSE(input.rows().outputRowIds.has_value());
  EXPECT_EQ(input.rows().numRows, 2);
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(readRows(input, 0), (Pairs{{0, 1}, {1, 2}}));
  EXPECT_EQ(readRows(input, 1), (Pairs{{0, 1}, {1, 2}}));

  input.beginSlice({3, 1});
  EXPECT_EQ(readRows(input, 0), (Pairs{{0, 3}}));
}

TEST_F(InputStreamTest, rowNullAndDictionarySliceRowsAreTheNonNullRows) {
  // A dictionary over a ROW whose row 1 is null: a slice's rows are its
  // non-null positions, through the dictionary, the same for every child.
  auto base = makeRowVector(
      {"a", "b"},
      {makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}}),
       makeArrayVector<float>({{4.0f}, {5.0f}, {6.0f}})});
  base->setNull(1, true);
  auto row = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({2, 1, 0, 2}), 4, base);
  detail::RowInputStream input(*row);

  // Positions 1, 2, 3 map to base rows 1 (null), 0 and 2.
  input.beginSlice({1, 3});
  EXPECT_TRUE(input.rows().outputRowIds.has_value());
  EXPECT_EQ(input.rows().numRows, 3);
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(readRows(input, 0), (Pairs{{1, 0}, {2, 2}}));
  EXPECT_EQ(readRows(input, 1), (Pairs{{1, 0}, {2, 2}}));

  // The next slice of the same input, from its first position.
  input.beginSlice({0, 2});
  EXPECT_EQ(readRows(input, 0), (Pairs{{0, 2}}));
}

TEST_F(InputStreamTest, rowNewInputReadsItsOwnChildArraysAndRows) {
  // A null-free ROW whose child is read, then one with a null row: the second
  // input reads its own child, through explicit rows.
  auto firstChild = makeArrayVector<float>({{1.0f}, {2.0f}});
  auto first = makeRowVector({"a"}, {firstChild});
  auto secondChild = makeArrayVector<float>({{3.0f}, {4.0f}});
  auto second = makeRowVector({"a"}, {secondChild});
  second->setNull(0, true);
  detail::RowInputStream input;

  input.reset(*first);
  input.beginSlice({0, 2});
  EXPECT_FALSE(input.rows().outputRowIds.has_value());
  EXPECT_EQ(&input.getChildArrays(0).base(), firstChild.get());

  input.reset(*second);
  input.beginSlice({0, 2});
  EXPECT_TRUE(input.rows().outputRowIds.has_value());
  EXPECT_EQ(&input.getChildArrays(0).base(), secondChild.get());
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(readRows(input, 0), (Pairs{{1, 1}}));
}

TEST_F(InputStreamTest, rowChildArraysFollowChangingChildCount) {
  // Begin with a leaf-only input, which does not need ARRAY streams.
  auto leafRow = makeRowVector({"a"}, {makeFlatVector<float>({1.0f})});
  detail::RowInputStream input(*leafRow);
  EXPECT_EQ(
      readView(input.getChildView<float>(0, {0, 1}), 1),
      (std::vector<std::optional<float>>{1.0f}));

  // A wider input reads both ARRAY children through the lazy cache.
  auto firstChild = makeArrayVector<float>({{2.0f}});
  auto secondChild = makeArrayVector<float>({{3.0f}});
  auto widerRow = makeRowVector({"a", "b"}, {firstChild, secondChild});
  input.reset(*widerRow);
  EXPECT_EQ(&input.getChildArrays(1).base(), secondChild.get());
  EXPECT_EQ(&input.getChildArrays(0).base(), firstChild.get());

  // A narrower input rejects cached indices outside its own children.
  auto nextChild = makeArrayVector<float>({{4.0f}});
  auto narrowerRow = makeRowVector({"a"}, {nextChild});
  input.reset(*narrowerRow);
  EXPECT_THROW(input.getChildArrays(1), Error);
  EXPECT_EQ(&input.getChildArrays(0).base(), nextChild.get());
}

TEST_F(InputStreamTest, rowChildArraysReadWithoutInputThrow) {
  detail::RowInputStream input;
  EXPECT_THROW(input.getChildArrays(0), Error);
  EXPECT_THROW(input.beginSlice({0, 1}), Error);
}

TEST_F(InputStreamTest, rowChildRowsOfContiguousChildAreTheParents) {
  // A flat, null-free ROW child: its rows are its parent's, slice by slice.
  auto row = makeRowVector(
      {"g"},
      {makeRowVector(
          {"a"}, {makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}})})});
  detail::RowInputStream input(*row);

  input.beginSlice({1, 2});
  auto& group = input.getChildRows(0);
  EXPECT_FALSE(group.rows().outputRowIds.has_value());
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(readRows(group, 0), (Pairs{{0, 1}, {1, 2}}));

  input.beginSlice({0, 1});
  EXPECT_EQ(readRows(group, 0), (Pairs{{0, 0}}));
}

TEST_F(InputStreamTest, rowChildRowsDropNullChildRows) {
  // A dictionary over a ROW child whose base row 1 is null, under a flat
  // parent: positions 0, 1, 2 map to child rows 2, 1 (null) and 0.
  auto groupBase =
      makeRowVector({"a"}, {makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}})});
  groupBase->setNull(1, true);
  auto group = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({2, 1, 0}), 3, groupBase);
  auto row = makeRowVector({"g"}, {group});
  detail::RowInputStream input(*row);

  input.beginSlice({0, 3});
  auto& groupInput = input.getChildRows(0);
  EXPECT_TRUE(groupInput.rows().outputRowIds.has_value());
  EXPECT_EQ(groupInput.rows().numRows, 3);
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(readRows(groupInput, 0), (Pairs{{0, 2}, {2, 0}}));
}

TEST_F(InputStreamTest, rowChildRowsComposeBothRowsMappingsAndNulls) {
  // The parent: a dictionary over a ROW whose base row 0 is null, positions
  // 0..3 mapping to base rows 1, 0 (null), 2 and 2. Its child: a dictionary
  // over a ROW whose base row 0 is null, the parent's base rows 0, 1, 2
  // mapping to child rows 2, 0 (null) and 1.
  auto groupBase =
      makeRowVector({"a"}, {makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}})});
  groupBase->setNull(0, true);
  auto group = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({2, 0, 1}), 3, groupBase);
  auto rowBase = makeRowVector({"g"}, {group});
  rowBase->setNull(0, true);
  auto row = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({1, 0, 2, 2}), 4, rowBase);
  detail::RowInputStream input(*row);

  // Position 0 reaches the null child row, 1 the null parent row; 2 and 3
  // both reach child row 1.
  input.beginSlice({0, 4});
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(readRows(input.getChildRows(0), 0), (Pairs{{2, 1}, {3, 1}}));
}

TEST_F(InputStreamTest, rowChildRowsFollowEachSliceWhenEverRead) {
  // Two ROW children, one with a null row 0: one read before the first slice,
  // the other within it.
  auto first =
      makeRowVector({"a"}, {makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}})});
  first->setNull(0, true);
  auto second =
      makeRowVector({"b"}, {makeArrayVector<float>({{4.0f}, {5.0f}, {6.0f}})});
  auto row = makeRowVector({"g", "h"}, {first, second});
  detail::RowInputStream input(*row);
  auto& firstInput = input.getChildRows(0);

  input.beginSlice({0, 2});
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(readRows(firstInput, 0), (Pairs{{1, 1}}));
  auto& secondInput = input.getChildRows(1);
  EXPECT_EQ(readRows(secondInput, 0), (Pairs{{0, 0}, {1, 1}}));

  input.beginSlice({2, 1});
  EXPECT_EQ(readRows(firstInput, 0), (Pairs{{0, 2}}));
  EXPECT_EQ(readRows(secondInput, 0), (Pairs{{0, 2}}));
}

TEST_F(InputStreamTest, rowChildRowsOfAGrandchild) {
  // A ROW in a ROW in a ROW, the middle one with a null row 1: the innermost
  // stream's rows go through both.
  auto inner =
      makeRowVector({"a"}, {makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}})});
  auto middle = makeRowVector({"i"}, {inner});
  middle->setNull(1, true);
  auto row = makeRowVector({"m"}, {middle});
  detail::RowInputStream input(*row);

  input.beginSlice({0, 3});
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(
      readRows(input.getChildRows(0).getChildRows(0), 0),
      (Pairs{{0, 0}, {2, 2}}));
}

TEST_F(InputStreamTest, rowNewInputReadsItsOwnChildRows) {
  // A null-free ROW child, then one with a null row: the second input's child
  // stream reads the second child.
  auto firstChild = makeArrayVector<float>({{1.0f}, {2.0f}});
  auto first = makeRowVector({"g"}, {makeRowVector({"a"}, {firstChild})});
  auto secondChild = makeArrayVector<float>({{3.0f}, {4.0f}});
  auto secondGroup = makeRowVector({"a"}, {secondChild});
  secondGroup->setNull(0, true);
  auto second = makeRowVector({"g"}, {secondGroup});
  detail::RowInputStream input(*first);
  input.beginSlice({0, 2});
  EXPECT_EQ(&input.getChildRows(0).getChildArrays(0).base(), firstChild.get());

  input.reset(*second);
  input.beginSlice({0, 2});
  auto& groupInput = input.getChildRows(0);
  EXPECT_EQ(&groupInput.getChildArrays(0).base(), secondChild.get());
  using Pairs = std::vector<std::pair<int64_t, velox::vector_size_t>>;
  EXPECT_EQ(readRows(groupInput, 0), (Pairs{{1, 1}}));
}

TEST_F(InputStreamTest, rowNestedStreamReadsOnlyThroughItsParent) {
  // Neither a non-ROW child read as rows, nor a nested stream's own slice.
  auto row = makeRowVector(
      {"g", "a"},
      {makeRowVector({"x"}, {makeFlatVector<float>({1.0f})}),
       makeArrayVector<float>({{2.0f}})});
  detail::RowInputStream input(*row);
  EXPECT_THROW(input.getChildRows(1), Error);

  auto& group = input.getChildRows(0);
  EXPECT_THROW(group.beginSlice({0, 1}), Error);
}

TEST_F(InputStreamTest, rowNestedChildViewMergesEveryLevel) {
  // The parent: a dictionary over a ROW whose base row 0 is null, positions
  // 0..3 mapping to base rows 1, 0 (null), 2 and 3. Its child: a dictionary
  // over a ROW whose base row 0 is null, the parent's base rows 1, 2, 3
  // mapping to child rows 0 (null), 1 and 2, whose leaf is null.
  auto groupBase = makeRowVector(
      {"x"}, {makeNullableFlatVector<int64_t>({10, 20, std::nullopt})});
  groupBase->setNull(0, true);
  auto group = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({0, 0, 1, 2}), 4, groupBase);
  auto rowBase = makeRowVector(
      {"g", "y"}, {group, makeNullableFlatVector<int64_t>({1, 2, 3, 4})});
  rowBase->setNull(0, true);
  auto row = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({1, 0, 2, 3}), 4, rowBase);
  using Values = std::vector<std::optional<int64_t>>;
  const Values expected{std::nullopt, std::nullopt, 20, std::nullopt};

  // A slice of the input: the nested leaf by input position, null at the null
  // child row, the null parent row and the null leaf.
  detail::RowInputStream input(*row);
  input.beginSlice({1, 3});
  EXPECT_EQ(
      readView(input.getChildRows(0).getChildView<int64_t>(0, {1, 3}), 4),
      expected);

  // The whole input, read in one slice, the same.
  input.reset(*row);
  input.beginSlice({0, 4});
  EXPECT_EQ(
      readView(input.getChildRows(0).getChildView<int64_t>(0, {0, 4}), 4),
      expected);
}

TEST_F(InputStreamTest, rowNestedChildViewMergesLevelsAtAnyDepth) {
  // Three ROW levels over a leaf: the top one flat and null-free, the middle
  // one flat with row 1 null, the bottom one a dictionary reversing its rows.
  auto leaf = makeFlatVector<int64_t>({10, 20, 30});
  auto bottom = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({2, 1, 0}), 3, makeRowVector({"x"}, {leaf}));
  auto middle = makeRowVector({"h"}, {bottom});
  middle->setNull(1, true);
  auto row = makeRowVector({"g"}, {middle});

  // Row 0 reads leaf row 2, row 1 is null in the middle, row 2 reads row 0.
  detail::RowInputStream input(*row);
  input.beginSlice({0, 1});
  auto& bottomInput = input.getChildRows(0).getChildRows(0);
  using Values = std::vector<std::optional<int64_t>>;
  EXPECT_EQ(
      readView(bottomInput.getChildView<int64_t>(0, {0, 1}), 3),
      (Values{30, std::nullopt, 10}));
}

TEST_F(InputStreamTest, rowNestedChildViewOfNewInputMapsItsOwnRows) {
  // Two inputs whose groups are dictionaries mapping their rows differently:
  // the second input's view follows its own mapping, not the first's.
  const auto makeInput = [&](std::vector<velox::vector_size_t> indices) {
    auto group = velox::BaseVector::wrapInDictionary(
        nullptr,
        makeIndices(indices),
        2,
        makeRowVector({"x"}, {makeFlatVector<int64_t>({1, 2})}));
    return makeRowVector({"g"}, {group});
  };
  auto first = makeInput({0, 1});
  auto second = makeInput({1, 0});
  using Values = std::vector<std::optional<int64_t>>;

  detail::RowInputStream input(*first);
  input.beginSlice({0, 1});
  EXPECT_EQ(
      readView(input.getChildRows(0).getChildView<int64_t>(0, {0, 1}), 2),
      (Values{1, 2}));

  input.reset(*second);
  input.beginSlice({0, 1});
  EXPECT_EQ(
      readView(input.getChildRows(0).getChildView<int64_t>(0, {0, 1}), 2),
      (Values{2, 1}));
}

TEST_F(InputStreamTest, rowNestedChildViewOfContiguousLevelsIsTheChild) {
  // Two null-free, unwrapped ROW levels: the leaf's view is its own values.
  auto leaf = makeFlatVector<int64_t>({1, 2});
  auto row = makeRowVector({"g"}, {makeRowVector({"x"}, {leaf})});
  detail::RowInputStream input(*row);
  input.beginSlice({0, 1});
  const auto view = input.getChildRows(0).getChildView<int64_t>(0, {0, 1});
  EXPECT_EQ(view.values(), leaf->rawValues());
  EXPECT_EQ(view.indices, nullptr);
}

} // namespace facebook::a11::encoder
