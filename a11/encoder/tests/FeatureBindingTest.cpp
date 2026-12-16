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

#include "a11/encoder/SourceView.h"

#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/MetadataBuilder.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

// Tests for the bindings of a column's features: which features they resolve,
// what each feature reads, and which rows of a slice it fills. The columns are
// dense EMBEDDING, whose rules apply unless a case says otherwise; the dense
// scalar cases bind through bindDenseFeatures().
class FeatureBindingTest : public ::testing::Test,
                           public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
  }

  // A DICT column requesting `ids`, the metadata a FeatureSelection borrows.
  static ColumnMetadata embeddingColumn(std::vector<int64_t> ids) {
    return DenseFeature()
        .embedding()
        .dictOutput()
        .featureIds(std::move(ids))
        .build();
  }

  velox::ArrayVectorPtr floatArrays(int32_t size) {
    return makeArrayVector<float>(
        size, [](auto row) { return row % 3; }, [](auto i) { return i; });
  }
};

namespace {

// A row's view as (output row, binding position) pairs, for the explicit form.
std::vector<std::pair<int64_t, int32_t>> explicitRows(
    const detail::RowRangesView& rows) {
  std::vector<std::pair<int64_t, int32_t>> out;
  out.reserve(rows.ranges.size());
  const auto outputRowIds = rows.explicitOutputRowIds();
  for (size_t i = 0; i < rows.ranges.size(); ++i) {
    out.emplace_back(outputRowIds[i], rows.ranges[i].offset);
  }
  return out;
}

} // namespace

// ---- ROW inputs ------------------------------------------------------------

TEST_F(FeatureBindingTest, contiguousRowSharesTheSlice) {
  // Features 20 and 10, in the opposite order from the children.
  const auto column = embeddingColumn({20, 10});
  auto row = makeRowVector({"10", "20"}, {floatArrays(4), floatArrays(4)});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);
  binding.beginSlice({1, 2});

  // Each feature reads its own child, in the requested order.
  ASSERT_EQ(binding.numFeatures(), 2);
  EXPECT_EQ(binding.featureId(0), 20);
  EXPECT_EQ(binding.featureId(1), 10);
  EXPECT_EQ(
      binding.getArrayInputStream(0)->decoded().base(), row->childAt(1).get());
  EXPECT_EQ(
      binding.getArrayInputStream(1)->decoded().base(), row->childAt(0).get());

  // The slice's rows as they are: the implicit form over the slice.
  const auto rows = binding.rows(0);
  EXPECT_FALSE(rows.outputRowIds.has_value());
  EXPECT_EQ(
      std::vector(rows.ranges.begin(), rows.ranges.end()),
      (std::vector<detail::VectorRange>{{1, 2}}));
  EXPECT_EQ(rows.numRows, 2);
}

TEST_F(FeatureBindingTest, nullAndDictionaryRowGivesExplicitRows) {
  // Output rows 0, 1, 2 read base rows 2, 1, 0; base row 1 is null.
  const auto column = embeddingColumn({10});
  auto base = makeRowVector({"10"}, {floatArrays(3)});
  base->setNull(1, true);
  auto row = wrapInDictionary(makeIndices({2, 1, 0}), 3, base);
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(base->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);
  binding.beginSlice({0, 3});

  // The null row is a gap; the others own their base positions.
  const auto rows = binding.rows(0);
  const std::vector<std::pair<int64_t, int32_t>> expected{{0, 2}, {2, 0}};
  EXPECT_EQ(explicitRows(rows), expected);
  EXPECT_EQ(rows.numRows, 3);
}

TEST_F(FeatureBindingTest, nextInputReadsItsOwnChildren) {
  const auto column = embeddingColumn({10});
  auto first = makeRowVector({"10"}, {floatArrays(2)});
  auto second = makeRowVector({"10"}, {floatArrays(3)});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));

  binding.beginInput(*first);
  binding.beginInput(*second);
  EXPECT_EQ(
      binding.getArrayInputStream(0)->decoded().base(),
      second->childAt(0).get());
}

TEST_F(FeatureBindingTest, inputListingChildrenInAnotherOrderRebinds) {
  // The second input lists the children the other way round: each feature
  // reads its own child in it, not the first input's child index.
  const auto column = embeddingColumn({10, 20});
  auto first = makeRowVector({"10", "20"}, {floatArrays(2), floatArrays(2)});
  auto second = makeRowVector({"20", "10"}, {floatArrays(3), floatArrays(3)});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));

  binding.beginInput(*second);
  EXPECT_EQ(&binding.getArrayInputStream(0)->base(), second->childAt(1).get());
  EXPECT_EQ(&binding.getArrayInputStream(1)->base(), second->childAt(0).get());

  // A feature the later input lacks reads nothing in it.
  auto third = makeRowVector({"20"}, {floatArrays(1)});
  binding.beginInput(*third);
  EXPECT_EQ(binding.getArrayInputStream(0), nullptr);
  EXPECT_EQ(&binding.getArrayInputStream(1)->base(), third->childAt(0).get());
}

TEST_F(FeatureBindingTest, inputChangingTheFeatureCountThrows) {
  // Without ids the features are the ROW's children, so a later input with
  // another child count would change them.
  const auto column = DenseFeature().embedding().dictOutput().build();
  auto first = makeRowVector({"10"}, {floatArrays(1)});
  auto second = makeRowVector({"10", "20"}, {floatArrays(1), floatArrays(1)});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));
  EXPECT_THROW(binding.beginInput(*second), std::exception);
}

TEST_F(FeatureBindingTest, inputWithoutIdsReorderingItsChildrenThrows) {
  // Without ids the features are the ROW's children by position, so a later
  // input listing them the other way round would read each under the other's
  // feature, though both resolve the same positional ids.
  const auto column = DenseFeature().embedding().dictOutput().build();
  auto first = makeRowVector({"a", "b"}, {floatArrays(1), floatArrays(1)});
  auto same = makeRowVector({"a", "b"}, {floatArrays(2), floatArrays(2)});
  auto reordered = makeRowVector({"b", "a"}, {floatArrays(1), floatArrays(1)});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));

  EXPECT_NO_THROW(binding.beginInput(*same));
  EXPECT_THROW(binding.beginInput(*reordered), std::exception);
}

TEST_F(FeatureBindingTest, inputRenamingAFeatureThrows) {
  // Without ids the features are the ROW's children, each named for its id by
  // the descriptor map, so a later input naming one differently would change
  // its id under the same position.
  const auto column = DenseFeature()
                          .embedding()
                          .dictOutput()
                          .featureNameToId({{"a", 10}, {"b", 20}, {"c", 30}})
                          .build();
  auto first = makeRowVector({"a", "b"}, {floatArrays(1), floatArrays(1)});
  auto second = makeRowVector({"a", "c"}, {floatArrays(1), floatArrays(1)});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));

  // The first input's ids, then an input that resolves others.
  EXPECT_EQ(
      std::vector<int64_t>(
          binding.featureIds().begin(), binding.featureIds().end()),
      (std::vector<int64_t>{10, 20}));
  EXPECT_THROW(binding.beginInput(*second), std::exception);
}

TEST_F(FeatureBindingTest, inputChangingAFeaturesTypeThrows) {
  const auto column = embeddingColumn({10});
  auto first = makeRowVector({"10"}, {floatArrays(1)});
  auto second = makeRowVector({"10"}, {makeArrayVector<int64_t>({{1}})});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));
  EXPECT_THROW(binding.beginInput(*second), std::exception);
}

TEST_F(FeatureBindingTest, missingFeatureHasNoArrays) {
  // Feature 99 is not a child; it borrows the others' element type.
  const auto column = embeddingColumn({10, 99});
  auto row = makeRowVector({"10"}, {makeArrayVector<int64_t>({{1, 2}, {3}})});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);
  binding.beginSlice({0, 2});

  EXPECT_EQ(binding.featureId(1), 99);
  EXPECT_EQ(binding.scalarType(1), at::kLong);
  EXPECT_NE(binding.getArrayInputStream(0), nullptr);
  EXPECT_EQ(binding.getArrayInputStream(1), nullptr);
}

TEST_F(FeatureBindingTest, arrayFeaturesHaveNoValues) {
  // An EMBEDDING binding's features are arrays, read only as arrays.
  const auto column = embeddingColumn({10});
  auto row = makeRowVector({"10"}, {floatArrays(1)});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);
  EXPECT_THROW(binding.getView<float>(0, {0, 1}), std::exception);
}

TEST_F(FeatureBindingTest, missingFeatureNeedsOneElementType) {
  // With a missing feature, the children's element types must agree.
  const auto column = embeddingColumn({10, 99});
  auto row = makeRowVector(
      {"10", "20"},
      {makeArrayVector<float>({{1.0f}}), makeArrayVector<int64_t>({{1}})});
  EXPECT_THROW(
      detail::bindEmbeddingFeatures(
          velox::asRowType(row->type()), FeatureSelection::fromColumn(column)),
      std::exception);
}

TEST_F(FeatureBindingTest, missingFeatureWithoutArrayChildrenIsFloat) {
  const auto column = embeddingColumn({99});
  auto row = makeRowVector({"10"}, {makeFlatVector<int64_t>({1})});
  auto binding = detail::bindEmbeddingFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));

  EXPECT_EQ(binding.scalarType(0), at::kFloat);
}

TEST_F(FeatureBindingTest, firstArrayRuleTakesTheFirstRequestedArray) {
  // Under kFirstArray the children may disagree: feature 99 takes the type of
  // feature 20, the first requested, not of child 10, the first in the ROW.
  const auto column = embeddingColumn({20, 99, 10});
  auto row = makeRowVector(
      {"10", "20"},
      {makeArrayVector<float>({{1.0f}}), makeArrayVector<int64_t>({{1}})});
  detail::RowFeatureBinding binding(
      velox::asRowType(row->type()),
      FeatureSelection::fromColumn(column),
      detail::FeatureBindingRules{
          .values = detail::FeatureValues::kArrays,
          .missingType = detail::MissingFeatureType::kFirstArray,
          .nonFeatureChildren = detail::NonFeatureChildren::kSkipped,
          .duplicateIds = detail::DuplicateFeatureIds::kEachRead,
          .opaqueChildren = detail::OpaqueChildren::kAllowed,
          .repeatedKeys = detail::RepeatedKeys::kEachRead,
          .context = "FLAT ROW"});

  EXPECT_EQ(binding.featureId(1), 99);
  EXPECT_EQ(binding.scalarType(1), at::kLong);
  EXPECT_EQ(binding.getArrayInputStream(1), nullptr);
}

TEST_F(FeatureBindingTest, firstArrayRuleFallsBackToAnyArray) {
  // No requested child at all: feature 99 takes the ROW's first ARRAY child's
  // type, past a non-ARRAY child.
  const auto column = embeddingColumn({99});
  auto row = makeRowVector(
      {"10", "20"},
      {makeFlatVector<int64_t>({1}), makeArrayVector<double>({{1.0}})});
  detail::RowFeatureBinding binding(
      velox::asRowType(row->type()),
      FeatureSelection::fromColumn(column),
      detail::FeatureBindingRules{
          .values = detail::FeatureValues::kArrays,
          .missingType = detail::MissingFeatureType::kFirstArray,
          .nonFeatureChildren = detail::NonFeatureChildren::kSkipped,
          .duplicateIds = detail::DuplicateFeatureIds::kEachRead,
          .opaqueChildren = detail::OpaqueChildren::kAllowed,
          .repeatedKeys = detail::RepeatedKeys::kEachRead,
          .context = "FLAT ROW"});

  EXPECT_EQ(binding.scalarType(0), at::kDouble);
}

TEST_F(FeatureBindingTest, jaggedChildOfAnotherKindNamesOpaqueAndItsFeature) {
  // Jagged rules read an ARRAY child, or an OPAQUE one: the error says both,
  // and which feature's child is neither.
  const auto column = embeddingColumn({10});
  const auto rowType =
      velox::ROW({"10"}, {velox::MAP(velox::BIGINT(), velox::REAL())});

  try {
    detail::bindJaggedFeatures(rowType, FeatureSelection::fromColumn(column));
    ADD_FAILURE() << "expected a MAP child to be rejected";
  } catch (const Error& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("requires ARRAY or OPAQUE children, but feature 10 child"),
        std::string::npos)
        << "message was: " << error.what();
  }
}

TEST_F(FeatureBindingTest, firstArrayRuleNeedsAnArrayChild) {
  const auto column = embeddingColumn({99});
  auto row = makeRowVector({"10"}, {makeFlatVector<int64_t>({1})});
  EXPECT_THROW(
      detail::RowFeatureBinding(
          velox::asRowType(row->type()),
          FeatureSelection::fromColumn(column),
          detail::FeatureBindingRules{
              .values = detail::FeatureValues::kArrays,
              .missingType = detail::MissingFeatureType::kFirstArray,
              .nonFeatureChildren = detail::NonFeatureChildren::kSkipped,
              .duplicateIds = detail::DuplicateFeatureIds::kEachRead,
              .opaqueChildren = detail::OpaqueChildren::kAllowed,
              .repeatedKeys = detail::RepeatedKeys::kEachRead,
              .context = "FLAT ROW"}),
      std::exception);
}

TEST_F(FeatureBindingTest, nonArrayChildThrows) {
  const auto column = embeddingColumn({10});
  auto row = makeRowVector({"10"}, {makeFlatVector<float>({1.0f})});
  EXPECT_THROW(
      detail::bindEmbeddingFeatures(
          velox::asRowType(row->type()), FeatureSelection::fromColumn(column)),
      std::exception);
}

// ---- EVENT COMBINED --------------------------------------------------------

TEST_F(FeatureBindingTest, eventCombinedReadsEachFeaturesEvents) {
  // Each feature is a list of events per row, each event an array of items:
  // its element type is the items', and its lists' elements read as arrays.
  const auto column = embeddingColumn({10, 20});
  auto row = makeRowVector(
      {"10", "20"},
      {makeArrayVector({0, 2}, makeArrayVector<int64_t>({{1, 2}, {3}, {4}})),
       makeArrayVector({0, 1}, makeArrayVector<int32_t>({{5}, {6}}))});
  auto binding = detail::bindEventCombinedFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);
  binding.beginSlice({0, 2});

  EXPECT_EQ(binding.scalarType(0), at::kLong);
  EXPECT_EQ(binding.scalarType(1), at::kInt);
  EXPECT_EQ(
      binding.getArrayInputStream(0)->getElementArrays().base().size(), 3);
  EXPECT_EQ(
      binding.getArrayInputStream(1)->getElementArrays().base().size(), 2);
}

TEST_F(FeatureBindingTest, eventCombinedRequiresListsOfArrays) {
  const auto column = embeddingColumn({10});
  auto row = makeRowVector({"10"}, {floatArrays(1)});
  EXPECT_THROW(
      detail::bindEventCombinedFeatures(
          velox::asRowType(row->type()), FeatureSelection::fromColumn(column)),
      std::exception);
}

TEST_F(FeatureBindingTest, eventCombinedRejectsOpaqueChildren) {
  // A KeyedJaggedTensor reads no OPAQUE child.
  const auto column = embeddingColumn({10});
  auto row = makeRowVector(
      {"10"}, {velox::BaseVector::create(velox::OPAQUE<int>(), 1, pool())});
  EXPECT_THROW(
      detail::bindEventCombinedFeatures(
          velox::asRowType(row->type()), FeatureSelection::fromColumn(column)),
      std::exception);
}

// ---- ROW children ----------------------------------------------------------

namespace {

// A bitmask column requesting `ids`, the metadata a FeatureSelection borrows.
ColumnMetadata bitmaskColumn(std::vector<int64_t> ids) {
  return JaggedFeature()
      .combinedOutput()
      .valueEncoding(BitmaskFeature())
      .featureIds(std::move(ids))
      .build();
}

} // namespace

TEST_F(FeatureBindingTest, bitmaskGroupFeaturesReadThroughTheirGroupsStream) {
  // Groups "10" and "20"; the requested one, "20", is null at row 1.
  auto first = makeArrayVector<int32_t>({{1}, {2}, {3}});
  auto group = makeRowVector(
      {"a", "b"}, {first, makeArrayVector<int32_t>({{4}, {5}, {6}})});
  group->setNull(1, true);
  auto row = makeRowVector(
      {"10", "20"},
      {makeRowVector({"a"}, {makeArrayVector<int32_t>({{7}, {8}, {9}})}),
       group});
  const auto column = bitmaskColumn({20});
  auto groups = detail::bindBitmaskGroups(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  auto features = detail::bindBitmaskFeatures(
      velox::asRowType(group->type()), FeatureSelection{});

  // The group's features read its stream, at its non-null rows.
  groups.beginInput(*row);
  groups.beginSlice({0, 3});
  features.beginInput(*groups.getRowInputStream(0));
  ASSERT_EQ(features.numFeatures(), 2);
  EXPECT_EQ(&features.getArrayInputStream(0)->base(), first.get());
  using Rows = std::vector<std::pair<int64_t, int32_t>>;
  EXPECT_EQ(explicitRows(features.rows(0)), (Rows{{0, 0}, {2, 2}}));

  // They follow the groups' next slice, and begin none of their own.
  groups.beginSlice({1, 2});
  EXPECT_EQ(explicitRows(features.rows(1)), (Rows{{1, 2}}));
  EXPECT_THROW(features.beginSlice({0, 1}), Error);
}

TEST_F(FeatureBindingTest, bitmaskGroupReorderingItsChildrenThrows) {
  // A group's features are its children by position, so a later group listing
  // them in another order would swap their bits.
  auto row = makeRowVector(
      {"10"},
      {makeRowVector(
          {"a", "b"},
          {makeArrayVector<int32_t>({{1}}), makeArrayVector<int32_t>({{2}})})});
  auto reordered = makeRowVector(
      {"10"},
      {makeRowVector(
          {"b", "a"},
          {makeArrayVector<int32_t>({{2}}), makeArrayVector<int32_t>({{1}})})});
  const auto column = bitmaskColumn({10});
  auto groups = detail::bindBitmaskGroups(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  auto features = detail::bindBitmaskFeatures(
      velox::asRowType(row->childAt(0)->type()), FeatureSelection{});
  groups.beginInput(*row);
  features.beginInput(*groups.getRowInputStream(0));

  groups.beginInput(*reordered);
  EXPECT_THROW(features.beginInput(*groups.getRowInputStream(0)), Error);
}

TEST_F(FeatureBindingTest, bitmaskGroupWithoutChildrenGainingOneThrows) {
  // A group first bound without children keeps none, as a group reads the same
  // children on every input.
  auto empty = velox::BaseVector::create(velox::ROW({}, {}), 1, pool());
  auto gained = makeRowVector({"a"}, {makeArrayVector<int32_t>({{1}})});
  auto features = detail::bindBitmaskFeatures(
      velox::asRowType(empty->type()), FeatureSelection{});
  ASSERT_EQ(features.numFeatures(), 0);

  EXPECT_THROW(features.beginInput(*gained), Error);
}

TEST_F(FeatureBindingTest, bitmaskMissingGroupOrFeatureThrows) {
  // Group 30 and feature 3 are requested but absent.
  auto row = makeRowVector(
      {"10"},
      {makeRowVector(
          {"1", "2"},
          {makeArrayVector<int32_t>({{1}}), makeArrayVector<int32_t>({{2}})})});
  const auto groupsColumn = bitmaskColumn({10, 30});
  EXPECT_THROW(
      detail::bindBitmaskGroups(
          velox::asRowType(row->type()),
          FeatureSelection::fromColumn(groupsColumn)),
      Error);
  const auto featuresColumn = bitmaskColumn({1, 3});
  EXPECT_THROW(
      detail::bindBitmaskFeatures(
          velox::asRowType(row->childAt(0)->type()),
          FeatureSelection::fromColumn(featuresColumn)),
      Error);
}

TEST_F(FeatureBindingTest, bitmaskGroupsRequireRowChildren) {
  auto row = makeRowVector({"10"}, {makeArrayVector<int32_t>({{1}})});
  const auto column = bitmaskColumn({10});
  EXPECT_THROW(
      detail::bindBitmaskGroups(
          velox::asRowType(row->type()), FeatureSelection::fromColumn(column)),
      Error);
}

// ---- EVENT embeddings -----------------------------------------------------

TEST_F(FeatureBindingTest, eventEmbeddingReadsListsOfEmbeddings) {
  // Each feature is a list of candidates per row, each candidate an embedding:
  // its element type is the embeddings', and its lists' elements read as
  // arrays.
  const auto column = embeddingColumn({10, 20});
  auto row = makeRowVector(
      {"10", "20"},
      {makeArrayVector({0, 2}, makeArrayVector<float>({{1, 2}, {3}, {4}})),
       makeArrayVector({0, 1}, makeArrayVector<int64_t>({{1}, {2}}))});
  auto binding = detail::bindEventEmbeddingFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);
  binding.beginSlice({0, 2});

  EXPECT_EQ(binding.scalarType(0), at::kFloat);
  EXPECT_EQ(binding.scalarType(1), at::kLong);
  EXPECT_EQ(
      binding.getArrayInputStream(0)->getElementArrays().base().size(), 3);
}

TEST_F(FeatureBindingTest, eventEmbeddingMissingFeatureThrows) {
  // Unlike a dense EMBEDDING binding, a requested feature the ROW lacks is an
  // error.
  const auto column = embeddingColumn({10, 99});
  auto row = makeRowVector(
      {"10"}, {makeArrayVector({0}, makeArrayVector<float>({{1}}))});
  EXPECT_THROW(
      detail::bindEventEmbeddingFeatures(
          velox::asRowType(row->type()), FeatureSelection::fromColumn(column)),
      std::exception);
}

TEST_F(FeatureBindingTest, eventEmbeddingRequiresListsOfArrays) {
  const auto column = embeddingColumn({10});
  auto row = makeRowVector({"10"}, {floatArrays(1)});
  EXPECT_THROW(
      detail::bindEventEmbeddingFeatures(
          velox::asRowType(row->type()), FeatureSelection::fromColumn(column)),
      std::exception);
}

// ---- OPAQUE children ------------------------------------------------------

TEST_F(FeatureBindingTest, opaqueChildIsReadAsItsPayloads) {
  // Feature 10 is an OPAQUE child of a jagged FLAT ROW, read as its payloads
  // in the ROW's rows: the ROW's dictionary maps row 0 to payload 1 and row 1
  // to payload 0, and its null row 2 reads as null.
  const auto column = embeddingColumn({10, 20});
  auto opaqueChild = velox::BaseVector::create(velox::OPAQUE<int>(), 2, pool());
  const std::vector<std::shared_ptr<void>> payloads{
      std::make_shared<int>(0), std::make_shared<int>(1)};
  for (velox::vector_size_t i = 0; i < 2; ++i) {
    opaqueChild->asFlatVector<std::shared_ptr<void>>()->set(i, payloads[i]);
  }
  auto base = makeRowVector(
      {"10", "20"}, {opaqueChild, makeArrayVector<int64_t>({{1}, {2}})});
  auto row = velox::BaseVector::wrapInDictionary(
      makeNulls(3, [](auto row) { return row == 2; }),
      makeIndices({1, 0, 1}),
      3,
      base);
  auto binding = detail::bindJaggedFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);

  // Feature 10 is OPAQUE, of its child's type; feature 20 is arrays.
  using Values = detail::FeatureValues;
  EXPECT_EQ(binding.featureValues(0), Values::kOpaque);
  EXPECT_EQ(binding.scalarType(0), at::ScalarType::Undefined);
  EXPECT_EQ(binding.featureValues(1), Values::kArrays);
  EXPECT_EQ(binding.childType(0), *opaqueChild->type());

  // Its payloads over the whole input, and over a later slice of it.
  for (const auto range :
       {detail::VectorRange{0, 3}, detail::VectorRange{1, 2}}) {
    binding.beginSlice(range);
    const auto view = binding.getView<std::shared_ptr<void>>(0, range);
    if (range.offset == 0) {
      EXPECT_EQ(detail::valueAt(view, 0), payloads[1]);
    }
    EXPECT_EQ(detail::valueAt(view, 1), payloads[0]);
    EXPECT_TRUE(detail::isNullAt(view, 2));
  }

  // Each feature is read only as what it is.
  EXPECT_THROW(binding.getArrayInputStream(0), std::exception);
  EXPECT_THROW(binding.getView<int64_t>(0, {0, 3}), std::exception);
  EXPECT_THROW(
      binding.getView<std::shared_ptr<void>>(1, {0, 3}), std::exception);
}

TEST_F(FeatureBindingTest, opaqueChildThrowsUnlessAllowed) {
  // EMBEDDING's rules reject an OPAQUE child.
  const auto column = embeddingColumn({10});
  auto row = makeRowVector(
      {"10"}, {velox::BaseVector::create(velox::OPAQUE<int>(), 1, pool())});
  EXPECT_THROW(
      detail::bindEmbeddingFeatures(
          velox::asRowType(row->type()), FeatureSelection::fromColumn(column)),
      std::exception);
}

TEST_F(FeatureBindingTest, opaqueChildTurningIntoArraysThrows) {
  // A later input whose child 10 is an ARRAY rather than OPAQUE.
  const auto column = embeddingColumn({10});
  auto first = makeRowVector(
      {"10"}, {velox::BaseVector::create(velox::OPAQUE<int>(), 1, pool())});
  auto second = makeRowVector({"10"}, {floatArrays(1)});
  auto binding = detail::bindJaggedFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));
  EXPECT_THROW(binding.beginInput(*second), std::exception);
}

// ---- Dense scalar ROW inputs -----------------------------------------------

TEST_F(FeatureBindingTest, denseRowReadsEachFeaturesValues) {
  // Features 20, 99 and 10 over a dictionary-wrapped ROW whose row 2 is null:
  // each present feature's view is in the input's rows, the ROW's mapping and
  // nulls merged in; feature 99 is missing, all null, of the first child's
  // type.
  // The column, and the ROW, bound and begun over its whole input.
  const auto column =
      DenseFeature().combinedOutput().featureIds({20, 99, 10}).build();
  auto base = makeRowVector(
      {"10", "20"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({3, 4})});
  auto row = velox::BaseVector::wrapInDictionary(
      makeNulls(3, [](auto row) { return row == 2; }),
      makeIndices({1, 0, 1}),
      3,
      base);
  auto binding = detail::bindDenseFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);
  binding.beginSlice({0, 3});

  // Three features; the missing one takes the first child's type.
  ASSERT_EQ(binding.numFeatures(), 3);
  EXPECT_EQ(binding.scalarType(1), at::kLong);

  // Feature 20 over the whole input, mapped and with its null row.
  const auto view20 = binding.getView<int64_t>(0, {0, 3});
  EXPECT_EQ(detail::valueAt(view20, 0), 4);
  EXPECT_EQ(detail::valueAt(view20, 1), 3);
  EXPECT_TRUE(detail::isNullAt(view20, 2));

  // Feature 10 over a later slice of it.
  const auto view10 = binding.getView<int64_t>(2, {1, 2});
  EXPECT_EQ(detail::valueAt(view10, 1), 1);
  EXPECT_TRUE(detail::isNullAt(view10, 2));

  // The missing feature reads all null, and scalar features have no arrays or
  // rows.
  EXPECT_TRUE(binding.getView<int64_t>(1, {0, 3}).isAllNull());
  EXPECT_THROW(binding.getArrayInputStream(0), std::exception);
  EXPECT_THROW(binding.rows(0), std::exception);
}

TEST_F(FeatureBindingTest, denseRowWithoutIdsReadsEveryChild) {
  // A column without ids over a ROW of two children.
  const auto column = DenseFeature().combinedOutput().build();
  auto row = makeRowVector(
      {"a", "b"},
      {makeFlatVector<float>({1.0f}), makeFlatVector<float>({2.0f})});
  auto binding = detail::bindDenseFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);

  // Every child is a feature, in order.
  ASSERT_EQ(binding.numFeatures(), 2);
  EXPECT_EQ(detail::valueAt(binding.getView<float>(1, {0, 1}), 0), 2.0f);
}

TEST_F(FeatureBindingTest, denseRowGetViewsReadsEveryBoundFeature) {
  // Feature 20 reads a dictionary-encoded child, feature 10 a flat one, and
  // feature 30 is missing: the views come in the column's feature order.
  auto row = makeRowVector(
      {"10", "20"},
      {makeFlatVector<float>({1.0f, 2.0f}),
       wrapInDictionary(
           makeIndices({1, 0}), 2, makeFlatVector<float>({3.0f, 4.0f}))});
  const auto column =
      DenseFeature().combinedOutput().featureIds({20, 10, 30}).build();
  auto binding = detail::bindDenseFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  binding.beginInput(*row);

  const auto views = binding.getViews<float>({0, 2});

  ASSERT_EQ(views.size(), 3);
  EXPECT_EQ(detail::valueAt(views[0], 0), 4.0f);
  EXPECT_EQ(detail::valueAt(views[0], 1), 3.0f);
  EXPECT_EQ(detail::valueAt(views[1], 0), 1.0f);
  EXPECT_EQ(detail::valueAt(views[1], 1), 2.0f);
  EXPECT_TRUE(views[2].isAllNull());
}

TEST_F(FeatureBindingTest, denseRowIdListedTwiceReadsAtItsLastListing) {
  // Ids 5, 5: under dense's kLastWins only the last listing reads child "5",
  // the earlier one all null.
  auto row = makeRowVector({"5"}, {makeFlatVector<float>({1.0f})});
  const auto dense = DenseFeature().combinedOutput().featureIds({5, 5}).build();
  auto denseBinding = detail::bindDenseFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(dense));
  denseBinding.beginInput(*row);
  EXPECT_TRUE(denseBinding.getView<float>(0, {0, 1}).isAllNull());
  EXPECT_EQ(detail::valueAt(denseBinding.getView<float>(1, {0, 1}), 0), 1.0f);

  // Under EMBEDDING's kEachRead both listings read the child's arrays.
  auto arrays = makeRowVector({"5"}, {floatArrays(1)});
  auto embedding = detail::bindEmbeddingFeatures(
      velox::asRowType(arrays->type()),
      FeatureSelection::fromColumn(embeddingColumn({5, 5})));
  embedding.beginInput(*arrays);
  EXPECT_NE(embedding.getArrayInputStream(0), nullptr);
  EXPECT_NE(embedding.getArrayInputStream(1), nullptr);
}

TEST_F(FeatureBindingTest, denseRowIdListedTwiceKeepsItsChildsType) {
  // Ids 5, 7, 5 over ROW{"7": DOUBLE, "5": REAL}: both listings of id 5 take
  // child "5"'s type, though only the last reads it.
  auto row = makeRowVector(
      {"7", "5"},
      {makeFlatVector<double>({1.0}), makeFlatVector<float>({2.0f})});
  const auto column =
      DenseFeature().combinedOutput().featureIds({5, 7, 5}).build();
  auto binding = detail::bindDenseFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  EXPECT_EQ(binding.scalarType(0), at::kFloat);
  EXPECT_EQ(binding.scalarType(1), at::kDouble);
  EXPECT_EQ(binding.scalarType(2), at::kFloat);
}

TEST_F(FeatureBindingTest, denseRowAppliesIdRulesToEachInput) {
  // Ids 5, 5, then an input listing the children the other way round: only
  // the last listing reads child "5" in it too.
  const auto column =
      DenseFeature().combinedOutput().featureIds({5, 5}).build();
  auto first = makeRowVector(
      {"5", "6"},
      {makeFlatVector<float>({1.0f}), makeFlatVector<float>({9.0f})});
  auto binding = detail::bindDenseFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));
  auto second = makeRowVector(
      {"6", "5"},
      {makeFlatVector<float>({8.0f}), makeFlatVector<float>({2.0f})});
  binding.beginInput(*second);
  EXPECT_TRUE(binding.getView<float>(0, {0, 1}).isAllNull());
  EXPECT_EQ(detail::valueAt(binding.getView<float>(1, {0, 1}), 0), 2.0f);

  // A column listing no ids takes another input's child names too.
  const auto none = DenseFeature().combinedOutput().featureIds({}).build();
  auto noneBinding = detail::bindDenseFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(none));
  auto misnamed = makeRowVector({"widget"}, {makeFlatVector<float>({1.0f})});
  noneBinding.beginInput(*misnamed);
  EXPECT_EQ(noneBinding.numFeatures(), 0);
}

TEST_F(FeatureBindingTest, denseRowListingNoIdsIgnoresChildNames) {
  // A column listing no ids selects nothing, so a child not named for a
  // feature is not rejected.
  const auto column = DenseFeature().combinedOutput().featureIds({}).build();
  auto row = makeRowVector({"widget"}, {makeFlatVector<float>({1.0f})});
  auto binding = detail::bindDenseFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));
  EXPECT_EQ(binding.numFeatures(), 0);
}

TEST_F(FeatureBindingTest, denseRowInputListingChildrenInAnotherOrderRebinds) {
  // As for ARRAY features: each feature reads its own child in a later input,
  // a feature that input lacks reads all null, and a child of another type is
  // an error.
  // Bound against the first input's type.
  const auto column =
      DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto first = makeRowVector(
      {"10", "20"},
      {makeFlatVector<float>({1.0f}), makeFlatVector<float>({2.0f})});
  auto binding = detail::bindDenseFeatures(
      velox::asRowType(first->type()), FeatureSelection::fromColumn(column));

  // The children the other way round.
  auto second = makeRowVector(
      {"20", "10"},
      {makeFlatVector<float>({3.0f}), makeFlatVector<float>({4.0f})});
  binding.beginInput(*second);
  EXPECT_EQ(detail::valueAt(binding.getView<float>(0, {0, 1}), 0), 4.0f);
  EXPECT_EQ(detail::valueAt(binding.getView<float>(1, {0, 1}), 0), 3.0f);

  // Feature 10 missing.
  auto third = makeRowVector({"20"}, {makeFlatVector<float>({5.0f})});
  binding.beginInput(*third);
  EXPECT_TRUE(binding.getView<float>(0, {0, 1}).isAllNull());
  EXPECT_EQ(detail::valueAt(binding.getView<float>(1, {0, 1}), 0), 5.0f);

  // Feature 10 of another type.
  auto fourth = makeRowVector(
      {"10", "20"},
      {makeFlatVector<int64_t>({1}), makeFlatVector<float>({2.0f})});
  EXPECT_THROW(binding.beginInput(*fourth), std::exception);
}

TEST_F(FeatureBindingTest, denseRowRejectsNonScalarAndNonFeatureChildren) {
  // A requested ARRAY child.
  const auto column = DenseFeature().combinedOutput().featureIds({10}).build();
  auto arrayChild = makeRowVector({"10"}, {floatArrays(1)});
  EXPECT_THROW(
      detail::bindDenseFeatures(
          velox::asRowType(arrayChild->type()),
          FeatureSelection::fromColumn(column)),
      std::exception);

  // A requested scalar child of a type no tensor holds, named in the error.
  auto stringChild =
      makeRowVector({"10"}, {makeFlatVector<std::string>({"a"})});
  try {
    detail::bindDenseFeatures(
        velox::asRowType(stringChild->type()),
        FeatureSelection::fromColumn(column));
    ADD_FAILURE() << "a VARCHAR child bound as a scalar feature";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("child '10'"), std::string::npos)
        << e.what();
  }

  // A missing feature, whose type would come from an ARRAY first child.
  const auto withMissing =
      DenseFeature().combinedOutput().featureIds({10, 99}).build();
  auto arrayFirst = makeRowVector(
      {"0", "10"}, {floatArrays(1), makeFlatVector<float>({1.0f})});
  try {
    detail::bindDenseFeatures(
        velox::asRowType(arrayFirst->type()),
        FeatureSelection::fromColumn(withMissing));
    ADD_FAILURE() << "an ARRAY first child typed a missing feature";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("child '0'"), std::string::npos)
        << e.what();
  }

  // A child not named for a feature, though not requested.
  auto misnamed = makeRowVector(
      {"10", "foo"},
      {makeFlatVector<float>({1.0f}), makeFlatVector<float>({2.0f})});
  EXPECT_THROW(
      detail::bindDenseFeatures(
          velox::asRowType(misnamed->type()),
          FeatureSelection::fromColumn(column)),
      std::exception);
}

// ---- MAP inputs ------------------------------------------------------------

TEST_F(FeatureBindingTest, mapEntriesGoToTheirFeatures) {
  // Rows {10: e0, 20: e1}, {20: e2}, {30: e3}; features 20 and 10, so key 30
  // is unrequested.
  const auto column = embeddingColumn({20, 10});
  auto values = floatArrays(4);
  auto map = makeMapVector(
      {0, 2, 3}, makeFlatVector<int64_t>({10, 20, 20, 30}), values);
  auto binding = detail::bindEmbeddingFeatures(
      map->type()->asMap(), FeatureSelection::fromColumn(column));
  binding.beginInput(*map);
  binding.beginSlice({0, 3});

  // Every feature reads the map's values, at its own entries.
  EXPECT_EQ(binding.getArrayInputStream(0)->decoded().base(), values.get());
  const std::vector<std::pair<int64_t, int32_t>> expected20{{0, 1}, {1, 2}};
  const std::vector<std::pair<int64_t, int32_t>> expected10{{0, 0}};
  EXPECT_EQ(explicitRows(binding.rows(0)), expected20);
  EXPECT_EQ(explicitRows(binding.rows(1)), expected10);
  EXPECT_EQ(binding.rows(0).numRows, 3);

  // A later slice numbers its rows from its own start.
  binding.beginSlice({1, 2});
  const std::vector<std::pair<int64_t, int32_t>> laterSlice20{{0, 2}};
  EXPECT_EQ(explicitRows(binding.rows(0)), laterSlice20);
  EXPECT_EQ(binding.rows(0).numRows, 2);
}

TEST_F(FeatureBindingTest, jaggedMapReadsEachEntryOfARepeatedKey) {
  // Row 0 keys 10 twice: jagged reads both of its arrays, where EMBEDDING
  // rejects the row.
  const auto column = embeddingColumn({10});
  auto map =
      makeMapVector({0}, makeFlatVector<int64_t>({10, 10}), floatArrays(2));
  auto jagged = detail::bindJaggedFeatures(
      map->type()->asMap(), FeatureSelection::fromColumn(column));
  jagged.beginInput(*map);
  jagged.beginSlice({0, 1});
  const std::vector<std::pair<int64_t, int32_t>> bothEntries{{0, 0}, {0, 1}};
  EXPECT_EQ(explicitRows(jagged.rows(0)), bothEntries);
  EXPECT_EQ(
      jagged.getArrayInputStream(0)->decoded().base(), map->mapValues().get());

  // EMBEDDING's rules reject it.
  auto embedding = detail::bindEmbeddingFeatures(
      map->type()->asMap(), FeatureSelection::fromColumn(column));
  embedding.beginInput(*map);
  EXPECT_THROW(embedding.beginSlice({0, 1}), std::exception);
}

TEST_F(FeatureBindingTest, mapSkipsNullMapsKeysAndValues) {
  // Row 0 {10: e0}; row 1 {null: e1, 10: null}; row 2 a null map.
  const auto column = embeddingColumn({10});
  auto values =
      makeNullableArrayVector<float>({{{1.0f}}, {{2.0f}}, std::nullopt});
  auto map = makeMapVector(
      {0, 1, 3},
      makeNullableFlatVector<int32_t>({10, std::nullopt, 10}),
      values,
      {2});
  auto binding = detail::bindEmbeddingFeatures(
      map->type()->asMap(), FeatureSelection::fromColumn(column));
  binding.beginInput(*map);
  binding.beginSlice({0, 3});

  const std::vector<std::pair<int64_t, int32_t>> expected{{0, 0}};
  EXPECT_EQ(explicitRows(binding.rows(0)), expected);
  EXPECT_EQ(binding.rows(0).numRows, 3);
}

TEST_F(FeatureBindingTest, mapDuplicateKeyInARowThrows) {
  const auto column = embeddingColumn({10});
  auto map =
      makeMapVector({0}, makeFlatVector<int64_t>({10, 10}), floatArrays(2));
  auto binding = detail::bindEmbeddingFeatures(
      map->type()->asMap(), FeatureSelection::fromColumn(column));
  binding.beginInput(*map);
  EXPECT_THROW(binding.beginSlice({0, 1}), std::exception);
}

TEST_F(FeatureBindingTest, mapRequiresIdsArrayValuesAndIntegerKeys) {
  // No featureIds.
  const auto noIds = DenseFeature().embedding().dictOutput().build();
  auto map = makeMapVector({0}, makeFlatVector<int64_t>({10}), floatArrays(1));
  EXPECT_THROW(
      detail::bindEmbeddingFeatures(
          map->type()->asMap(), FeatureSelection::fromColumn(noIds)),
      std::exception);

  // Scalar values.
  const auto column = embeddingColumn({10});
  auto scalarValues = makeMapVector(
      {0}, makeFlatVector<int64_t>({10}), makeFlatVector<float>({1.0f}));
  EXPECT_THROW(
      detail::bindEmbeddingFeatures(
          scalarValues->type()->asMap(), FeatureSelection::fromColumn(column)),
      std::exception);

  // String keys.
  auto stringKeys =
      makeMapVector({0}, makeFlatVector<std::string>({"10"}), floatArrays(1));
  EXPECT_THROW(
      detail::bindEmbeddingFeatures(
          stringKeys->type()->asMap(), FeatureSelection::fromColumn(column)),
      std::exception);
}

// ---- Dense scalar MAP inputs -----------------------------------------------

TEST_F(FeatureBindingTest, denseMapIndexesEachFeatureByKey) {
  // A MAP<int, REAL> requesting 20 and 10: each key's column, the values'
  // element type, and the map's stream for a scatter of its entries.
  const auto column =
      DenseFeature().combinedOutput().featureIds({20, 10}).build();
  auto map = makeMapVector(
      {0, 2},
      makeFlatVector<int64_t>({10, 20, 30}),
      makeFlatVector<float>({1.0f, 2.0f, 3.0f}));
  auto binding = detail::bindDenseFeatures(
      map->type()->asMap(), FeatureSelection::fromColumn(column));
  binding.beginInput(*map);
  binding.beginSlice({0, 2});

  // Two features of the values' type, indexed by key in output order.
  ASSERT_EQ(binding.numFeatures(), 2);
  EXPECT_EQ(binding.scalarType(0), at::kFloat);
  const auto& index = binding.featureIndexByKey();
  EXPECT_EQ(*index.find(20), 0);
  EXPECT_EQ(*index.find(10), 1);
  EXPECT_EQ(index.find(30), nullptr);

  // The scatter reads the map whole; scalar features have no arrays or rows.
  EXPECT_EQ(binding.getInputStream().values().base(), map->mapValues().get());
  EXPECT_THROW(binding.getArrayInputStream(0), std::exception);
  EXPECT_THROW(binding.rows(0), std::exception);
}

TEST_F(FeatureBindingTest, denseMapRequiresScalarValues) {
  // ARRAY values, and values of a type no tensor holds.
  const auto column = DenseFeature().combinedOutput().featureIds({10}).build();
  auto arrayValues =
      makeMapVector({0}, makeFlatVector<int64_t>({10}), floatArrays(1));
  EXPECT_THROW(
      detail::bindDenseFeatures(
          arrayValues->type()->asMap(), FeatureSelection::fromColumn(column)),
      std::exception);
  auto stringValues = makeMapVector(
      {0}, makeFlatVector<int64_t>({10}), makeFlatVector<std::string>({"a"}));
  EXPECT_THROW(
      detail::bindDenseFeatures(
          stringValues->type()->asMap(), FeatureSelection::fromColumn(column)),
      std::exception);
}

TEST_F(FeatureBindingTest, arrayMapHasNoMapInputStream) {
  // An EMBEDDING MAP binding's features are arrays, read only as arrays.
  const auto column = embeddingColumn({10});
  auto map = makeMapVector({0}, makeFlatVector<int64_t>({10}), floatArrays(1));
  auto binding = detail::bindEmbeddingFeatures(
      map->type()->asMap(), FeatureSelection::fromColumn(column));
  binding.beginInput(*map);
  EXPECT_THROW(binding.getInputStream(), std::exception);
}

// ---- Weighted (MAP-valued) features ---------------------------------------

TEST_F(FeatureBindingTest, jaggedWeightedRowBindsMapChildren) {
  // Each MAP child is a feature of its keys and their weights; the missing one
  // takes the first requested MAP child's types, feature 20's.
  const auto column = embeddingColumn({20, 99, 10});
  auto map10 = makeMapVector(
      {0, 1},
      makeFlatVector<int64_t>({1, 2}),
      makeFlatVector<float>({1.5f, 2.5f}));
  auto map20 = makeMapVector(
      {0, 1}, makeFlatVector<int32_t>({3}), makeFlatVector<double>({3.5}));
  auto row = makeRowVector({"10", "20"}, {map10, map20});
  auto binding = detail::bindJaggedWeightedFeatures(
      velox::asRowType(row->type()), FeatureSelection::fromColumn(column));

  // Each feature is arrays of keys with their weights.
  EXPECT_TRUE(binding.weighted());
  for (size_t f : {0, 1}) {
    EXPECT_EQ(binding.featureValues(f), detail::FeatureValues::kArrays);
    EXPECT_EQ(binding.scalarType(f), at::kInt);
    EXPECT_EQ(binding.weightType(f), at::kDouble);
  }
  EXPECT_EQ(binding.scalarType(2), at::kLong);
  EXPECT_EQ(binding.weightType(2), at::kFloat);

  // Each present feature's map, read as arrays of its keys weighted by its
  // values at the slice's rows; none for the missing one.
  binding.beginInput(*row);
  binding.beginSlice({0, 2});
  auto* arrays20 = binding.getArrayInputStream(0);
  ASSERT_TRUE(arrays20->hasWeights());
  EXPECT_EQ(arrays20->elements().base(), map20->mapKeys().get());
  EXPECT_EQ(arrays20->weights().base(), map20->mapValues().get());
  EXPECT_EQ(binding.getArrayInputStream(1), nullptr);
  EXPECT_EQ(
      binding.getArrayInputStream(2)->elements().base(),
      map10->mapKeys().get());
  EXPECT_EQ(binding.rows(0).numRows, 2);
}

TEST_F(FeatureBindingTest, jaggedWeightedMapBindsInnerMaps) {
  // A MAP<int, MAP<K, V>>: every feature reads the outer map's values as
  // arrays of their keys weighted by their values, at the entries its key has.
  const auto column = embeddingColumn({10, 20});
  auto inner = makeMapVector(
      {0, 1, 2},
      makeFlatVector<int64_t>({7, 8, 9}),
      makeFlatVector<float>({0.7f, 0.8f, 0.9f}));
  auto outer =
      makeMapVector({0, 2}, makeFlatVector<int32_t>({10, 20, 10}), inner);
  auto binding = detail::bindJaggedWeightedFeatures(
      outer->type()->asMap(), FeatureSelection::fromColumn(column));

  // Both features take the inner maps' key and weight types.
  EXPECT_EQ(binding.featureValues(1), detail::FeatureValues::kArrays);
  EXPECT_EQ(binding.scalarType(1), at::kLong);
  EXPECT_EQ(binding.weightType(1), at::kFloat);

  // Feature 10 has an entry in both rows, feature 20 in the first.
  binding.beginInput(*outer);
  binding.beginSlice({0, 2});
  EXPECT_EQ(binding.getArrayInputStream(1)->decoded().base(), inner.get());
  EXPECT_EQ(
      binding.getArrayInputStream(1)->weights().base(),
      inner->mapValues().get());
  EXPECT_EQ(
      explicitRows(binding.rows(0)),
      (std::vector<std::pair<int64_t, int32_t>>{{0, 0}, {1, 2}}));
  EXPECT_EQ(
      explicitRows(binding.rows(1)),
      (std::vector<std::pair<int64_t, int32_t>>{{0, 1}}));
}

TEST_F(FeatureBindingTest, jaggedWeightedChildOfAnotherKindNamesOpaque) {
  // Weighted rules read a MAP child, or an OPAQUE one.
  const auto column = embeddingColumn({10});
  const auto rowType = velox::ROW({"10"}, {velox::ARRAY(velox::BIGINT())});

  try {
    detail::bindJaggedWeightedFeatures(
        rowType, FeatureSelection::fromColumn(column));
    ADD_FAILURE() << "expected an ARRAY child to be rejected";
  } catch (const Error& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("requires MAP or OPAQUE children, but feature 10 child"),
        std::string::npos)
        << "message was: " << error.what();
  }
}

TEST_F(FeatureBindingTest, weightedFirstArrayRuleNeedsAMapChild) {
  // A missing weighted feature has no MAP child to take its types from.
  const auto column = embeddingColumn({99});
  const auto rowType = velox::ROW({"10"}, {velox::ARRAY(velox::BIGINT())});
  EXPECT_THROW(
      detail::bindJaggedWeightedFeatures(
          rowType, FeatureSelection::fromColumn(column)),
      std::exception);
}

// ---- Feature group EVENT features -----------------------------------------

namespace {
// An OPAQUE payload type, only for its type.
struct GroupPayload {};
} // namespace

TEST_F(FeatureBindingTest, featureGroupBindsEventsByTheirInnerElementType) {
  // Each EVENT child reads as arrays of its events, typed by the events'
  // elements.
  const std::vector<int64_t> ids = {20, 10};
  auto innerArrays = makeArrayVector<int64_t>({{1, 2}, {3}});
  auto row = makeRowVector(
      {"10", "20"},
      {makeArrayVector({0}, innerArrays),
       makeArrayVector({0}, makeArrayVector<float>({{1.0f}}))});
  auto binding = detail::bindFeatureGroupEvents(
      velox::asRowType(row->type()), FeatureSelection::fromIds(ids));
  binding.beginInput(*row);

  EXPECT_EQ(binding.scalarType(0), at::kFloat);
  EXPECT_EQ(binding.scalarType(1), at::kLong);
  EXPECT_EQ(binding.featureValues(1), detail::FeatureValues::kArrays);
  EXPECT_EQ(
      &binding.getArrayInputStream(1)->getElementArrays().base(),
      innerArrays.get());
}

TEST_F(FeatureBindingTest, featureGroupMissingFeatureTakesTheFirstEventType) {
  // Feature 99 takes the inner element type of feature 20, the first requested
  // EVENT child, not of child 10, the first in the ROW.
  const std::vector<int64_t> ids = {99, 20, 10};
  const auto rowType = velox::ROW(
      {"10", "20"},
      {velox::ARRAY(velox::ARRAY(velox::REAL())),
       velox::ARRAY(velox::ARRAY(velox::BIGINT()))});
  auto binding =
      detail::bindFeatureGroupEvents(rowType, FeatureSelection::fromIds(ids));

  EXPECT_EQ(binding.scalarType(0), at::kLong);
  EXPECT_EQ(binding.featureValues(0), detail::FeatureValues::kArrays);
}

TEST_F(FeatureBindingTest, featureGroupMissingFeatureWithoutEventsIsFloat) {
  // No EVENT child to take a type from, only an OPAQUE one: float.
  const std::vector<int64_t> ids = {10, 99};
  const auto rowType = velox::ROW({"10"}, {velox::OPAQUE<GroupPayload>()});
  auto binding =
      detail::bindFeatureGroupEvents(rowType, FeatureSelection::fromIds(ids));

  EXPECT_EQ(binding.featureValues(0), detail::FeatureValues::kOpaque);
  EXPECT_EQ(binding.scalarType(1), at::kFloat);
}

TEST_F(FeatureBindingTest, featureGroupRejectsFlatArraysAndUnnamedChildren) {
  // An EVENT child must be ARRAY<ARRAY<T>>: the error names what it needs.
  const std::vector<int64_t> ids = {10};
  try {
    detail::bindFeatureGroupEvents(
        velox::ROW({"10"}, {velox::ARRAY(velox::BIGINT())}),
        FeatureSelection::fromIds(ids));
    ADD_FAILURE() << "expected a flat ARRAY child to be rejected";
  } catch (const Error& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("requires ARRAY<ARRAY> or OPAQUE children, but feature 10"),
        std::string::npos)
        << "message was: " << error.what();
  }

  // Every child must be named for a feature.
  EXPECT_THROW(
      detail::bindFeatureGroupEvents(
          velox::ROW(
              {"10", "events"},
              {velox::ARRAY(velox::ARRAY(velox::BIGINT())),
               velox::ARRAY(velox::ARRAY(velox::BIGINT()))}),
          FeatureSelection::fromIds(ids)),
      std::exception);
}

} // namespace facebook::a11::encoder
