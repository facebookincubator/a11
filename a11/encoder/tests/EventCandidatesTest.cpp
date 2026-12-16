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

#include "a11/encoder/EventCandidates.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

// Tests for the helpers that lay out an EVENT column's candidates: each row's
// count, its boundaries, and the slots each feature's candidates fill.
class EventCandidatesTest : public ::testing::Test,
                            public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
  }

  void SetUp() override {
    // Row 0: f0 has 2 candidates, f1 has 1. Row 1: f0 is null, f1 has 3.
    // Row 2: both lists are empty. Row 3: the ROW itself is null.
    auto f0 = makeArrayVector({0, 2, 2, 2}, candidates(3), {1});
    auto f1 = makeArrayVector({0, 1, 4, 4}, candidates(4), {3});
    row_ = makeRowVector({"f0", "f1"}, {f0, f1});
    row_->setNull(3, true);
  }

  // Reads `column` in one slice of `range`, and returns its rows; lists_ are
  // its features' candidate lists.
  detail::RowRangesView beginSlice(
      const velox::BaseVector& column,
      detail::VectorRange range) {
    input_.reset(column);
    input_.beginSlice(range);
    lists_ = {&input_.getChildArrays(0), &input_.getChildArrays(1)};
    return input_.rows();
  }

  // `n` one-element embeddings.
  velox::VectorPtr candidates(int32_t n) {
    return makeArrayVector<float>(
        n, [](auto) { return 1; }, [](auto i) { return i; });
  }

  // The (output row, input position) pairs of explicit rows.
  static std::vector<std::pair<int64_t, int32_t>> explicitRows(
      const detail::RowRanges& rows) {
    std::vector<std::pair<int64_t, int32_t>> out;
    for (size_t i = 0; i < rows.ranges.size(); ++i) {
      out.emplace_back(rows.outputRowIds[i], rows.ranges[i].offset);
    }
    return out;
  }

  velox::RowVectorPtr row_;
  detail::RowInputStream input_;
  std::vector<const detail::ArrayInputStream*> lists_;
};

TEST_F(EventCandidatesTest, countIsTheLongestListAndNullRowsHaveNone) {
  std::vector<int64_t> counts;
  const auto total =
      detail::countEventCandidates(beginSlice(*row_, {0, 4}), lists_, counts);

  EXPECT_EQ(counts, (std::vector<int64_t>{2, 3, 0, 0}));
  EXPECT_EQ(total, 5);
}

TEST_F(EventCandidatesTest, countsCoverOnlyTheRange) {
  std::vector<int64_t> counts;
  const auto total =
      detail::countEventCandidates(beginSlice(*row_, {1, 2}), lists_, counts);

  EXPECT_EQ(counts, (std::vector<int64_t>{3, 0}));
  EXPECT_EQ(total, 3);
}

TEST_F(EventCandidatesTest, countsReadThroughADictionaryRow) {
  // Rows 1, 0, 3 and a null row: the counts follow the ROW's indices, and the
  // null row has none.
  auto indices = makeIndices({1, 0, 3, 0});
  auto nulls = makeNulls(4, [](auto i) { return i == 3; });
  auto wrapped = velox::BaseVector::wrapInDictionary(nulls, indices, 4, row_);

  std::vector<int64_t> counts;
  const auto total = detail::countEventCandidates(
      beginSlice(*wrapped, {0, 4}), lists_, counts);

  EXPECT_EQ(counts, (std::vector<int64_t>{3, 2, 0, 0}));
  EXPECT_EQ(total, 5);
}

TEST_F(EventCandidatesTest, boundariesAreLengthsOrOffsets) {
  const std::vector<int64_t> counts{2, 0, 3};
  std::vector<int64_t> boundaries(3);

  detail::writeEventBoundaries(
      counts, /*firstCandidate=*/10, JaggedRepr::Lengths, boundaries.data());
  EXPECT_EQ(boundaries, (std::vector<int64_t>{2, 0, 3}));

  // Offsets number the candidates from the first one given.
  detail::writeEventBoundaries(
      counts, /*firstCandidate=*/10, JaggedRepr::Offsets, boundaries.data());
  EXPECT_EQ(boundaries, (std::vector<int64_t>{10, 12, 12}));
}

TEST_F(EventCandidatesTest, featureCandidatesFillTheirRowsFirstSlots) {
  // Rows 0 and 1 have 2 and 3 slots; rows 2 and 3 have none.
  const std::vector<int64_t> counts{2, 3, 0, 0};
  const auto sliceRows = beginSlice(*row_, {0, 4});
  detail::RowRanges rows;

  // f0: row 0's two candidates fill slots 0 and 1; its null list in row 1
  // leaves slots 2-4 empty.
  detail::mapEventCandidates(sliceRows, *lists_[0], counts, 5, rows);
  const std::vector<std::pair<int64_t, int32_t>> expectedF0{{0, 0}, {1, 1}};
  EXPECT_EQ(explicitRows(rows), expectedF0);
  EXPECT_EQ(rows.numRows, 5);

  // f1: one candidate in row 0 leaves slot 1 empty; row 1's three fill 2-4.
  detail::mapEventCandidates(sliceRows, *lists_[1], counts, 5, rows);
  const std::vector<std::pair<int64_t, int32_t>> expectedF1{
      {0, 0}, {2, 1}, {3, 2}, {4, 3}};
  EXPECT_EQ(explicitRows(rows), expectedF1);
}

} // namespace facebook::a11::encoder
