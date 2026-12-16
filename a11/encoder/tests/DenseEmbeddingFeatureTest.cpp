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
#include "a11/Exceptions.h"
#include "a11/encoder/DenseEmbeddingFeature.h"
#include "a11/encoder/EmbeddingEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "a11/fuzzer/TensorEquals.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

// Tests for DenseEmbeddingFeature, one feature's [N, D] tensor built slice by
// slice. Each expected tensor is what encodeEmbeddingChild() produces for the
// same rows in one call. The poisoning allocator fills fresh buffers with
// garbage, so a position the feature fails to write shows up as a mismatch.
class DenseEmbeddingFeatureTest : public ::testing::Test,
                                  public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
    test::installPoisoningAllocator();
  }

  // Arrays of 2, 1 (with a null element), 0 and 4 elements, then a null
  // array: every padding case in five rows.
  velox::ArrayVectorPtr raggedArrays() {
    return makeNullableArrayVector<float>(
        {{{1.0f, 2.0f}},
         {{std::nullopt}},
         {{}},
         {{3.0f, 4.0f, 5.0f, 6.0f}},
         std::nullopt});
  }

  static detail::RowRangesView rowsOf(const detail::VectorRange& range) {
    return detail::RowRangesView::implicitOutputRows(
        std::span<const detail::VectorRange>(&range, 1));
  }

  static NullHandling nullHandling(bool addMask) {
    return addMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK;
  }
};

TEST_F(DenseEmbeddingFeatureTest, oneSliceMatchesEncode) {
  for (const bool addMask : {false, true}) {
    // One slice covering every row.
    const auto arrays = raggedArrays();
    const detail::VectorRange all{0, arrays->size()};
    detail::ArrayInputStream stream(*arrays);
    detail::DenseEmbeddingFeature feature(at::kFloat, addMask);
    feature.beginBatch(arrays->size());
    feature.write(stream, rowsOf(all));

    const auto expected = detail::encodeEmbeddingChild(
        arrays, rowsOf(all), nullHandling(addMask));
    EXPECT_TRUE(tensorEquals(expected, feature.finishBatch())) << addMask;
  }
}

TEST_F(DenseEmbeddingFeatureTest, widerSliceRepadsEarlierRows) {
  for (const bool addMask : {false, true}) {
    // The first slice is 2 wide, the second 4, in a batch with spare capacity.
    const auto arrays = raggedArrays();
    detail::ArrayInputStream stream(*arrays);
    detail::DenseEmbeddingFeature feature(at::kFloat, addMask);
    feature.beginBatch(8);
    feature.write(stream, rowsOf({0, 3}));
    feature.write(stream, rowsOf({3, 2}));

    const auto expected = detail::encodeEmbeddingChild(
        arrays, rowsOf({0, arrays->size()}), nullHandling(addMask));
    EXPECT_TRUE(tensorEquals(expected, feature.finishBatch())) << addMask;
  }
}

TEST_F(DenseEmbeddingFeatureTest, explicitRowsPadTheGaps) {
  // Output rows 0 and 2 of 3 read arrays 3 and 0; row 1 is absent.
  const auto arrays = raggedArrays();
  detail::RowRanges rows;
  rows.reset(3);
  rows.push_back(0, {3, 1});
  rows.push_back(2, {0, 1});
  detail::ArrayInputStream stream(*arrays);
  detail::DenseEmbeddingFeature feature(at::kFloat, /*addMask=*/true);
  feature.beginBatch(3);
  feature.write(stream, rows);

  const auto expected =
      detail::encodeEmbeddingChild(arrays, rows, NullHandling::ADD_MASK);
  EXPECT_TRUE(tensorEquals(expected, feature.finishBatch()));
}

TEST_F(DenseEmbeddingFeatureTest, absentRowsArePadding) {
  // Two written rows, then one absent row: the same as explicit rows that
  // leave the last output row out.
  const auto arrays = raggedArrays();
  detail::ArrayInputStream stream(*arrays);
  detail::DenseEmbeddingFeature feature(at::kFloat, /*addMask=*/true);
  feature.beginBatch(3);
  feature.write(stream, rowsOf({0, 2}));
  feature.writeAbsent(1);

  detail::RowRanges rows;
  rows.reset(3);
  rows.push_back(0, {0, 1});
  rows.push_back(1, {1, 1});
  const auto expected =
      detail::encodeEmbeddingChild(arrays, rows, NullHandling::ADD_MASK);
  EXPECT_TRUE(tensorEquals(expected, feature.finishBatch()));
}

TEST_F(DenseEmbeddingFeatureTest, featureWithNoArraysIsZeroWide) {
  // Only absent rows: a [N, 0] tensor, as encode() gives a missing feature.
  detail::DenseEmbeddingFeature feature(at::kFloat, /*addMask=*/false);
  feature.beginBatch(4);
  feature.writeAbsent(3);

  const auto tensor = feature.finishBatch();
  const auto expected =
      std::make_shared<DenseTensor>(at::zeros({3, 0}, at::kFloat), 0);
  EXPECT_TRUE(tensorEquals(expected, tensor));
}

TEST_F(DenseEmbeddingFeatureTest, nextBatchStartsNarrow) {
  // A 4-wide batch, then a batch of 1-wide arrays: the second batch's width
  // is its own.
  const auto arrays = raggedArrays();
  detail::ArrayInputStream stream(*arrays);
  detail::DenseEmbeddingFeature feature(at::kFloat, /*addMask=*/false);
  feature.beginBatch(2);
  feature.write(stream, rowsOf({3, 1}));
  feature.finishBatch();

  feature.beginBatch(2);
  feature.write(stream, rowsOf({1, 1}));
  const auto expected = detail::encodeEmbeddingChild(arrays, rowsOf({1, 1}));
  EXPECT_TRUE(tensorEquals(expected, feature.finishBatch()));
}

TEST_F(DenseEmbeddingFeatureTest, writePastCapacityGrows) {
  for (const bool addMask : {false, true}) {
    // A batch sized for 1 row takes 1 row, then 2 more, then 2 more and wider:
    // the rows grow, then the rows and the width grow together.
    const auto arrays = raggedArrays();
    detail::ArrayInputStream stream(*arrays);
    detail::DenseEmbeddingFeature feature(at::kFloat, addMask);
    feature.beginBatch(1);
    feature.write(stream, rowsOf({0, 1}));
    feature.write(stream, rowsOf({1, 2}));
    feature.write(stream, rowsOf({3, 2}));

    const auto expected = detail::encodeEmbeddingChild(
        arrays, rowsOf({0, arrays->size()}), nullHandling(addMask));
    EXPECT_TRUE(tensorEquals(expected, feature.finishBatch())) << addMask;
  }
}

TEST_F(DenseEmbeddingFeatureTest, absentRowsPastCapacityGrow) {
  // A batch sized for no rows takes 2 rows, then 2 absent rows.
  const auto arrays = raggedArrays();
  detail::ArrayInputStream stream(*arrays);
  detail::DenseEmbeddingFeature feature(at::kFloat, /*addMask=*/true);
  feature.beginBatch(0);
  feature.write(stream, rowsOf({0, 2}));
  feature.writeAbsent(2);

  detail::RowRanges rows;
  rows.reset(4);
  rows.push_back(0, {0, 1});
  rows.push_back(1, {1, 1});
  const auto expected =
      detail::encodeEmbeddingChild(arrays, rows, NullHandling::ADD_MASK);
  EXPECT_TRUE(tensorEquals(expected, feature.finishBatch()));
}

TEST_F(DenseEmbeddingFeatureTest, widensFloatToDoubleAcrossSlices) {
  const auto arrays = makeNullableArrayVector<float>(
      {{{0.1f, 0.2f}},
       {{std::nullopt}},
       {{}},
       {{0.3f, 0.4f, 0.5f, 0.6f}},
       std::nullopt});
  detail::ArrayInputStream stream(*arrays);

  for (const bool addMask : {false, true}) {
    SCOPED_TRACE(addMask);
    detail::DenseEmbeddingFeature feature(at::kFloat, addMask, at::kDouble);
    EXPECT_EQ(feature.scalarType(), at::kDouble);
    feature.beginBatch(2);
    feature.write(stream, rowsOf({0, 3}));
    feature.write(stream, rowsOf({3, 2}));
    feature.writeAbsent(1);

    detail::RowRanges expectedRows;
    expectedRows.reset(6);
    for (int32_t i = 0; i < 5; ++i) {
      expectedRows.push_back(i, {i, 1});
    }
    const auto expected = detail::encodeEmbeddingChild(
        arrays, expectedRows, nullHandling(addMask), TensorDtype::FLOAT64);
    const auto actual = feature.finishBatch();
    EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
  }
}

TEST_F(DenseEmbeddingFeatureTest, wideningAbsentFeatureKeepsOutputType) {
  detail::DenseEmbeddingFeature feature(
      at::kFloat, /*addMask=*/false, at::kDouble);
  feature.beginBatch(4);
  feature.writeAbsent(3);

  const auto expected =
      std::make_shared<DenseTensor>(at::zeros({3, 0}, at::kDouble), 0);
  EXPECT_TRUE(tensorEquals(expected, feature.finishBatch()));
}

TEST_F(DenseEmbeddingFeatureTest, rejectsLossyOutputType) {
  EXPECT_THROW(
      detail::DenseEmbeddingFeature(at::kDouble, false, at::kFloat), Error);
  EXPECT_THROW(
      detail::DenseEmbeddingFeature(at::kLong, false, at::kDouble), Error);
}

} // namespace facebook::a11::encoder
