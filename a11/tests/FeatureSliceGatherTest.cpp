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

#include "a11/FeatureSliceGather.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/StartEndOffsetTensor.h"

namespace facebook::a11 {
namespace {

TEST(FeatureSliceGatherTest, computeFeatureSliceRangesInt32AndInt64) {
  // F=3, B=4; feature totals: f0=5, f1=0, f2=4.
  const auto lengthsInt32 =
      at::tensor({2, 1, 0, 2, 0, 0, 0, 0, 1, 2, 1, 0}, at::kInt)
          .reshape({3, 4});
  for (auto dtype : {at::kInt, at::kLong}) {
    const auto lengths = lengthsInt32.to(dtype);
    std::vector<int64_t> starts;
    std::vector<int64_t> lens;

    // Middle window [1, 3): f0 starts at 2 (len 1), f1 at 5 (len 0), f2 at 6
    // (len 3).
    computeFeatureSliceRanges(lengths, 1, 2, starts, lens);
    EXPECT_EQ(starts, (std::vector<int64_t>{2, 5, 6}));
    EXPECT_EQ(lens, (std::vector<int64_t>{1, 0, 3}));

    // Full batch [0, 4).
    computeFeatureSliceRanges(lengths, 0, 4, starts, lens);
    EXPECT_EQ(starts, (std::vector<int64_t>{0, 5, 5}));
    EXPECT_EQ(lens, (std::vector<int64_t>{5, 0, 4}));

    // Strided view from narrow().
    const auto strided = lengths.narrow(1, 1, 3);
    computeFeatureSliceRanges(strided, 1, 2, starts, lens);
    EXPECT_EQ(starts, (std::vector<int64_t>{1, 3, 5}));
    EXPECT_EQ(lens, (std::vector<int64_t>{2, 0, 1}));
  }
}

TEST(FeatureSliceGatherTest, gatherDense1DSlicedAndEmbedding) {
  // 1D DenseTensor with storage_offset > 0.
  auto padded = at::tensor({-1L, -2L, 10L, 20L, 30L, 40L, 50L}, at::kLong);
  auto dense1D = std::make_shared<DenseTensor>(padded.narrow(0, 2, 5), 0);
  ASSERT_GT(dense1D->tensor().storage_offset(), 0);

  const std::vector<int64_t> starts = {1, 3, 4};
  const std::vector<int64_t> lens = {1, 0, 1};
  auto gathered = gatherFeatureSlices(dense1D, starts, lens);
  EXPECT_TRUE(
      as<const DenseTensor>(gathered.get())
          ->tensor()
          .equal(at::tensor({20L, 50L}, at::kLong)));

  // 2D [V, 3] embedding DenseTensor.
  auto emb = at::arange(0, 15, at::kFloat).reshape({5, 3}).contiguous();
  auto denseEmb = std::make_shared<DenseTensor>(emb, 0);
  auto gatheredEmb = gatherFeatureSlices(denseEmb, starts, lens);
  EXPECT_TRUE(
      as<const DenseTensor>(gatheredEmb.get())
          ->tensor()
          .equal(at::cat({emb.narrow(0, 1, 1), emb.narrow(0, 4, 1)}, 0)));

  // Single non-empty and all-empty fast paths.
  auto single = gatherFeatureSlices(
      dense1D, std::vector<int64_t>{0, 2, 4}, std::vector<int64_t>{0, 2, 0});
  EXPECT_TRUE(
      as<const DenseTensor>(single.get())
          ->tensor()
          .equal(at::tensor({30L, 40L}, at::kLong)));
  EXPECT_TRUE(
      as<const DenseTensor>(single.get())
          ->tensor()
          .is_alias_of(dense1D->tensor()));

  auto empty = gatherFeatureSlices(
      dense1D, std::vector<int64_t>{0, 2}, std::vector<int64_t>{0, 0});
  EXPECT_EQ(empty->batchSize(), 0);
}

TEST(FeatureSliceGatherTest, gatherFallbackTypesAndValidation) {
  // DenseWeightedTensor routes through N-way cat().
  auto weighted = std::make_shared<DenseWeightedTensor>(
      at::tensor({10, 20, 30, 40}, at::kInt),
      at::tensor({0.1f, 0.2f, 0.3f, 0.4f}, at::kFloat),
      0);
  auto gatheredWeighted = gatherFeatureSlices(
      weighted, std::vector<int64_t>{0, 2}, std::vector<int64_t>{1, 2});
  const auto* outWeighted =
      as<const DenseWeightedTensor>(gatheredWeighted.get());
  EXPECT_TRUE(outWeighted->tensor().equal(at::tensor({10, 30, 40}, at::kInt)));
  EXPECT_TRUE(
      outWeighted->weights().equal(at::tensor({0.1f, 0.3f, 0.4f}, at::kFloat)));

  // StartEndOffsetTensor is excluded from DenseTensor memcpy fast path so cat()
  // shifts its offsets.
  auto seo = std::make_shared<StartEndOffsetTensor>(
      at::tensor({0L, 2L, 2L, 5L, 5L, 7L}, at::kLong).reshape({3, 2}));
  auto gatheredSeo = gatherFeatureSlices(
      seo, std::vector<int64_t>{0, 2}, std::vector<int64_t>{1, 1});
  EXPECT_EQ(gatheredSeo->serializationTag(), kStartEndOffsetTag);
  auto expectedSeo = seo->slice(0, 1)->cat(seo->slice(2, 1));
  EXPECT_TRUE(
      as<const StartEndOffsetTensor>(gatheredSeo.get())
          ->tensor()
          .equal(as<const StartEndOffsetTensor>(expectedSeo.get())->tensor()));

  // Out-of-bounds range is rejected.
  EXPECT_THROW(
      gatherFeatureSlices(
          weighted, std::vector<int64_t>{3}, std::vector<int64_t>{2}),
      a11::Error);
}

TEST(FeatureSliceGatherTest, computeFeatureSliceRangesEmptyFeaturesOrBatch) {
  // Stale outputs are replaced, not appended to.
  std::vector<int64_t> starts = {7};
  std::vector<int64_t> lens = {7};

  computeFeatureSliceRanges(at::zeros({2, 0}, at::kInt), 0, 0, starts, lens);
  EXPECT_EQ(starts, (std::vector<int64_t>{0, 0}));
  EXPECT_EQ(lens, (std::vector<int64_t>{0, 0}));

  computeFeatureSliceRanges(at::zeros({0, 3}, at::kLong), 1, 2, starts, lens);
  EXPECT_TRUE(starts.empty());
  EXPECT_TRUE(lens.empty());
}

TEST(FeatureSliceGatherTest, computeFeatureSliceRangesRejectsInvalidInputs) {
  const auto lengths = at::ones({2, 3}, at::kInt);
  std::vector<int64_t> starts;
  std::vector<int64_t> lens;

  EXPECT_THROW(
      computeFeatureSliceRanges(at::ones({3}, at::kInt), 0, 1, starts, lens),
      a11::Error);
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::ones({2, 3}, at::kFloat), 0, 3, starts, lens),
      a11::Error);
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::zeros({2, 0}, at::kFloat), 0, 0, starts, lens),
      a11::Error);
  // A negative length outside the window still shifts later features.
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::tensor({2, -1, 1, 1}, at::kInt).reshape({2, 2}),
          0,
          1,
          starts,
          lens),
      a11::Error);
  for (const auto& [start, length] : std::vector<std::pair<int64_t, int64_t>>{
           {-1, 1},
           {0, -1},
           {2, 2},
           {std::numeric_limits<int64_t>::max(), 1}}) {
    EXPECT_THROW(
        computeFeatureSliceRanges(lengths, start, length, starts, lens),
        a11::Error)
        << "start=" << start << ", length=" << length;
  }
}

TEST(FeatureSliceGatherTest, computeFeatureSliceRangesLengthSumsMustFitInt64) {
  constexpr auto kMax = std::numeric_limits<int64_t>::max();
  std::vector<int64_t> starts;
  std::vector<int64_t> lens;

  // One feature: the lengths before the window overflow.
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::tensor({kMax, kMax, int64_t{2}, int64_t{1}}, at::kLong)
              .reshape({1, 4}),
          3,
          1,
          starts,
          lens),
      a11::Error);
  // Across features: each feature's total fits, their running offset does not.
  EXPECT_THROW(
      computeFeatureSliceRanges(
          at::full({2, 1}, kMax, at::kLong), 0, 1, starts, lens),
      a11::Error);

  // A total of exactly INT64_MAX fits.
  computeFeatureSliceRanges(
      at::full({1, 1}, kMax, at::kLong), 0, 1, starts, lens);
  EXPECT_EQ(starts, (std::vector<int64_t>{0}));
  EXPECT_EQ(lens, (std::vector<int64_t>{kMax}));
}

TEST(FeatureSliceGatherTest, gatherRejectsMismatchedOrOutOfBoundsRanges) {
  auto values = std::make_shared<DenseTensor>(at::arange(4, at::kLong), 0);

  EXPECT_THROW(
      gatherFeatureSlices(
          values, std::vector<int64_t>{0, 1}, std::vector<int64_t>{1}),
      a11::Error);
  for (const auto& [start, len] :
       std::vector<std::pair<int64_t, int64_t>>{{-1, 1}, {0, -1}, {5, 0}}) {
    EXPECT_THROW(
        gatherFeatureSlices(
            values, std::vector<int64_t>{start}, std::vector<int64_t>{len}),
        a11::Error)
        << "start=" << start << ", len=" << len;
  }

  // A zero-length range may start at the end.
  auto atEnd = gatherFeatureSlices(
      values, std::vector<int64_t>{4}, std::vector<int64_t>{0});
  EXPECT_EQ(atEnd->batchSize(), 0);
}

TEST(FeatureSliceGatherTest, gatherRejectsTotalLengthOverflow) {
  // A stride-0 view reports 2^62 rows without allocating them, so each range
  // is in bounds while their total exceeds int64.
  constexpr int64_t kRows = int64_t{1} << 62;
  auto values = std::make_shared<DenseTensor>(
      at::zeros({1}, at::kByte).expand({kRows}), 0);
  EXPECT_THROW(
      gatherFeatureSlices(
          values,
          std::vector<int64_t>{0, 0},
          std::vector<int64_t>{kRows, kRows}),
      a11::Error);
}

TEST(FeatureSliceGatherTest, gatherZeroWidthDenseRowsKeepsShape) {
  auto values = std::make_shared<DenseTensor>(at::empty({5, 0}, at::kFloat), 0);
  auto gathered = gatherFeatureSlices(
      values, std::vector<int64_t>{1, 3}, std::vector<int64_t>{1, 2});
  const auto& out = as<const DenseTensor>(gathered.get())->tensor();
  EXPECT_EQ(out.sizes().vec(), (std::vector<int64_t>{3, 0}));
  EXPECT_EQ(out.scalar_type(), at::kFloat);
}

TEST(FeatureSliceGatherTest, gatherNonRowMajorDenseValuesFallsBackToCat) {
  const std::vector<int64_t> starts = {0, 3};
  const std::vector<int64_t> lens = {1, 2};

  // Strided view: consecutive rows are not adjacent in memory.
  auto strided = std::make_shared<DenseTensor>(
      at::arange(10, at::kLong).slice(0, 0, 10, 2), 0);
  ASSERT_FALSE(strided->tensor().is_contiguous());
  auto gatheredStrided = gatherFeatureSlices(strided, starts, lens);
  EXPECT_TRUE(
      as<const DenseTensor>(gatheredStrided.get())
          ->tensor()
          .equal(at::tensor({0L, 6L, 8L}, at::kLong)));

  // batchDim == 1: rows are columns.
  auto columns = std::make_shared<DenseTensor>(
      at::arange(10, at::kLong).reshape({2, 5}), 1);
  auto gatheredColumns = gatherFeatureSlices(columns, starts, lens);
  EXPECT_TRUE(
      as<const DenseTensor>(gatheredColumns.get())
          ->tensor()
          .equal(
              at::tensor({0L, 3L, 4L, 5L, 8L, 9L}, at::kLong).reshape({2, 3})));
}

TEST(FeatureSliceGatherTest, gatherContiguousCpuDenseFeatureMajor) {
  // [V, 2, 3] rows; the first tensor is a view with a storage offset.
  const auto first =
      at::arange(30, at::kFloat).reshape({5, 2, 3}).narrow(0, 1, 4);
  ASSERT_GT(first.storage_offset(), 0);
  const auto second = at::arange(100, 118, at::kFloat).reshape({3, 2, 3});
  // Feature 0 takes first[0:2] and second[0:1]; feature 1 takes first[3:4] and
  // second[1:3].
  const std::vector<std::vector<int64_t>> starts = {{0, 3}, {0, 1}};
  const std::vector<std::vector<int64_t>> lens = {{2, 1}, {1, 2}};

  const auto gathered = gatherContiguousCpuDenseSlices(
      std::vector<at::Tensor>{first, second},
      /*numFeatures=*/2,
      /*totalLen=*/6,
      starts,
      lens,
      std::nullopt);
  EXPECT_TRUE(gathered.equal(
      at::cat(
          {first.narrow(0, 0, 2),
           second.narrow(0, 0, 1),
           first.narrow(0, 3, 1),
           second.narrow(0, 1, 2)})));
}

TEST(FeatureSliceGatherTest, gatherContiguousCpuDenseKeepsSourceDtype) {
  // Rows are copied as bytes, so allocation options cannot change the dtype.
  const auto values = at::arange(6, at::kFloat).reshape({3, 2});
  const auto gathered = gatherContiguousCpuDenseSlices(
      std::vector<at::Tensor>{values},
      /*numFeatures=*/1,
      /*totalLen=*/2,
      std::vector<std::vector<int64_t>>{{1}},
      std::vector<std::vector<int64_t>>{{2}},
      at::TensorOptions().dtype(at::kDouble));
  EXPECT_EQ(gathered.scalar_type(), at::kFloat);
  EXPECT_TRUE(gathered.equal(values.narrow(0, 1, 2)));
}

TEST(FeatureSliceGatherTest, gatherContiguousCpuDenseZeroWidthRows) {
  // Rows without bytes keep the {totalLen, 0} shape, and their ranges are still
  // checked.
  const std::vector<at::Tensor> rawTensors = {
      at::empty({5, 0}, at::kFloat), at::empty({3, 0}, at::kFloat)};
  const std::vector<std::vector<int64_t>> lens = {{2}, {3}};

  const auto gathered = gatherContiguousCpuDenseSlices(
      rawTensors,
      /*numFeatures=*/1,
      /*totalLen=*/5,
      std::vector<std::vector<int64_t>>{{1}, {0}},
      lens,
      std::nullopt);
  EXPECT_EQ(gathered.sizes().vec(), (std::vector<int64_t>{5, 0}));
  EXPECT_EQ(gathered.scalar_type(), at::kFloat);

  // The second range ends past row 3.
  EXPECT_THROW(
      gatherContiguousCpuDenseSlices(
          rawTensors,
          1,
          5,
          std::vector<std::vector<int64_t>>{{1}, {1}},
          lens,
          std::nullopt),
      a11::Error);
}

TEST(FeatureSliceGatherTest, canGatherContiguousCpuDenseRequiresMatching) {
  const auto rows = at::zeros({10, 8}, at::kFloat);
  EXPECT_TRUE(canGatherContiguousCpuDenseSlices(
      std::vector<at::Tensor>{rows, rows.narrow(0, 2, 3)}));

  for (const auto& other :
       {at::zeros({10, 8}, at::kDouble),
        at::zeros({10, 2}, at::kFloat),
        at::zeros({10, 8, 1}, at::kFloat),
        at::zeros({10, 16}, at::kFloat).narrow(1, 0, 8),
        at::empty({10, 8}, at::TensorOptions(at::kFloat).device(at::kMeta))}) {
    EXPECT_FALSE(
        canGatherContiguousCpuDenseSlices(std::vector<at::Tensor>{rows, other}))
        << "sizes=" << other.sizes() << ", dtype=" << other.scalar_type()
        << ", device=" << other.device();
  }
  EXPECT_FALSE(canGatherContiguousCpuDenseSlices(
      std::vector<at::Tensor>{at::scalar_tensor(1.0f)}));
  EXPECT_FALSE(canGatherContiguousCpuDenseSlices({}));
}

TEST(FeatureSliceGatherTest, gatherContiguousCpuDenseRejectsInvalidInputs) {
  const auto rows = at::zeros({10, 8}, at::kFloat);
  const std::vector<at::Tensor> matching = {rows, rows};
  // One feature taking 5 rows from each tensor.
  const std::vector<std::vector<int64_t>> starts = {{0}, {5}};
  const std::vector<std::vector<int64_t>> lens = {{5}, {5}};

  // Copies sized by the first tensor's 8-float rows would read past the
  // second tensor's 2-float rows.
  EXPECT_THROW(
      gatherContiguousCpuDenseSlices(
          std::vector<at::Tensor>{rows, at::zeros({10, 2}, at::kFloat)},
          1,
          10,
          starts,
          lens,
          std::nullopt),
      a11::Error);
  // Ranges outside the 10 rows.
  for (const auto& [start, len] : std::vector<std::pair<int64_t, int64_t>>{
           {-1, 1}, {0, -1}, {11, 0}, {6, 5}}) {
    EXPECT_THROW(
        gatherContiguousCpuDenseSlices(
            std::vector<at::Tensor>{rows},
            1,
            len,
            std::vector<std::vector<int64_t>>{{start}},
            std::vector<std::vector<int64_t>>{{len}},
            std::nullopt),
        a11::Error)
        << "start=" << start << ", len=" << len;
  }
  // The ranges total 10 rows.
  for (int64_t totalLen : {int64_t{9}, int64_t{11}}) {
    EXPECT_THROW(
        gatherContiguousCpuDenseSlices(
            matching, 1, totalLen, starts, lens, std::nullopt),
        a11::Error)
        << "totalLen=" << totalLen;
  }
  // One range per tensor, but two features.
  EXPECT_THROW(
      gatherContiguousCpuDenseSlices(
          matching, 2, 10, starts, lens, std::nullopt),
      a11::Error);
  // No ranges for the second tensor.
  EXPECT_THROW(
      gatherContiguousCpuDenseSlices(
          matching,
          1,
          5,
          std::span(starts).first(1),
          std::span(lens).first(1),
          std::nullopt),
      a11::Error);
}

TEST(FeatureSliceGatherTest, gatherContiguousCpuDenseRejectsLengthOverflow) {
  // Zero-width rows need no storage, so two in-bounds ranges of 2^62 rows each
  // can total more than INT64_MAX.
  constexpr int64_t kRows = int64_t{1} << 62;
  const auto rows = at::empty({kRows, 0}, at::kFloat);
  EXPECT_THROW(
      gatherContiguousCpuDenseSlices(
          std::vector<at::Tensor>{rows, rows},
          1,
          std::numeric_limits<int64_t>::max(),
          std::vector<std::vector<int64_t>>{{0}, {0}},
          std::vector<std::vector<int64_t>>{{kRows}, {kRows}},
          std::nullopt),
      a11::Error);
}

} // namespace
} // namespace facebook::a11
