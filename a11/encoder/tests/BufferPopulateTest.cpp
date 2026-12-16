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

// Direct tests for the byte-moving kernels.
//
// These loops previously had no test of their own -- everything reached them
// through encode(), so a shape only got covered if some encoder-level case
// happened to produce it. Building the SourceView by hand instead reaches the
// three source shapes and both write patterns directly, and needs neither
// Velox nor ATen, which is the point of the layer.

#include "a11/encoder/BufferPopulate.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <vector>

using namespace facebook::a11::detail;

namespace {

// Velox's convention: a SET bit means NOT null.
std::vector<uint64_t> notNullBits(const std::vector<bool>& isNull) {
  std::vector<uint64_t> words((isNull.size() + 63) / 64, ~0ULL);
  for (size_t i = 0; i < isNull.size(); ++i) {
    if (isNull[i]) {
      words[i >> 6] &= ~(1ULL << (i & 63));
    }
  }
  return words;
}

constexpr VectorRange kWholeRange{0, 4};

} // namespace

TEST(BufferPopulateTest, extentOfRanges) {
  EXPECT_EQ(extentOf({}).size, 0);
  EXPECT_EQ(extentOf({}).end, 0);

  // Out of order and overlapping: the size counts every range, the end is the
  // furthest any of them reaches.
  const std::vector<VectorRange> ranges{{10, 5}, {0, 3}, {12, 1}};
  const auto extent = extentOf(ranges);
  EXPECT_EQ(extent.size, 9);
  EXPECT_EQ(extent.end, 15);
}

TEST(BufferPopulateTest, copyRunCleanDirect) {
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> dst(4, -1.0f);
  std::vector<uint8_t> mask(4, 0xAA);

  copyRunContiguous<float, /*kSourceHasNull=*/false>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      kWholeRange);

  EXPECT_EQ(dst, values);
  EXPECT_EQ(mask, std::vector<uint8_t>(4, 1));
}

TEST(BufferPopulateTest, copyRunPatchesNullsAndZeroesThem) {
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  const auto nulls = notNullBits({false, true, false, true});
  std::vector<float> dst(4, -1.0f);
  std::vector<uint8_t> mask(4, 0xAA);

  copyRunContiguous<float, /*kSourceHasNull=*/true>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      kWholeRange);

  // Null positions are zeroed, not left holding the source value.
  EXPECT_EQ(dst, (std::vector<float>{1.0f, 0.0f, 3.0f, 0.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 0, 1, 0}));
}

TEST(BufferPopulateTest, copyRunAllNullReadsNoValues) {
  std::vector<float> dst(4, -1.0f);
  std::vector<uint8_t> mask(4, 0xAA);

  // values == nullptr: dereferencing it would crash, which is the assertion.
  copyRunContiguous<float, /*kSourceHasNull=*/true>(
      SourceView<float>::allNull(),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      kWholeRange);

  EXPECT_EQ(dst, std::vector<float>(4, 0.0f));
  EXPECT_EQ(mask, std::vector<uint8_t>(4, 0));
}

TEST(BufferPopulateTest, copyRunIndexedGathers) {
  const std::vector<float> values{10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<int32_t> indices{3, 2, 1, 0};
  std::vector<float> dst(4, -1.0f);

  copyRunContiguous<float, /*kSourceHasNull=*/false>(
      SourceView<float>::clean(values.data(), indices.data()),
      dst.data(),
      nullptr,
      kWholeRange);

  EXPECT_EQ(dst, (std::vector<float>{40.0f, 30.0f, 20.0f, 10.0f}));
}

TEST(BufferPopulateTest, copyRunNeverGathersThroughANullIndex) {
  const std::vector<float> values{10.0f, 20.0f};
  // Position 1 is null and its index is far out of range; reading it would be
  // a heap overflow, so the null test has to come first.
  const std::vector<int32_t> indices{1, 9999, 0, 9999};
  const auto nulls = notNullBits({false, true, false, true});
  std::vector<float> dst(4, -1.0f);

  copyRunContiguous<float, /*kSourceHasNull=*/true>(
      SourceView<float>::withNulls(values.data(), nulls.data(), indices.data()),
      dst.data(),
      nullptr,
      kWholeRange);

  EXPECT_EQ(dst, (std::vector<float>{20.0f, 0.0f, 10.0f, 0.0f}));
}

TEST(BufferPopulateTest, copyRunHonoursRangeOffset) {
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> dst(2, -1.0f);

  copyRunContiguous<float, /*kSourceHasNull=*/false>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      nullptr,
      VectorRange{1, 2});

  // The run starts at source position 1 but writes from dst[0].
  EXPECT_EQ(dst, (std::vector<float>{2.0f, 3.0f}));
}

TEST(BufferPopulateTest, scatterRunWritesEveryStrideStep) {
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  // Three columns wide; this run owns column 0 and must not touch 1 and 2.
  std::vector<float> dst(12, -1.0f);

  copyRunStrided<float, /*kSourceHasNull=*/false>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      nullptr,
      /*stride=*/3,
      kWholeRange);

  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(dst[i * 3], values[i]) << "row " << i;
    EXPECT_FLOAT_EQ(dst[i * 3 + 1], -1.0f) << "row " << i << " neighbour";
    EXPECT_FLOAT_EQ(dst[i * 3 + 2], -1.0f) << "row " << i << " neighbour";
  }
}

TEST(BufferPopulateTest, scatterRunZeroesNullsAtTheirStrideStep) {
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  const auto nulls = notNullBits({false, true, false, true});
  std::vector<float> dst(8, -1.0f);
  std::vector<uint8_t> mask(8, 0xAA);

  copyRunStrided<float, /*kSourceHasNull=*/true>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*stride=*/2,
      kWholeRange);

  EXPECT_EQ(
      dst,
      (std::vector<float>{1.0f, -1.0f, 0.0f, -1.0f, 3.0f, -1.0f, 0.0f, -1.0f}));
  EXPECT_EQ(mask[0], 1);
  EXPECT_EQ(mask[2], 0);
  EXPECT_EQ(mask[4], 1);
  EXPECT_EQ(mask[6], 0);
  // Untouched neighbours keep their poison.
  EXPECT_EQ(mask[1], 0xAA);
}

TEST(BufferPopulateTest, scatterRunAllNullReadsNoValues) {
  std::vector<float> dst(8, -1.0f);

  copyRunStrided<float, /*kSourceHasNull=*/true>(
      SourceView<float>::allNull(),
      dst.data(),
      nullptr,
      /*stride=*/2,
      kWholeRange);

  EXPECT_EQ(
      dst,
      (std::vector<float>{0.0f, -1.0f, 0.0f, -1.0f, 0.0f, -1.0f, 0.0f, -1.0f}));
}

TEST(BufferPopulateTest, copyRunsPlacesRangesBackToBack) {
  // Two ranges with a gap between them in the source: the second must start
  // right after the first in the destination, with its nulls patched there.
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const auto nulls = notNullBits({false, true, false, false, true, false});
  const std::vector<VectorRange> ranges{{0, 2}, {3, 3}};
  std::vector<float> dst(5, -1.0f);
  std::vector<uint8_t> mask(5, 0xAA);

  copyRunsContiguous<float>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      ranges);

  EXPECT_EQ(dst, (std::vector<float>{1.0f, 0.0f, 4.0f, 0.0f, 6.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 0, 1, 0, 1}));
}

TEST(BufferPopulateTest, copyRunsOfACleanSourceRepeatsAndSkipsEmptyRanges) {
  // The same range twice, as a constant array gives, around an empty one. One
  // spare slot past the end, which neither the values nor the mask may touch.
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<VectorRange> ranges{{2, 2}, {0, 0}, {2, 2}, {0, 1}};
  std::vector<float> dst(6, -1.0f);
  std::vector<uint8_t> mask(6, 0xAA);

  copyRunsContiguous<float>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      ranges);

  EXPECT_EQ(dst, (std::vector<float>{3.0f, 4.0f, 3.0f, 4.0f, 1.0f, -1.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 1, 1, 1, 1, 0xAA}));
}

TEST(BufferPopulateTest, copyRunsPaddedPadsShortAndEmptySlots) {
  // Slots of width 3: full, empty, one element, two elements.
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::vector<VectorRange> ranges{{0, 3}, {0, 0}, {3, 1}, {4, 2}};
  std::vector<float> dst(12, -1.0f);
  std::vector<uint8_t> mask(12, 0xAA);

  copyRunsPadded<float>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/3,
      ranges);

  EXPECT_EQ(
      dst,
      (std::vector<float>{
          1.0f,
          2.0f,
          3.0f,
          0.0f,
          0.0f,
          0.0f,
          4.0f,
          0.0f,
          0.0f,
          5.0f,
          6.0f,
          0.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0}));
}

TEST(BufferPopulateTest, copyRunsPaddedCopiesFullSlotsWhereverTheyStart) {
  // Full-width slots: the first three are adjacent in the source, the last
  // goes back to the start, so a coalesced copy must stop before it. The null
  // at position 4 lands in the middle of slot 1.
  const std::vector<float> values{
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
  const auto nulls = notNullBits(
      {false, false, false, false, true, false, false, false, false});
  const std::vector<VectorRange> ranges{{0, 3}, {3, 3}, {6, 3}, {0, 3}};
  std::vector<float> dst(12, -1.0f);
  std::vector<uint8_t> mask(12, 0xAA);

  copyRunsPadded<float>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/3,
      ranges);

  EXPECT_EQ(
      dst,
      (std::vector<float>{
          1.0f,
          2.0f,
          3.0f,
          4.0f,
          0.0f,
          6.0f,
          7.0f,
          8.0f,
          9.0f,
          1.0f,
          2.0f,
          3.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1}));
}

TEST(BufferPopulateTest, copyRunsPaddedWithoutAMask) {
  const std::vector<int32_t> values{10, 20, 30};
  const std::vector<int32_t> indices{2, 1, 0};
  const std::vector<VectorRange> ranges{{0, 0}, {1, 2}, {0, 1}};
  std::vector<int32_t> dst(6, -1);

  copyRunsPadded<int32_t>(
      SourceView<int32_t>::clean(values.data(), indices.data()),
      dst.data(),
      nullptr,
      /*width=*/2,
      ranges);

  EXPECT_EQ(dst, (std::vector<int32_t>{0, 0, 20, 10, 30, 0}));
}

TEST(BufferPopulateTest, copyRunsPaddedMergesAcrossSlotKinds) {
  // Slots of width 3: a full slot, a short one continuing it in the source
  // (one copy), its padding plus two empty slots (one fill) -- the second an
  // empty array with a non-zero offset -- then a full slot after padding,
  // which starts a new copy. Position 4 is null.
  const std::vector<float> values{
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  const auto nulls =
      notNullBits({false, false, false, false, true, false, false, false});
  const std::vector<VectorRange> ranges{{0, 3}, {3, 2}, {0, 0}, {7, 0}, {5, 3}};
  std::vector<float> dst(15, -1.0f);
  std::vector<uint8_t> mask(15, 0xAA);

  copyRunsPadded<float>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/3,
      ranges);

  EXPECT_EQ(
      dst,
      (std::vector<float>{
          1.0f,
          2.0f,
          3.0f,
          4.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          0.0f,
          6.0f,
          7.0f,
          8.0f}));
  EXPECT_EQ(
      mask,
      (std::vector<uint8_t>{1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1}));
}

TEST(BufferPopulateTest, copyRunsPaddedAcceptsZeroWidthAndNullDestination) {
  // The [N, 0] buffer of a batch whose arrays are all empty.
  const std::vector<float> values{1.0f};
  const std::vector<VectorRange> ranges{{0, 0}, {0, 0}};

  copyRunsPadded<float>(
      SourceView<float>::clean(values.data()),
      nullptr,
      nullptr,
      /*width=*/0,
      ranges);
}

TEST(BufferPopulateTest, copyRunsPaddedPadsSlotsTheMappingSkips) {
  // Slots of width 2: 0 skipped, 1 full, 2 short, 3 skipped, 4 full. Slots 1
  // and 2 are adjacent in the source, so their elements share one copy.
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  const std::vector<VectorRange> ranges{{0, 2}, {2, 1}, {3, 2}};
  const std::vector<int32_t> slots{1, 2, 4};
  std::vector<float> dst(10, -1.0f);
  std::vector<uint8_t> mask(10, 0xAA);

  copyRunsPadded<float>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/2,
      /*numSlots=*/5,
      ranges,
      [&](int64_t k) { return slots[k]; });

  EXPECT_EQ(
      dst,
      (std::vector<float>{
          0.0f, 0.0f, 1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f, 4.0f, 5.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{0, 0, 1, 1, 1, 0, 0, 0, 1, 1}));
}

TEST(BufferPopulateTest, copyRunsPaddedMapsWidthOneRanges) {
  // One value per slot, as a scalar column with absent rows writes it: absent
  // slots at both ends and in the middle, and a run broken where the source
  // skips position 2. Position 4 is null.
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  const auto nulls = notNullBits({false, false, false, false, true});
  const std::vector<VectorRange> ranges{{0, 1}, {1, 1}, {3, 1}, {4, 1}};
  const std::vector<int32_t> slots{1, 2, 3, 5};
  std::vector<float> dst(7, -1.0f);
  std::vector<uint8_t> mask(7, 0xAA);

  copyRunsPadded<float>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/1,
      /*numSlots=*/7,
      ranges,
      [&](int64_t k) { return slots[k]; });

  EXPECT_EQ(
      dst, (std::vector<float>{0.0f, 1.0f, 2.0f, 4.0f, 0.0f, 0.0f, 0.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{0, 1, 1, 1, 0, 0, 0}));
}

TEST(BufferPopulateTest, copyRunsPaddedWithoutRanges) {
  const std::vector<float> values{1.0f};
  std::vector<float> dst(6, -1.0f);
  std::vector<uint8_t> mask(6, 0xAA);

  copyRunsPadded<float>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/2,
      /*numSlots=*/3,
      {},
      [](int64_t) -> int64_t { return 0; });

  EXPECT_EQ(dst, std::vector<float>(6, 0.0f));
  EXPECT_EQ(mask, std::vector<uint8_t>(6, 0));
}

TEST(BufferPopulateTest, copyRunsPaddedMappingEverySlotMatchesIdentity) {
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::vector<VectorRange> ranges{{0, 3}, {0, 0}, {3, 1}, {4, 2}};
  const std::vector<int32_t> slots{0, 1, 2, 3};
  std::vector<float> viaIdentity(12, -1.0f);
  std::vector<float> viaMapping(12, -2.0f);

  copyRunsPadded<float>(
      SourceView<float>::clean(values.data()),
      viaIdentity.data(),
      nullptr,
      /*width=*/3,
      static_cast<int64_t>(ranges.size()),
      ranges,
      std::identity{});
  copyRunsPadded<float>(
      SourceView<float>::clean(values.data()),
      viaMapping.data(),
      nullptr,
      /*width=*/3,
      /*numSlots=*/4,
      ranges,
      [&](int64_t k) { return slots[k]; });

  EXPECT_EQ(viaIdentity, viaMapping);
}

TEST(BufferPopulateTest, copyRunContiguousAndStridedAgreeAtStrideOne) {
  // The two kernels are split because stride 1 is a memcpy rather than the
  // same loop with S = 1; they must still produce identical bytes.
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  const auto nulls = notNullBits({true, false, false, true});
  const auto source = SourceView<float>::withNulls(values.data(), nulls.data());

  std::vector<float> viaCopy(4, -1.0f);
  std::vector<float> viaScatter(4, -1.0f);
  std::vector<uint8_t> maskCopy(4, 0xAA);
  std::vector<uint8_t> maskScatter(4, 0xAA);

  copyRunContiguous<float, true>(
      source,
      viaCopy.data(),
      reinterpret_cast<bool*>(maskCopy.data()),
      kWholeRange);
  copyRunStrided<float, true>(
      source,
      viaScatter.data(),
      reinterpret_cast<bool*>(maskScatter.data()),
      /*stride=*/1,
      kWholeRange);

  EXPECT_EQ(viaCopy, viaScatter);
  EXPECT_EQ(maskCopy, maskScatter);
}

TEST(BufferPopulateTest, fillRunContiguousZeroesAndClearsMask) {
  std::vector<int32_t> dst(4, -1);
  std::vector<uint8_t> mask(4, 0xAA);

  fillRunContiguous<int32_t>(
      dst.data(), 0, reinterpret_cast<bool*>(mask.data()), false, 4);

  EXPECT_EQ(dst, std::vector<int32_t>(4, 0));
  EXPECT_EQ(mask, std::vector<uint8_t>(4, 0));
}

TEST(BufferPopulateTest, fillRunContiguousWritesANonZeroValueAndSetsMask) {
  // The reason value and mask bit are separate parameters: a run of a CONSTANT
  // is present, so it wants (k, true) -- the opposite mask bit from the absent
  // run above, with a value the old signature could not express at all.
  std::vector<int32_t> dst(4, -1);
  std::vector<uint8_t> mask(4, 0);

  fillRunContiguous<int32_t>(
      dst.data(), 7, reinterpret_cast<bool*>(mask.data()), true, 4);

  EXPECT_EQ(dst, std::vector<int32_t>(4, 7));
  EXPECT_EQ(mask, std::vector<uint8_t>(4, 1));
}

TEST(BufferPopulateTest, fillRunStridedWritesANonZeroValueAndSetsMask) {
  std::vector<int32_t> dst(8, -1);
  std::vector<uint8_t> mask(8, 0);

  fillRunStrided<int32_t>(
      dst.data(),
      7,
      reinterpret_cast<bool*>(mask.data()),
      true,
      /*stride=*/2,
      4);

  EXPECT_EQ(dst, (std::vector<int32_t>{7, -1, 7, -1, 7, -1, 7, -1}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 0, 1, 0, 1, 0, 1, 0}));
}

TEST(BufferPopulateTest, fillRunStridedLeavesNeighboursAlone) {
  std::vector<int32_t> dst(8, -1);

  fillRunStrided<int32_t>(dst.data(), 0, nullptr, false, /*stride=*/2, 4);

  EXPECT_EQ(dst, (std::vector<int32_t>{0, -1, 0, -1, 0, -1, 0, -1}));
}

TEST(BufferPopulateTest, kernelsAcceptAnEmptyRun) {
  const std::vector<float> values{1.0f};
  std::vector<float> dst{-1.0f};

  copyRunContiguous<float, false>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      nullptr,
      VectorRange{0, 0});
  copyRunStrided<float, false>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      nullptr,
      /*stride=*/4,
      VectorRange{0, 0});
  fillRunContiguous<float>(dst.data(), 0.0f, nullptr, false, 0);

  EXPECT_FLOAT_EQ(dst[0], -1.0f);
}

TEST(BufferPopulateTest, emptyRunAcceptsANullDestination) {
  // What a zero-row reservation hands back. Passing it to memcpy is undefined
  // even for zero bytes, so a kernel must not reach one. Nothing crashes in an
  // ordinary build; UBSan is what fails this without the guard.
  const std::vector<float> values{1.0f};
  const auto source = SourceView<float>::clean(values.data());

  copyRunContiguous<float, false>(source, nullptr, nullptr, VectorRange{0, 0});
}

TEST(BufferPopulateTest, dispatchSourceNullsBindsTheRuntimeBoolAtCompileTime) {
  // BOTH specializations are instantiated -- the if/else compiles both arms --
  // so what there is to assert is that the runtime bool selects the matching
  // one, and that what the callback receives is usable as a constant
  // expression. The `constexpr` local is the second half of that.
  const auto received = [](bool sourceHasNull) {
    std::optional<bool> seen;
    dispatchSourceNulls(sourceHasNull, [&](auto kSourceHasNull) {
      constexpr bool kValue = decltype(kSourceHasNull)::value;
      seen = kValue;
    });
    return seen;
  };

  EXPECT_EQ(received(false), std::optional<bool>(false));
  EXPECT_EQ(received(true), std::optional<bool>(true));
}

TEST(BufferPopulateTest, copyRunSkippingNullsPacksTheNonNullElements) {
  // Nulls at the run's start, middle and end; the run starts at offset 1.
  const std::vector<int64_t> values{9, 10, 11, 12, 13, 14, 15};
  const auto nulls = notNullBits({false, true, false, true, true, false, true});
  std::vector<int64_t> dst(6, -1);

  const auto written = copyRunSkippingNulls(
      SourceView<int64_t>::withNulls(values.data(), nulls.data()),
      dst.data(),
      VectorRange{1, 6});

  EXPECT_EQ(written, 2);
  EXPECT_EQ(dst, (std::vector<int64_t>{11, 14, -1, -1, -1, -1}));
}

TEST(BufferPopulateTest, copyRunSkippingNullsNeverGathersThroughANullIndex) {
  // Position 1 is null and its index is out of range: reading it would
  // overflow `values`.
  const std::vector<int64_t> values{7, 8};
  const std::vector<int32_t> indices{1, 1000000, 0, 1};
  const auto nulls = notNullBits({false, true, false, false});
  std::vector<int64_t> dst(4, -1);

  const auto written = copyRunSkippingNulls(
      SourceView<int64_t>::withNulls(
          values.data(), nulls.data(), indices.data()),
      dst.data(),
      kWholeRange);

  EXPECT_EQ(written, 3);
  EXPECT_EQ(dst, (std::vector<int64_t>{8, 7, 8, -1}));
}

TEST(BufferPopulateTest, copyRunSkippingNullsOfCleanAndAllNullRuns) {
  const std::vector<int64_t> values{1, 2, 3, 4};

  // Without nulls, the whole run.
  std::vector<int64_t> dst(4, -1);
  EXPECT_EQ(
      copyRunSkippingNulls(
          SourceView<int64_t>::clean(values.data()), dst.data(), kWholeRange),
      4);
  EXPECT_EQ(dst, values);

  // All null, nothing written.
  std::vector<int64_t> untouched(4, -1);
  EXPECT_EQ(
      copyRunSkippingNulls(
          SourceView<int64_t>::allNull(), untouched.data(), kWholeRange),
      0);
  EXPECT_EQ(untouched, std::vector<int64_t>(4, -1));
}

TEST(
    BufferPopulateTest,
    copyRunSkippingNullsCopiesTheLeadingAndTrailingStretch) {
  // The run [1, 5) has one null in the middle: the stretch before it starts
  // at the run's offset, and the one after it runs to the run's end.
  const std::vector<int64_t> values{9, 10, 11, 12, 13};
  const auto nulls = notNullBits({false, false, true, false, false});
  std::vector<int64_t> dst(4, -1);

  const auto written = copyRunSkippingNulls(
      SourceView<int64_t>::withNulls(values.data(), nulls.data()),
      dst.data(),
      VectorRange{1, 4});

  EXPECT_EQ(written, 3);
  EXPECT_EQ(dst, (std::vector<int64_t>{10, 12, 13, -1}));
}

TEST(BufferPopulateTest, copyRunSkippingNullsOfARunWithoutItsStreamsNulls) {
  // The stream's only null is outside the run, so the whole run is copied.
  const std::vector<int64_t> values{1, 2, 3, 4};
  const auto nulls = notNullBits({true, false, false, false});
  std::vector<int64_t> dst(3, -1);

  const auto written = copyRunSkippingNulls(
      SourceView<int64_t>::withNulls(values.data(), nulls.data()),
      dst.data(),
      VectorRange{1, 3});

  EXPECT_EQ(written, 3);
  EXPECT_EQ(dst, (std::vector<int64_t>{2, 3, 4}));
}

TEST(BufferPopulateTest, copyRunSkippingNullsOfAWhollyNullRun) {
  // Every position of the run is null, though the stream is not: nothing is
  // written, whether the values are direct or indexed.
  const std::vector<int64_t> values{1, 2, 3, 4};
  const std::vector<int32_t> indices{3, 2, 1, 0};
  const auto nulls = notNullBits({false, true, true, false});
  for (const auto* runIndices :
       {static_cast<const int32_t*>(nullptr), indices.data()}) {
    std::vector<int64_t> dst(2, -1);
    EXPECT_EQ(
        copyRunSkippingNulls(
            SourceView<int64_t>::withNulls(
                values.data(), nulls.data(), runIndices),
            dst.data(),
            VectorRange{1, 2}),
        0);
    EXPECT_EQ(dst, std::vector<int64_t>(2, -1));
  }
}

TEST(BufferPopulateTest, copyRunSkippingNullsGathersFromTheRunsPositions) {
  // Indexed runs starting at position 1, with a null at 3 and without nulls:
  // each element is read through the index at its own stream position.
  const std::vector<int64_t> values{7, 8, 9};
  const std::vector<int32_t> indices{2, 0, 1, 2, 0};
  const auto nulls = notNullBits({false, false, false, true, false});

  std::vector<int64_t> withNulls(4, -1);
  EXPECT_EQ(
      copyRunSkippingNulls(
          SourceView<int64_t>::withNulls(
              values.data(), nulls.data(), indices.data()),
          withNulls.data(),
          VectorRange{1, 4}),
      3);
  EXPECT_EQ(withNulls, (std::vector<int64_t>{7, 8, 7, -1}));

  std::vector<int64_t> clean(3, -1);
  EXPECT_EQ(
      copyRunSkippingNulls(
          SourceView<int64_t>::clean(values.data(), indices.data()),
          clean.data(),
          VectorRange{1, 3}),
      3);
  EXPECT_EQ(clean, (std::vector<int64_t>{7, 8, 9}));
}

TEST(BufferPopulateTest, copyRunSkippingNullsAcrossABitmapWord) {
  // A 4-byte element type, and a run [60, 70) crossing from the bitmap's
  // first word into its second, with nulls on both sides of the boundary.
  std::vector<int32_t> values(130);
  std::vector<bool> isNull(130, false);
  for (int32_t i = 0; i < 130; ++i) {
    values[i] = i;
  }
  isNull[63] = true;
  isNull[64] = true;
  isNull[127] = true;
  const auto nulls = notNullBits(isNull);
  std::vector<int32_t> dst(10, -1);

  const auto written = copyRunSkippingNulls(
      SourceView<int32_t>::withNulls(values.data(), nulls.data()),
      dst.data(),
      VectorRange{60, 10});

  EXPECT_EQ(written, 8);
  EXPECT_EQ(
      dst, (std::vector<int32_t>{60, 61, 62, 65, 66, 67, 68, 69, -1, -1}));
}

TEST(BufferPopulateTest, copyRunSkippingNullsOfAnEmptyRunWritesNothing) {
  // A zero-row reservation can hand back a null destination.
  const std::vector<int64_t> values{1, 2, 3, 4};
  const auto nulls = notNullBits({false, true, false, false});
  EXPECT_EQ(
      copyRunSkippingNulls(
          SourceView<int64_t>::withNulls(values.data(), nulls.data()),
          static_cast<int64_t*>(nullptr),
          VectorRange{2, 0}),
      0);
  EXPECT_EQ(
      copyRunSkippingNulls(
          SourceView<int64_t>::clean(values.data()),
          static_cast<int64_t*>(nullptr),
          VectorRange{2, 0}),
      0);
}

namespace {

// Checks copyRunSkippingNulls against the obvious loop -- each position of the
// run that is not null, in order -- over random streams: direct or indexed,
// with no, few, many or only nulls, and runs at random offsets spanning
// several bitmap words.
template <typename T>
void checkSkippingNullsAgainstReference(std::mt19937& rng) {
  const auto randInt = [&](int32_t lo, int32_t hi) {
    return std::uniform_int_distribution<int32_t>(lo, hi)(rng);
  };

  // The stream: values, a null pattern of random density, and maybe indices
  // that hold garbage at null positions.
  const int32_t size = randInt(1, 300);
  const double nullRatio =
      std::vector<double>{0.0, 0.1, 0.5, 0.9, 1.0}[randInt(0, 4)];
  std::vector<T> values(size);
  std::vector<bool> isNull(size);
  int32_t numNulls = 0;
  for (int32_t i = 0; i < size; ++i) {
    values[i] = static_cast<T>(randInt(-1000, 1000));
    isNull[i] = std::bernoulli_distribution(nullRatio)(rng);
    numNulls += isNull[i];
  }
  std::vector<int32_t> indices;
  if (randInt(0, 1) == 1) {
    indices.resize(size);
    for (int32_t i = 0; i < size; ++i) {
      indices[i] = isNull[i] ? 1'000'000 : randInt(0, size - 1);
    }
  }

  // The view, shaped as a producer must shape it: a bitmap only when the
  // stream is sparsely null.
  const auto bits = notNullBits(isNull);
  const int32_t* indexData = indices.empty() ? nullptr : indices.data();
  const auto source = numNulls == size ? SourceView<T>::allNull()
      : numNulls == 0
      ? SourceView<T>::clean(values.data(), indexData)
      : SourceView<T>::withNulls(values.data(), bits.data(), indexData);

  // A random run, and the elements the obvious loop picks from it.
  const int32_t offset = randInt(0, size);
  const VectorRange range{offset, randInt(0, size - offset)};
  std::vector<T> expected;
  for (int32_t position = offset; position < offset + range.size; ++position) {
    if (!isNull[position]) {
      expected.push_back(values[indexData ? indexData[position] : position]);
    }
  }

  // The kernel writes exactly those, and nothing past them.
  std::vector<T> dst(range.size + 1, static_cast<T>(-7777));
  const auto written = copyRunSkippingNulls(source, dst.data(), range);
  ASSERT_EQ(written, static_cast<int64_t>(expected.size()));
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), dst.begin()));
  EXPECT_EQ(dst[written], static_cast<T>(-7777));
}

} // namespace

TEST(BufferPopulateTest, copyRunSkippingNullsMatchesTheObviousLoop) {
  std::mt19937 rng(42);
  for (int iteration = 0; iteration < 2000; ++iteration) {
    SCOPED_TRACE(iteration);
    checkSkippingNullsAgainstReference<int64_t>(rng);
    checkSkippingNullsAgainstReference<int32_t>(rng);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

namespace {

// Input for transposeRuns, one vector per source: source c holds
// c * 1000 + position, so every expected element is computable without the
// kernel.
struct TransposeCase {
  int64_t numCols;
  int32_t inputOffset;
  int32_t numRows;
  std::vector<std::vector<float>> columns;

  TransposeCase(int64_t cols, int32_t offset, int32_t rows)
      : numCols{cols}, inputOffset{offset}, numRows{rows} {
    for (int64_t c = 0; c < numCols; ++c) {
      auto& column = columns.emplace_back(offset + rows);
      for (int32_t i = 0; i < offset + rows; ++i) {
        column[i] = static_cast<float>(c * 1000 + i);
      }
    }
  }

  std::vector<SourceView<float>> cleanSources() const {
    std::vector<SourceView<float>> sources;
    for (const auto& column : columns) {
      sources.push_back(SourceView<float>::clean(column.data()));
    }
    return sources;
  }

  // The transpose by definition: row r, column c reads position
  // inputOffset + r of column c.
  std::vector<float> expected() const {
    std::vector<float> rows(numRows * numCols);
    for (int32_t r = 0; r < numRows; ++r) {
      for (int64_t c = 0; c < numCols; ++c) {
        rows[r * numCols + c] = columns[c][inputOffset + r];
      }
    }
    return rows;
  }
};

} // namespace

TEST(BufferPopulateTest, transposeRunsTransposesNarrowAndWide) {
  // Below and above the tiling floor, with an offset into the sources.
  for (const int64_t numCols : {int64_t{3}, kMinTileCols + 3}) {
    SCOPED_TRACE(numCols);
    const TransposeCase input(numCols, /*offset=*/5, /*rows=*/37);
    std::vector<float> data(input.numRows * numCols, -1.0f);
    std::vector<uint8_t> mask(data.size(), 0xAA);

    transposeRuns<float>(
        input.cleanSources(),
        data.data(),
        reinterpret_cast<bool*>(mask.data()),
        numCols,
        VectorRange{input.inputOffset, input.numRows});

    EXPECT_EQ(data, input.expected());
    EXPECT_EQ(mask, std::vector<uint8_t>(data.size(), 1));
  }
}

TEST(BufferPopulateTest, transposeRunsReadsAnIndexedSourceWhenWide) {
  // A wide output whose first source is indexed: positions read through the
  // indices, which reverse the column.
  const TransposeCase input(kMinTileCols + 3, /*offset=*/0, /*rows=*/16);
  std::vector<int32_t> reversed(input.numRows);
  for (int32_t i = 0; i < input.numRows; ++i) {
    reversed[i] = input.numRows - 1 - i;
  }
  auto sources = input.cleanSources();
  sources[0] =
      SourceView<float>::clean(input.columns[0].data(), reversed.data());
  std::vector<float> data(input.numRows * input.numCols, -1.0f);

  transposeRuns<float>(
      sources, data.data(), nullptr, input.numCols, {0, input.numRows});

  auto expected = input.expected();
  for (int32_t r = 0; r < input.numRows; ++r) {
    expected[r * input.numCols] = input.columns[0][reversed[r]];
  }
  EXPECT_EQ(data, expected);
}

TEST(BufferPopulateTest, transposeRunsZeroesNullsAndMasksThemOff) {
  // Narrow and wide, each with one null in its last column.
  for (const int64_t numCols : {int64_t{3}, kMinTileCols + 3}) {
    SCOPED_TRACE(numCols);
    const TransposeCase input(numCols, /*offset=*/0, /*rows=*/8);
    std::vector<bool> isNull(input.numRows, false);
    isNull[2] = true;
    const auto bits = notNullBits(isNull);
    auto sources = input.cleanSources();
    sources.back() =
        SourceView<float>::withNulls(input.columns.back().data(), bits.data());
    std::vector<float> data(input.numRows * numCols, -1.0f);
    std::vector<uint8_t> mask(data.size(), 0xAA);

    transposeRuns<float>(
        sources,
        data.data(),
        reinterpret_cast<bool*>(mask.data()),
        numCols,
        VectorRange{0, input.numRows});

    auto expected = input.expected();
    std::vector<uint8_t> expectedMask(data.size(), 1);
    expected[2 * numCols + numCols - 1] = 0.0f;
    expectedMask[2 * numCols + numCols - 1] = 0;
    EXPECT_EQ(data, expected);
    EXPECT_EQ(mask, expectedMask);
  }
}

// ---------------------------------------------------------------------------
// Widening copies: float sources into double destinations, for a leaf that
// declares a float64 value type over REAL input. None of the values is exact
// in decimal, so a copy that went through anything but float -> double would
// not match static_cast<double>.
// ---------------------------------------------------------------------------

namespace {

static_assert(kIsLosslessCopy<float, float>);
static_assert(kIsLosslessCopy<double, double>);
static_assert(kIsLosslessCopy<int32_t, int32_t>);
static_assert(kIsLosslessCopy<float, double>);
static_assert(!kIsLosslessCopy<double, float>);
static_assert(!kIsLosslessCopy<int32_t, float>);
static_assert(!kIsLosslessCopy<int32_t, double>);
static_assert(!kIsLosslessCopy<int64_t, double>);

std::vector<double> widened(const std::vector<float>& values) {
  return {values.begin(), values.end()};
}

} // namespace

TEST(BufferPopulateTest, copyRunWidensDirectSourcesAndPatchesNulls) {
  const std::vector<float> values{0.1f, 0.2f, 0.3f, 0.7f};
  const auto nulls = notNullBits({false, true, false, false});
  std::vector<double> dst(4, -1.0);
  std::vector<uint8_t> mask(4, 0xAA);

  copyRunContiguous<float, /*kSourceHasNull=*/true, double>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      kWholeRange);

  EXPECT_EQ(dst, widened({0.1f, 0.0f, 0.3f, 0.7f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 0, 1, 1}));
}

TEST(BufferPopulateTest, copyRunWidensDirectSourcesAndPatchesNullsWithoutMask) {
  const std::vector<float> values{0.1f, 0.2f, 0.3f, 0.7f};
  const auto nulls = notNullBits({false, true, false, true});
  std::vector<double> dst(4, -1.0);

  copyRunContiguous<float, /*kSourceHasNull=*/true, double>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      nullptr,
      kWholeRange);

  EXPECT_EQ(dst, widened({0.1f, 0.0f, 0.3f, 0.0f}));
}

TEST(BufferPopulateTest, copyRunWidensWithoutNulls) {
  const std::vector<float> values{0.1f, 0.2f, 0.3f, 0.7f};
  std::vector<double> dst(4, -1.0);

  copyRunContiguous<float, /*kSourceHasNull=*/false, double>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      nullptr,
      kWholeRange);

  EXPECT_EQ(dst, widened(values));
}

TEST(BufferPopulateTest, copyRunWidensCleanIndexedSources) {
  const std::vector<float> values{0.1f, 0.2f, 0.3f};
  const std::vector<int32_t> indices{2, 0, 1, 2};
  std::vector<double> dst(4, -1.0);
  std::vector<uint8_t> mask(4, 0xAA);

  copyRunContiguous<float, /*kSourceHasNull=*/false, double>(
      SourceView<float>::clean(values.data(), indices.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      kWholeRange);

  EXPECT_EQ(dst, widened({0.3f, 0.1f, 0.2f, 0.3f}));
  EXPECT_EQ(mask, std::vector<uint8_t>(4, 1));

  std::vector<double> dstNoMask(4, -1.0);
  copyRunContiguous<float, /*kSourceHasNull=*/false, double>(
      SourceView<float>::clean(values.data(), indices.data()),
      dstNoMask.data(),
      nullptr,
      kWholeRange);

  EXPECT_EQ(dstNoMask, widened({0.3f, 0.1f, 0.2f, 0.3f}));
}

TEST(BufferPopulateTest, copyRunWidensIndexedSourcesWithoutGatheringNulls) {
  const std::vector<float> values{0.1f, 0.2f};
  // Out-of-range indices at the null positions: the null test comes first.
  const std::vector<int32_t> indices{1, 9999, 0, 9999};
  const auto nulls = notNullBits({false, true, false, true});
  std::vector<double> dst(4, -1.0);
  std::vector<uint8_t> mask(4, 0xAA);

  copyRunContiguous<float, /*kSourceHasNull=*/true, double>(
      SourceView<float>::withNulls(values.data(), nulls.data(), indices.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      kWholeRange);

  EXPECT_EQ(dst, widened({0.2f, 0.0f, 0.1f, 0.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 0, 1, 0}));
}

TEST(BufferPopulateTest, copyRunWidensAllNullSources) {
  std::vector<double> dst(4, -1.0);
  std::vector<uint8_t> mask(4, 0xAA);

  copyRunContiguous<float, /*kSourceHasNull=*/true, double>(
      SourceView<float>::allNull(),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      kWholeRange);

  EXPECT_EQ(dst, std::vector<double>(4, 0.0));
  EXPECT_EQ(mask, std::vector<uint8_t>(4, 0));
}

TEST(BufferPopulateTest, copyRunsPaddedWidensAndPads) {
  // Slots of width 3: full, empty, one element, two elements with a null.
  const std::vector<float> values{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
  const auto nulls = notNullBits({false, false, false, false, false, true});
  const std::vector<VectorRange> ranges{{0, 3}, {0, 0}, {3, 1}, {4, 2}};
  std::vector<double> dst(12, -1.0);
  std::vector<uint8_t> mask(12, 0xAA);

  copyRunsPadded<float, double>(
      SourceView<float>::withNulls(values.data(), nulls.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/3,
      ranges);

  EXPECT_EQ(
      dst,
      widened(
          {0.1f,
           0.2f,
           0.3f,
           0.0f,
           0.0f,
           0.0f,
           0.4f,
           0.0f,
           0.0f,
           0.5f,
           0.0f,
           0.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0}));
}

TEST(BufferPopulateTest, copyRunsPaddedWidensIndexedSourcesWithoutAMask) {
  // Every index names one element, as a dictionary over a constant does,
  // except at the null position, whose index is out of range.
  const std::vector<float> values{0.3f};
  const std::vector<int32_t> indices{0, 0, 9999, 0};
  const auto nulls = notNullBits({false, false, true, false});
  const std::vector<VectorRange> ranges{{0, 2}, {2, 2}};
  std::vector<double> dst(6, -1.0);

  copyRunsPadded<float, double>(
      SourceView<float>::withNulls(values.data(), nulls.data(), indices.data()),
      dst.data(),
      nullptr,
      /*width=*/3,
      ranges);

  EXPECT_EQ(dst, widened({0.3f, 0.3f, 0.0f, 0.0f, 0.3f, 0.0f}));
}

TEST(BufferPopulateTest, copyRunsPaddedWidensAllNullSources) {
  const std::vector<VectorRange> ranges{{0, 2}, {2, 1}};
  std::vector<double> dst(4, -1.0);
  std::vector<uint8_t> mask(4, 0xAA);

  copyRunsPadded<float, double>(
      SourceView<float>::allNull(),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/2,
      ranges);

  EXPECT_EQ(dst, std::vector<double>(4, 0.0));
  EXPECT_EQ(mask, std::vector<uint8_t>(4, 0));
}

TEST(BufferPopulateTest, copyRunsPaddedWidensWithSlotMapping) {
  // Slots 0 and 2 are filled; slots 1 and 3 are skipped and zero-padded.
  const std::vector<float> values{0.1f, 0.2f, 0.3f};
  const std::vector<VectorRange> ranges{{0, 2}, {2, 1}};
  const std::vector<int64_t> slots{0, 2};
  std::vector<double> dst(8, -1.0);
  std::vector<uint8_t> mask(8, 0xAA);

  copyRunsPadded<float, double>(
      SourceView<float>::clean(values.data()),
      dst.data(),
      reinterpret_cast<bool*>(mask.data()),
      /*width=*/2,
      /*numSlots=*/4,
      ranges,
      [&](int64_t i) { return slots[i]; });

  EXPECT_EQ(dst, widened({0.1f, 0.2f, 0.0f, 0.0f, 0.3f, 0.0f, 0.0f, 0.0f}));
  EXPECT_EQ(mask, (std::vector<uint8_t>{1, 1, 0, 0, 1, 0, 0, 0}));
}
