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

// Direct tests for the tiled column-to-row transpose, against a scalar
// reference transpose of the same sources, for every strategy compiled into
// the target.
//
// Every case is checked position by position against a plain loop over the
// same SourceViews, built by hand over plain buffers.
//
// What transposeRunsTiled() does, on the data these tests build.
//
// Input: one SourceView per output column, each a contiguous run of that
// column's rows -- column-major. Column c, row r holds c * 100000 + r + 1, so
// a misplaced element can never match by accident, and the columns cycle
// through the null shapes -- clean, all null, sparse, mostly null, then a
// bitmap without nulls, long null runs and a bitmap of only nulls:
//
//   column 0 (clean):        1       2       3       4      ...
//   column 1 (all null):     no values, no bitmap
//   column 2 (sparse):       200001  200002  200003  null   ...
//   column 3 (mostly null):  300001  null    null    null   ...
//
// Indexed cases read every other column through indices that reverse its
// buffer, with an out-of-range index at each null row, which the kernel must
// not read.
//
// Output: row-major, each row holding every column's value for that row,
// `stride` elements apart. A null is written as 0 with its mask byte false:
//
//   data  row 0:  1  0  200001  300001  | padding
//         row 1:  2  0  200002       0  | padding
//         row 2:  3  0  200003       0  | padding
//         row 3:  4  0       0       0  | padding
//   mask  row 0:  1  0  1  1
//         row 1:  1  0  1  0
//         ...
//
// It gets there one tile at a time, in two steps. A tile is 128 rows x 64
// columns of 4-byte elements, or for a shorter call fewer rows and more
// columns in the same 32 KB (tileShape()).
//
// 1. Stage. Each column's slice of the tile goes into its own contiguous slot
// of
//    a scratch tile, column-major like the input: a memcpy for a clean column,
//    a memset(0) for an all-null one, a memcpy and then zeroing the null rows
//    for a sparse one, a gather for an indexed one. The mask is staged the
//    same way, as bytes:
//
//      scratch:  [ col 0, rows 0..127 ][ col 1, rows 0..127 ] ... [ col 63 ]
//
// 2. Write out. With AVX2, the tile is transposed in 8x8 blocks. Eight
//    registers are loaded with rows r..r+7 of columns c..c+7, one column per
//    register, transposed in registers (transpose8x8()), and stored as rows
//    r..r+7 of the output, eight columns each:
//
//      load                          store
//      v0 = col c,   rows r..r+7  ->  row r,   cols c..c+7
//      v1 = col c+1, rows r..r+7  ->  row r+1, cols c..c+7
//      ...
//      v7 = col c+7, rows r..r+7  ->  row r+7, cols c..c+7
//
//    The mask's 1-byte columns go through 16x16 blocks the same way
//    (transpose16x16()). Rows or columns left over past a multiple of the
//    block are copied one element at a time, and so is the whole tile with the
//    scalar strategy, which the tests run on every target. The blocks go to a
//    small buffer, and each of its rows is written to the output in whole
//    cache lines, with a row's partial lines handled at its two ends.
//
// So the cases below pick shapes on and next to those block-wide, tile-wide
// and line-wide edges, and the output gets padding past each row's last
// column, filled with a sentinel, to catch any write that runs past a row.

#include "a11/encoder/TiledTranspose.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <type_traits>
#include <vector>

using namespace facebook::a11::detail;

namespace {

// How a test column's rows are null.
enum class Nulls {
  kNone, // no bitmap
  kAll, // no values and no bitmap: the all-null view
  kSparse, // every 7th row
  kMost, // all but every 9th row
  kFlaggedClean, // a bitmap with no null in it
  kLongRuns, // rows 64..191 of every 256: whole 64-row words of nulls
  kAllInBitmap, // values, and a bitmap with every row null
  kRandom, // a random density, drawn per column
};

// Columns cycle through the fixed shapes, so each tile mixes them.
constexpr Nulls kNullCycle[] = {
    Nulls::kNone,
    Nulls::kAll,
    Nulls::kSparse,
    Nulls::kMost,
    Nulls::kFlaggedClean,
    Nulls::kLongRuns,
    Nulls::kAllInBitmap};
constexpr int64_t kNumFixedShapes = std::size(kNullCycle);

// Whether `row` of a column with a fixed shape is null.
bool isNull(Nulls nulls, int64_t row) {
  switch (nulls) {
    case Nulls::kNone:
    case Nulls::kFlaggedClean:
      return false;
    case Nulls::kAll:
    case Nulls::kAllInBitmap:
      return true;
    case Nulls::kSparse:
      return row % 7 == 3;
    case Nulls::kMost:
      return row % 9 != 0;
    case Nulls::kLongRuns:
      return row % 256 >= 64 && row % 256 < 192;
    case Nulls::kRandom:
      break;
  }
  return false;
}

// Column c, row r holds this, so a misplaced element cannot match by accident.
template <typename T>
T valueAt(int64_t c, int64_t row) {
  return static_cast<T>(c * 100'000 + row + 1);
}

// Every column's values, null flags and bitmap, and the views over them.
template <typename T>
struct Sources {
  // All columns' values back to back, each after a one-element gap, so no
  // column starts on a vector-aligned address. Used when `sliced`.
  std::vector<T> shared;
  std::vector<std::vector<T>> values;
  std::vector<std::vector<bool>> nulls;
  std::vector<std::vector<uint64_t>> notNullBits;
  std::vector<std::vector<int32_t>> indices;
  std::vector<SourceView<T>> views;
};

// Builds one column per entry of `shapes`, each `length` rows long, from
// separate buffers or, when `sliced`, from one shared buffer. When `indexed`,
// every other column, from the first, is stored reversed and read through
// indices, out of range at its null rows.
template <typename T>
std::unique_ptr<Sources<T>> makeSources(
    const std::vector<Nulls>& shapes,
    int64_t length,
    bool sliced,
    std::mt19937& rng,
    bool indexed = false) {
  const auto numCols = static_cast<int64_t>(shapes.size());
  auto sources = std::make_unique<Sources<T>>();
  sources->values.resize(numCols);
  sources->nulls.resize(numCols);
  sources->notNullBits.resize(numCols);
  sources->indices.resize(numCols);
  sources->views.resize(numCols);
  if (sliced) {
    sources->shared.resize(numCols * (length + 1));
  }

  for (int64_t c = 0; c < numCols; ++c) {
    // The column's values, in its own buffer or its slice of the shared one.
    T* values = nullptr;
    if (sliced) {
      values = sources->shared.data() + c * (length + 1) + 1;
    } else {
      sources->values[c].resize(length);
      values = sources->values[c].data();
    }
    const bool reversed = indexed && c % 2 == 0;
    for (int64_t row = 0; row < length; ++row) {
      values[reversed ? length - 1 - row : row] = valueAt<T>(c, row);
    }

    // Which rows are null: a fixed pattern, or a random density.
    auto& nulls = sources->nulls[c];
    nulls.resize(length);
    std::bernoulli_distribution nullAt(
        std::uniform_real_distribution<double>(0, 1)(rng));
    for (int64_t row = 0; row < length; ++row) {
      nulls[row] =
          shapes[c] == Nulls::kRandom ? nullAt(rng) : isNull(shapes[c], row);
    }

    // A reversed column's indices, out of range at its null rows.
    const int32_t* indices = nullptr;
    if (reversed) {
      auto& columnIndices = sources->indices[c];
      columnIndices.resize(length);
      for (int64_t row = 0; row < length; ++row) {
        columnIndices[row] = nulls[row]
            ? std::numeric_limits<int32_t>::max()
            : static_cast<int32_t>(length - 1 - row);
      }
      indices = columnIndices.data();
    }

    // The view: none of either buffer for all null, no bitmap for clean,
    // otherwise values and a bitmap, where a SET bit means NOT null.
    if (shapes[c] == Nulls::kAll) {
      sources->views[c] = SourceView<T>::allNull();
      continue;
    }
    if (shapes[c] == Nulls::kNone) {
      sources->views[c] = SourceView<T>::clean(values, indices);
      continue;
    }
    auto& bits = sources->notNullBits[c];
    bits.assign((length + 63) / 64, ~uint64_t{0});
    for (int64_t row = 0; row < length; ++row) {
      if (nulls[row]) {
        bits[row >> 6] &= ~(uint64_t{1} << (row & 63));
      }
    }
    sources->views[c] = SourceView<T>::withNulls(values, bits.data(), indices);
  }
  return sources;
}

// A buffer of `size` elements, all `fill`, starting on a cache line, with a
// line's worth of slack on either side that must stay `fill` too.
template <typename T>
struct LineAlignedBuffer {
  static constexpr int64_t kSlack = 64 / sizeof(T);

  LineAlignedBuffer(int64_t size, T fill) : storage(size + 3 * kSlack, fill) {
    const auto misalign = reinterpret_cast<uintptr_t>(storage.data()) % 64;
    origin = kSlack + (misalign == 0 ? 0 : (64 - misalign) / sizeof(T));
  }

  T* data() {
    return storage.data() + origin;
  }

  std::vector<T> storage;
  int64_t origin;
};

// Where the output goes: padding columns after each row, rows of the buffer
// before the written ones, and a shift of whole elements past the cache line
// the buffer starts on.
struct Layout {
  int64_t padding = 3;
  int64_t rowsBefore = 0;
  int64_t shift = 0;
};

// Transposes rows [firstRow, firstRow + numRows) of `sources` into a buffer
// laid out by `layout`, followed by one guard row, all pre-filled with a
// sentinel. Checks every element and mask byte of the written rows against
// the reference, and that every other element of the buffer -- padding, the
// rows before, the guard row -- still holds the sentinel.
template <typename TStrategy, typename T>
void checkTranspose(
    const Sources<T>& sources,
    int64_t numRows,
    int64_t firstRow,
    bool withMask,
    const Layout& layout) {
  const auto numCols = static_cast<int64_t>(sources.views.size());
  const int64_t stride = numCols + layout.padding;
  ASSERT_GT(stride, 0);
  SCOPED_TRACE(
      ::testing::Message() << "rows=" << numRows << " cols=" << numCols
                           << " firstRow=" << firstRow << " mask=" << withMask
                           << " padding=" << layout.padding << " rowsBefore="
                           << layout.rowsBefore << " shift=" << layout.shift);

  // The buffers, all sentinel, and where the written rows start in them.
  constexpr T kSentinel = static_cast<T>(-7);
  const int64_t totalRows = layout.rowsBefore + numRows + 1;
  const int64_t size = layout.shift + totalRows * stride;
  LineAlignedBuffer<T> data(size, kSentinel);
  LineAlignedBuffer<uint8_t> maskBytes(size, 2);
  const int64_t base = layout.shift + layout.rowsBefore * stride;
  bool* mask =
      withMask ? reinterpret_cast<bool*>(maskBytes.data() + base) : nullptr;

  transposeRunsWith<TStrategy, T>(
      sources.views, data.data() + base, mask, stride, firstRow, numRows);

  // Every element of both buffers, slack included: written positions against
  // the reference, the rest still the sentinel.
  const auto written = [&](int64_t position) {
    return position >= 0 && position / stride < numRows &&
        position % stride < numCols;
  };
  int64_t mismatches = 0;
  for (int64_t i = 0; i < static_cast<int64_t>(data.storage.size()); ++i) {
    const int64_t position = i - data.origin - base;
    if (!written(position)) {
      mismatches += data.storage[i] != kSentinel;
      continue;
    }
    const int64_t r = position / stride;
    const int64_t c = position % stride;
    const bool null = sources.nulls[c][firstRow + r];
    mismatches +=
        data.storage[i] != (null ? T{0} : valueAt<T>(c, firstRow + r));
  }
  for (int64_t i = 0; i < static_cast<int64_t>(maskBytes.storage.size()); ++i) {
    const int64_t position = i - maskBytes.origin - base;
    if (!withMask || !written(position)) {
      mismatches += maskBytes.storage[i] != 2;
      continue;
    }
    const bool null =
        sources.nulls[position % stride][firstRow + position / stride];
    mismatches += maskBytes.storage[i] != (null ? 0 : 1);
  }
  EXPECT_EQ(mismatches, 0);
}

// Builds `numCols` columns cycling through the fixed null shapes, long enough
// for the window, and checks one transpose of them.
template <typename TStrategy, typename T>
void checkCase(
    int64_t numRows,
    int64_t numCols,
    int64_t firstRow,
    bool withMask,
    const Layout& layout = {},
    bool sliced = false,
    bool indexed = false) {
  std::vector<Nulls> shapes;
  for (int64_t c = 0; c < numCols; ++c) {
    shapes.push_back(kNullCycle[c % kNumFixedShapes]);
  }
  std::mt19937 rng(0);
  const auto sources =
      makeSources<T>(shapes, firstRow + numRows, sliced, rng, indexed);
  checkTranspose<TStrategy, T>(*sources, numRows, firstRow, withMask, layout);
}

// Transposes one block of TElement with TStrategy, alone: kBlock columns of
// kBlock rows, staged column j at j * kTileRows, into rows of an output whose
// stride leaves padding. Checks every element against the staged one, and that
// the padding keeps its sentinel. Nothing to check where the strategy has no
// block for TElement's width.
template <typename TStrategy, typename TElement>
void checkOneBlock() {
  constexpr int64_t kBlock = TStrategy::template kBlock<TElement>;
  if constexpr (kBlock > 1) {
    SCOPED_TRACE(::testing::Message() << "element bytes=" << sizeof(TElement));

    // The staged block, every element distinct: j * kBlock + i fits even a
    // byte for a 16x16 block.
    std::vector<TElement> staged(kBlock * kTileRows, TElement{});
    for (int64_t j = 0; j < kBlock; ++j) {
      for (int64_t i = 0; i < kBlock; ++i) {
        staged[j * kTileRows + i] = static_cast<TElement>(j * kBlock + i);
      }
    }

    // The output, three padding columns past the block, all sentinel.
    constexpr int64_t kStride = kBlock + 3;
    const auto kSentinel = static_cast<TElement>(-7);
    std::vector<TElement> out(kBlock * kStride, kSentinel);

    TStrategy::transposeBlock(staged.data(), kTileRows, out.data(), kStride);

    // Output row i, column j holds staged column j, row i; padding untouched.
    int64_t mismatches = 0;
    for (int64_t i = 0; i < kBlock; ++i) {
      for (int64_t j = 0; j < kStride; ++j) {
        const auto expected =
            j < kBlock ? staged[j * kTileRows + i] : kSentinel;
        mismatches += out[i * kStride + j] != expected;
      }
    }
    EXPECT_EQ(mismatches, 0);
  }
}

// Row counts and column counts straddling the 8- and 16-wide block edges and
// the 128 x 64 tile edges. 24 leaves the mask an 8-wide edge past a whole
// 16-wide block, where the values have only whole 8-wide ones.
constexpr int64_t kRowCounts[] =
    {1, 7, 8, 9, 15, 16, 17, 24, 127, 128, 129, 257};
constexpr int64_t kColCounts[] = {1, 7, 8, 9, 15, 16, 17, 24, 63, 64, 65, 129};

// The same for 8-byte elements, whose blocks are 4 wide and whose full tile is
// 128 x 32.
constexpr int64_t kRowCounts8[] = {1, 3, 4, 5, 15, 16, 17, 127, 128, 129, 257};
constexpr int64_t kColCounts8[] = {1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 65};

// Every strategy compiled into the target.
template <typename TStrategy>
class TiledTransposeTest : public ::testing::Test {};

using Strategies = ::testing::Types<
#if A11_TILE_AVX2
    Avx2Tile,
#endif
    ScalarTile>;
TYPED_TEST_SUITE(TiledTransposeTest, Strategies);

} // namespace

TYPED_TEST(TiledTransposeTest, floatShapeMatrix) {
  for (const auto rows : kRowCounts) {
    for (const auto cols : kColCounts) {
      for (const bool withMask : {false, true}) {
        checkCase<TypeParam, float>(rows, cols, /*firstRow=*/0, withMask);
      }
    }
  }
}

TYPED_TEST(TiledTransposeTest, int32ShapeMatrix) {
  for (const auto rows : kRowCounts) {
    for (const auto cols : kColCounts) {
      checkCase<TypeParam, int32_t>(
          rows, cols, /*firstRow=*/0, /*withMask=*/true);
    }
  }
}

TYPED_TEST(TiledTransposeTest, eightByteShapeMatrix) {
  for (const auto rows : kRowCounts8) {
    for (const auto cols : kColCounts8) {
      for (const bool withMask : {false, true}) {
        checkCase<TypeParam, double>(rows, cols, /*firstRow=*/0, withMask);
      }
      checkCase<TypeParam, int64_t>(
          rows, cols, /*firstRow=*/37, /*withMask=*/true);
    }
  }
}

// A slice starting mid-input reads its sources at absolute positions, and its
// null bitmaps at a bit offset that is not word aligned.
TYPED_TEST(TiledTransposeTest, nonZeroFirstRow) {
  for (const int64_t firstRow : {1, 37, 64, 200}) {
    checkCase<TypeParam, float>(129, 65, firstRow, /*withMask=*/true);
    checkCase<TypeParam, float>(128, 64, firstRow, /*withMask=*/false);
  }
}

// A call shorter than kTileRows gets a wider tile (tileShape()): these cross
// its column edge, exactly and one past, with the rows on and off a 16-row
// block, and starting mid-input.
TYPED_TEST(TiledTransposeTest, shortCallsTileWider) {
  for (const auto rows : {1, 8, 16, 17, 33, 48, 100, 127}) {
    const auto tileCols = tileShape<float>(rows).cols;
    for (const auto cols : {tileCols, tileCols + 1, 2 * tileCols + 7}) {
      for (const bool withMask : {false, true}) {
        checkCase<TypeParam, float>(rows, cols, /*firstRow=*/0, withMask);
      }
      checkCase<TypeParam, int32_t>(
          rows, cols, /*firstRow=*/37, /*withMask=*/true);
    }

    // 8-byte elements get half the columns in the same budget.
    const auto tileCols8 = tileShape<double>(rows).cols;
    for (const auto cols : {tileCols8, tileCols8 + 1, 2 * tileCols8 + 3}) {
      checkCase<TypeParam, double>(
          rows, cols, /*firstRow=*/0, /*withMask=*/true);
      checkCase<TypeParam, int64_t>(
          rows, cols, /*firstRow=*/37, /*withMask=*/true);
    }
  }
}

// Rows that start on cache lines: the write-out has no partial first line,
// and slices that end on a line boundary carry nothing to the next tile.
TYPED_TEST(TiledTransposeTest, rowsOnLineBoundaries) {
  for (const int64_t rows : {33, 128, 129}) {
    // 4-byte rows of 64, 128 and 112 elements: 4, 8 and 7 lines.
    for (const auto [cols, padding] :
         {std::pair<int64_t, int64_t>{64, 0}, {128, 0}, {100, 12}}) {
      const Layout layout{.padding = padding};
      checkCase<TypeParam, float>(rows, cols, 0, /*withMask=*/true, layout);
    }

    // 8-byte rows of 32 and 40 elements: 4 and 5 lines.
    for (const int64_t cols : {32, 40}) {
      const Layout layout{.padding = 0};
      checkCase<TypeParam, double>(rows, cols, 0, /*withMask=*/true, layout);
    }
  }
}

// Rows starting at every kind of offset into a cache line, with slices
// shorter than a line, ending inside one, and spanning several column tiles,
// so each row's partial first line, its carried lines and its partial last
// line all occur.
TYPED_TEST(TiledTransposeTest, rowsAgainstLineBoundaries) {
  for (const int64_t shift : {0, 1, 7, 15}) {
    for (const int64_t rows : {9, 129}) {
      for (const int64_t cols : {1, 15, 17, 65, 129, 600}) {
        const Layout layout{.padding = 1, .shift = shift};
        checkCase<TypeParam, float>(rows, cols, 0, /*withMask=*/true, layout);
        checkCase<TypeParam, int32_t>(
            rows, cols, 0, /*withMask=*/false, layout);
      }
      for (const int64_t cols : {1, 7, 9, 33, 300}) {
        const Layout layout{.padding = 1, .shift = shift % 8};
        checkCase<TypeParam, int64_t>(rows, cols, 0, /*withMask=*/true, layout);
      }
    }
  }
}

namespace {

// A strategy with the target's blocks that records how the output is written:
// the lines handed to storeLine(), and the fences.
struct RecordingTile {
  template <typename TElement>
  static constexpr int64_t kBlock = BestTile::template kBlock<TElement>;

#if A11_TILE_AVX2
  template <typename TElement>
  static void transposeBlock(
      const TElement* src,
      int64_t srcStride,
      TElement* dst,
      int64_t dstStride) {
    BestTile::transposeBlock(src, srcStride, dst, dstStride);
  }
#endif

  static void storeLine(uint8_t* dst, const uint8_t* src) {
    lines().push_back(dst);
    std::memcpy(dst, src, 64);
  }

  static void fenceStores() {
    ++fences();
  }

  static std::vector<const uint8_t*>& lines() {
    static thread_local std::vector<const uint8_t*> lines;
    return lines;
  }

  static int64_t& fences() {
    static thread_local int64_t fences = 0;
    return fences;
  }
};

// Transposes `numCols` columns of `numRows` rows into rows `shift` elements
// past a cache line, and checks how the output was written: each whole line
// inside an output row, values and mask, goes through storeLine() exactly
// once and nothing else does, so only a row's partial first and last lines
// take ordinary stores; the call fences once; and no carried line is left
// behind for the next call.
template <typename T>
void checkLineWrites(
    int64_t numRows,
    int64_t numCols,
    bool withMask,
    int64_t shift) {
  SCOPED_TRACE(
      ::testing::Message() << "rows=" << numRows << " cols=" << numCols
                           << " mask=" << withMask << " shift=" << shift
                           << " element bytes=" << sizeof(T));

  // The sources and the output, its rows `stride` elements apart.
  std::vector<Nulls> shapes;
  shapes.reserve(numCols);
  for (int64_t c = 0; c < numCols; ++c) {
    shapes.push_back(kNullCycle[c % kNumFixedShapes]);
  }
  std::mt19937 rng(0);
  const auto sources = makeSources<T>(shapes, numRows, /*sliced=*/false, rng);
  const int64_t stride = numCols + 1;
  LineAlignedBuffer<T> data(shift + numRows * stride, T{});
  LineAlignedBuffer<uint8_t> maskBytes(shift + numRows * stride, 0);
  T* out = data.data() + shift;
  bool* mask =
      withMask ? reinterpret_cast<bool*>(maskBytes.data() + shift) : nullptr;

  RecordingTile::lines().clear();
  RecordingTile::fences() = 0;
  transposeRunsWith<RecordingTile, T>(
      sources->views, out, mask, stride, /*inputOffset=*/0, numRows);

  // The whole lines inside each output row.
  std::vector<const uint8_t*> expected;
  const auto addLines = [&](const uint8_t* row, int64_t bytes) {
    const auto misalign =
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(row) % 64);
    for (int64_t offset = misalign == 0 ? 0 : 64 - misalign;
         offset + 64 <= bytes;
         offset += 64) {
      expected.push_back(row + offset);
    }
  };
  for (int64_t r = 0; r < numRows; ++r) {
    addLines(
        reinterpret_cast<const uint8_t*>(out + r * stride),
        numCols * static_cast<int64_t>(sizeof(T)));
    if (withMask) {
      addLines(reinterpret_cast<const uint8_t*>(mask + r * stride), numCols);
    }
  }

  // Exactly those, each once.
  auto actual = RecordingTile::lines();
  std::sort(actual.begin(), actual.end());
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(RecordingTile::fences(), 1);
  for (const auto& carries : tileScratch().carries) {
    for (const auto& carry : carries) {
      EXPECT_EQ(carry.size, 0);
    }
  }
}

} // namespace

// How the write-out writes: whole lines streamed, each exactly once, for rows
// at several offsets into a line, rows of one and of many column tiles, both
// element widths, with and without the mask.
TEST(TiledTransposeLineWritesTest, wholeLinesStreamedOnce) {
  for (const int64_t shift : {0, 1, 7}) {
    for (const int64_t rows : {1, 9, 33, 129}) {
      for (const int64_t cols : {1, 17, 64, 65, 129, 600}) {
        for (const bool withMask : {false, true}) {
          checkLineWrites<float>(rows, cols, withMask, shift);
          checkLineWrites<double>(rows, cols, withMask, shift);
        }
      }
    }
  }

  // A call with no rows still fences, and writes nothing.
  checkLineWrites<float>(0, 65, /*withMask=*/true, 0);
}

// The thread-local scratch is reused across calls: a tile that staged values
// must not leak them into the next call's all-null columns.
TYPED_TEST(TiledTransposeTest, scratchReuseAcrossCalls) {
  checkCase<TypeParam, float>(128, 64, /*firstRow=*/0, /*withMask=*/true);
  checkCase<TypeParam, float>(128, 64, /*firstRow=*/5, /*withMask=*/true);
  checkCase<TypeParam, int32_t>(257, 129, /*firstRow=*/0, /*withMask=*/true);

  // And across widths, whose tiles lay the same scratch out differently.
  checkCase<TypeParam, double>(128, 64, /*firstRow=*/0, /*withMask=*/true);
  checkCase<TypeParam, float>(128, 64, /*firstRow=*/3, /*withMask=*/true);
  checkCase<TypeParam, int64_t>(33, 300, /*firstRow=*/0, /*withMask=*/true);
}

// Bitmaps with nothing to patch: every column carries a bitmap and no null,
// as producers often send, so values are copied and every mask byte is 1.
TYPED_TEST(TiledTransposeTest, bitmapWithoutNulls) {
  std::mt19937 rng(0);
  for (const int64_t firstRow : {0, 37}) {
    const auto sources = makeSources<float>(
        std::vector<Nulls>(65, Nulls::kFlaggedClean),
        firstRow + 257,
        false,
        rng);
    checkTranspose<TypeParam, float>(
        *sources, 257, firstRow, /*withMask=*/true, {});
  }
}

// Long null runs make whole 64-row words of a bitmap null, and a bitmap-backed
// column can be null throughout: the null patch's whole-word path, which the
// all-null view, having no bitmap, never takes.
TYPED_TEST(TiledTransposeTest, wholeNullWordsInBitmaps) {
  for (const int64_t firstRow : {0, 64, 70}) {
    for (const bool withMask : {false, true}) {
      checkCase<TypeParam, float>(512, 70, firstRow, withMask);
    }
  }
}

// No padding: an overrun lands in the next row, or past the last row into the
// guard row.
TYPED_TEST(TiledTransposeTest, tightStride) {
  for (const int64_t rows : {8, 129, 257}) {
    for (const int64_t cols : {8, 63, 65, 129}) {
      checkCase<TypeParam, float>(
          rows, cols, /*firstRow=*/0, /*withMask=*/true, {.padding = 0});
    }
  }
}

// A slice written into the middle of a larger buffer that is off vector
// alignment, as by a caller filling a batch slice by slice: the rows around it
// keep the sentinel.
TYPED_TEST(TiledTransposeTest, intoLargerMisalignedBuffer) {
  for (const int64_t padding : {0, 3}) {
    for (const int64_t shift : {1, 3}) {
      const Layout layout{.padding = padding, .rowsBefore = 5, .shift = shift};
      checkCase<TypeParam, float>(
          129, 65, /*firstRow=*/17, /*withMask=*/true, layout);
      checkCase<TypeParam, int32_t>(
          257, 129, /*firstRow=*/0, /*withMask=*/true, layout);
      checkCase<TypeParam, double>(
          129, 65, /*firstRow=*/17, /*withMask=*/true, layout);
    }
  }
}

// Columns sliced from one buffer, back to back and off vector alignment, as
// when the sources are views into one allocation.
TYPED_TEST(TiledTransposeTest, sourcesSlicedFromOneBuffer) {
  for (const int64_t rows : {129, 257}) {
    for (const int64_t cols : {65, 129}) {
      checkCase<TypeParam, float>(
          rows, cols, /*firstRow=*/5, /*withMask=*/true, {}, true);
    }
  }
}

// Indexed columns, every other one, mixed with direct ones in each tile:
// gathered through their indices with every null shape, slices starting
// mid-input, and sources sliced from one buffer. A null row's index is out of
// range, so reading it fails.
TYPED_TEST(TiledTransposeTest, indexedColumns) {
  for (const int64_t rows : {1, 17, 128, 257}) {
    for (const int64_t cols : {1, 15, 65, 129}) {
      for (const bool withMask : {false, true}) {
        checkCase<TypeParam, float>(
            rows, cols, /*firstRow=*/0, withMask, {}, false, true);
      }
      checkCase<TypeParam, int32_t>(
          rows, cols, /*firstRow=*/37, /*withMask=*/true, {}, true, true);
      checkCase<TypeParam, double>(
          rows, cols, /*firstRow=*/0, /*withMask=*/true, {}, false, true);
      checkCase<TypeParam, int64_t>(
          rows, cols, /*firstRow=*/70, /*withMask=*/false, {}, true, true);
    }
  }
}

// Nothing to write: no element of the buffer changes.
TYPED_TEST(TiledTransposeTest, zeroRowsOrColumns) {
  checkCase<TypeParam, float>(0, 65, /*firstRow=*/0, /*withMask=*/true);
  checkCase<TypeParam, float>(129, 0, /*firstRow=*/0, /*withMask=*/true);
}

// Random shapes, null shapes and densities, slices and layouts, beyond the
// fixed cases above. Seeded, so a failure reproduces.
TYPED_TEST(TiledTransposeTest, randomized) {
  std::mt19937 rng(20261104);
  const auto uniform = [&](int64_t lo, int64_t hi) {
    return std::uniform_int_distribution<int64_t>(lo, hi)(rng);
  };
  for (int i = 0; i < 100; ++i) {
    // The case: its shape, its slice, its output layout, and each column's
    // null shape, any fixed one or a random density.
    const int64_t numRows = uniform(0, 400);
    const int64_t numCols = uniform(1, 160);
    const int64_t firstRow = uniform(0, 200);
    const bool withMask = uniform(0, 1) == 1;
    const bool sliced = uniform(0, 1) == 1;
    const bool indexed = uniform(0, 1) == 1;
    const Layout layout{
        .padding = uniform(0, 5),
        .rowsBefore = uniform(0, 3),
        .shift = uniform(0, 3)};
    std::vector<Nulls> shapes;
    for (int64_t c = 0; c < numCols; ++c) {
      const auto shape = uniform(0, kNumFixedShapes);
      shapes.push_back(
          shape == kNumFixedShapes ? Nulls::kRandom : kNullCycle[shape]);
    }

    // Cycle through the tileable types.
    const auto check = [&](auto sample) {
      using T = decltype(sample);
      const auto sources =
          makeSources<T>(shapes, firstRow + numRows, sliced, rng, indexed);
      checkTranspose<TypeParam, T>(
          *sources, numRows, firstRow, withMask, layout);
    };
    switch (i % 4) {
      case 0:
        check(float{});
        break;
      case 1:
        check(int32_t{});
        break;
      case 2:
        check(double{});
        break;
      default:
        check(int64_t{});
    }
  }
}

// The scratch is per thread: threads transposing at the same time must not see
// each other's tiles.
TYPED_TEST(TiledTransposeTest, concurrentCallsUseSeparateScratch) {
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([t] {
      for (int i = 0; i < 5; ++i) {
        checkCase<TypeParam, float>(
            257, 129 + t, /*firstRow=*/3 * t, /*withMask=*/true);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

// The mask goes through its own 16x16 blocks, but its bytes are only 0 or 1,
// and the fixed null shapes repeat along a column and across columns, so a byte
// moved within a block would often land on an equal one. Every column here
// draws its own null density, so neighbouring mask bytes differ.
TYPED_TEST(TiledTransposeTest, randomMaskAcrossBlockEdges) {
  std::mt19937 rng(20261107);
  for (const int64_t rows : {15, 16, 17, 31, 32, 33, 129, 257}) {
    for (const int64_t cols : {15, 16, 17, 31, 32, 33, 65, 129}) {
      const auto sources = makeSources<float>(
          std::vector<Nulls>(cols, Nulls::kRandom), rows, false, rng);
      checkTranspose<TypeParam, float>(
          *sources, rows, /*firstRow=*/0, /*withMask=*/true, {});
    }
  }
}

// Each block transpose the strategy provides, alone, for every element width:
// the tile tests reach a block only through whole tiles.
TYPED_TEST(TiledTransposeTest, eachBlockAlone) {
  checkOneBlock<TypeParam, float>();
  checkOneBlock<TypeParam, int32_t>();
  checkOneBlock<TypeParam, uint8_t>();
  checkOneBlock<TypeParam, int16_t>();
  checkOneBlock<TypeParam, int64_t>();
  checkOneBlock<TypeParam, double>();
}

// The entry point takes the fastest strategy the target compiles in.
TEST(TiledTransposeGateTest, bestTile) {
#if A11_TILE_AVX2
  EXPECT_TRUE((std::is_same_v<BestTile, Avx2Tile>));
#else
  EXPECT_TRUE((std::is_same_v<BestTile, ScalarTile>));
#endif
}

// The block each strategy transposes, by element width. Output is right with
// any block, so only this catches a width losing its block -- the mask falling
// back to an element at a time.
TEST(TiledTransposeGateTest, blockSizes) {
#if A11_TILE_AVX2
  EXPECT_EQ(Avx2Tile::kBlock<uint8_t>, 16);
  EXPECT_EQ(Avx2Tile::kBlock<float>, 8);
  EXPECT_EQ(Avx2Tile::kBlock<int32_t>, 8);
  EXPECT_EQ(Avx2Tile::kBlock<int16_t>, 1);
  EXPECT_EQ(Avx2Tile::kBlock<int64_t>, 4);
  EXPECT_EQ(Avx2Tile::kBlock<double>, 4);
#endif
  EXPECT_EQ(ScalarTile::kBlock<uint8_t>, 1);
  EXPECT_EQ(ScalarTile::kBlock<float>, 1);
}

// Tiled only where a vector strategy exists, and for 4- and 8-byte elements.
TEST(TiledTransposeGateTest, tileableType) {
  EXPECT_EQ(tileableType<float>(), A11_TILE_AVX2 == 1);
  EXPECT_EQ(tileableType<int32_t>(), A11_TILE_AVX2 == 1);
  EXPECT_EQ(tileableType<double>(), A11_TILE_AVX2 == 1);
  EXPECT_EQ(tileableType<int64_t>(), A11_TILE_AVX2 == 1);
  EXPECT_FALSE(tileableType<bool>());
  EXPECT_FALSE(tileableType<int16_t>());
}

TEST(TiledTransposeGateTest, tileableShape) {
  EXPECT_TRUE(tileableShape(true, kMinTileCols));
  EXPECT_FALSE(tileableShape(true, kMinTileCols - 1));
  EXPECT_FALSE(tileableShape(false, kMinTileCols));
  EXPECT_TRUE(tileableShape(true, 3995));
}

// A call of kTileRows or more keeps the 128 x 64 tile; a shorter one trades
// rows for columns, both multiples of kTileAlign, inside the same budget.
TEST(TiledTransposeGateTest, tileShape) {
  const auto expectShape = [](TileShape shape, int64_t rows, int64_t cols) {
    EXPECT_EQ(shape.rows, rows);
    EXPECT_EQ(shape.cols, cols);
  };
  expectShape(tileShape<float>(4096), 128, 64);
  expectShape(tileShape<float>(128), 128, 64);
  expectShape(tileShape<float>(127), 128, 64);
  expectShape(tileShape<float>(100), 112, 64);
  expectShape(tileShape<float>(48), 48, 160);
  expectShape(tileShape<float>(17), 32, 256);
  expectShape(tileShape<float>(16), 16, 512);
  expectShape(tileShape<float>(1), 16, 512);
  expectShape(tileShape<int64_t>(4096), 128, 32);

  // Every shape fits the scratch, values and mask.
  for (int64_t rows = 1; rows <= 300; ++rows) {
    const auto shape = tileShape<float>(rows);
    EXPECT_LE(shape.rows * shape.cols * 4, kTileBytes);
    EXPECT_LE(shape.rows * shape.cols, kTileBytes / 4);
    EXPECT_EQ(shape.cols % kTileAlign, 0);
  }
}
