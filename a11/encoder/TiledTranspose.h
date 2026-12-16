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

// A tiled column-to-row transpose between raw buffers. It reads its input as
// SourceViews -- a values buffer, an optional null bitmap and optional indices
// per column -- and writes plain output buffers, so it depends on :source_view
// and nothing else.
//
// ---- The algorithm ----------------------------------------------------------
//
// The input is column-major: one buffer per column, each a contiguous run of
// that column's rows. The output is row-major: each row's columns side by
// side, `stride` elements per row. Copying one column at a time lands
// consecutive stores `stride` apart -- a different cache line, often a
// different page, for every element once there are many columns. With xrc for
// row r of column c:
//
//   input, one SourceView per column      output, row-major
//   column 0:  x00 x10 x20 x30 ...        row 0:  x00 x01 x02 ...
//   column 1:  x01 x11 x21 x31 ...   ->   row 1:  x10 x11 x12 ...
//   column 2:  x02 x12 x22 x32 ...        row 2:  x20 x21 x22 ...
//
// transposeRunsTiled() instead works one tile at a time -- 128 rows x 64
// columns of 4-byte elements, or fewer rows and more columns for a shorter call
// -- in two steps:
//
// 1. Stage: copy each column's slice of the tile into its own contiguous slot
//    of a small scratch buffer, resolving nulls and indices on the way -- a
//    memcpy for a clean column, a memset for an entirely null one, a memcpy
//    plus a patch of the null rows for a sparse one, a gather for an indexed
//    one. Reads are sequential, except an indexed column's values, and the
//    tile stays in L1:
//
//      scratch:  [ column c, rows r..r+127 ][ column c+1, rows r..r+127 ] ...
//
// 2. Write out: transpose the staged tile in square blocks, each transposed in
//    registers by the target's strategy. With AVX2, eight registers are loaded
//    with eight rows of eight columns, one column per register, transposed by
//    transpose8x8(), and stored as eight rows of eight columns:
//
//      load                                store
//      v0 = column c,   rows r..r+7   ->   row r,   columns c..c+7
//      ...
//      v7 = column c+7, rows r..r+7   ->   row r+7, columns c..c+7
//
//    Rows and columns past the last whole block are copied one element at a
//    time, and so is the whole tile with the scalar strategy, which has no
//    blocks. The blocks land in a small buffer, a band of rows at a time, and
//    each band row is then written to the output in whole cache lines with
//    non-temporal stores, which skip reading a line before overwriting it.
//
// An optional mask -- one byte per element, 1 for a value and 0 for a null --
// goes through the same two steps, staged as 0/1 bytes. Every position of the
// requested rows is written, value and mask, so a caller filling a larger
// buffer slice by slice needs no pre-zeroing.
//
// The sections below follow that order: the strategies, the tile and its
// scratch, staging, the write-out, prefetching, the executor that drives them
// and its entry points, and the gate callers test before taking this path.
// Only the strategies differ by target; the AVX2 one is in
// TiledTransposeAvx2.h.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

#include "a11/encoder/SourceView.h"
#include "a11/encoder/TiledTransposeAvx2.h"

namespace facebook::a11::detail {

// ---- The strategies ---------------------------------------------------------
//
// What differs by target is only how a square block of the staged tile is
// transposed in registers, and that depends only on the element's width:
// values and mask are both columns of elements, the mask's one byte wide. A
// strategy names the edge of the block it transposes for each element type,
// kBlock<TElement>, 1 where it has none, and provides transposeBlock() for the
// widths it blocks; the write-out loops over the blocks and copies what is
// left past the last whole one. With blocks of 1 everywhere, the scalar
// strategy needs no block functions: that copy is the whole tile.
//
// A strategy also writes the output: storeLine() stores one aligned 64-byte
// line, with non-temporal stores where the target has them, and fenceStores()
// orders those stores before the call returns. The scalar strategy copies the
// line and needs no fence.
struct ScalarTile {
  template <typename TElement>
  static constexpr int64_t kBlock = 1;

  static void storeLine(uint8_t* dst, const uint8_t* src) {
    std::copy_n(src, 64, dst);
  }

  static void fenceStores() {}
};

// The fastest strategy compiled into this target, which transposeRunsTiled()
// uses.
#if A11_TILE_AVX2
using BestTile = Avx2Tile;
#else
using BestTile = ScalarTile;
#endif

// ---- The tile and its scratch -----------------------------------------------
//
// A tile fills kTileBytes, 32 KB, sized to L1d -- a microbenchmark sweep of
// the tile size peaked there and fell off either side. Its shape follows the
// call: the call's rows, rounded up to a multiple of kTileAlign and capped at
// kTileRows, by as many columns as then fit, rounded down to a multiple of
// kTileAlign. A call of 128 rows or more gets 128 x 64 tiles of 4-byte
// elements, the shape the sweep picked; a shorter one trades rows for columns
// rather than leave the scratch part empty, so 16 rows get 512 columns, and
// each output row's slice of a tile stays 256 B or more. Multiples of 16 keep
// every strategy's blocks, at most 16 wide, whole inside a full tile.
constexpr int64_t kTileBytes = 32 * 1024;
constexpr int64_t kTileRows = 128;
constexpr int64_t kTileAlign = 16;

struct TileShape {
  int64_t rows;
  int64_t cols;
};

template <typename T>
constexpr TileShape tileShape(int64_t numRows) {
  const auto rows = std::clamp<int64_t>(
      (numRows + kTileAlign - 1) / kTileAlign * kTileAlign,
      kTileAlign,
      kTileRows);
  const auto elements = kTileBytes / static_cast<int64_t>(sizeof(T));
  return {rows, elements / rows / kTileAlign * kTileAlign};
}

// The most columns a tile has: 4-byte elements, the narrowest tiled, at the
// fewest rows.
constexpr int64_t kMaxTileCols = kTileBytes / 4 / kTileAlign;

// The output is written a cache line at a time; see the write-out below.
constexpr int64_t kLineBytes = 64;

// One output row's partial last line, held between the row's column tiles:
// `size` bytes from the line boundary at `line`.
struct LineCarry {
  alignas(kLineBytes) uint8_t bytes[kLineBytes]{};
  uint8_t* line = nullptr;
  int64_t size = 0;
};

// The scratch holds a staged tile column-major: the tile's column cc occupies
// the tile's rows from cc * rows, and its mask the same, one byte per element,
// sized for the most elements a tile holds -- 4-byte ones. Beside it are the
// write-out's band buffer, which holds one band of transposed rows, and the
// carried lines of each row of a tile, for its values and for its mask. It is
// thread-local, so a call does not allocate.
struct TileScratch {
  alignas(64) char data[kTileBytes]{};
  alignas(64) uint8_t mask[kTileBytes / 4]{};
  alignas(64) char band[16 * 1024]{};
  LineCarry carries[2][kTileRows];
};

inline TileScratch& tileScratch() {
  /* library-local */ static thread_local TileScratch scratch;
  return scratch;
}

// Whether T may be tiled: 4- and 8-byte elements, the widths with a measured
// block for values. The scratch itself fits any element of 4 bytes or more.
template <typename T>
constexpr bool tileableElement() {
  return (sizeof(T) == 4 || sizeof(T) == 8) && std::is_trivially_copyable_v<T>;
}

// ---- Staging: one column's slice into its scratch slot ----------------------
//
// Copies rows [firstRow, firstRow + rows) of `source` -- absolute positions, so
// a slice can start anywhere in its input -- into one contiguous run of the
// scratch, and its mask as 0/1 bytes, with the cheapest copy for the column's
// shape:
//
//   entirely null:  zero the values and the mask, reading nothing
//   direct:         memcpy the values, then patch the nulls
//   indexed:        gather the values through the indices, then patch the
//                   nulls
//
// Patching sets the mask to 1, then zeroes the value and mask byte of each
// null row, at a cost that tracks the null count.

// Patches the nulls of a staged column whose values are already in `dst`.
//
// Two lambdas rather than one testing `maskDst`, matching copyRunContiguous:
// the test is loop-invariant, and leaving it in the body is not free here.
// forEachNull turns an all-null WORD into a counted 64-iteration loop
// precisely so the compiler can vectorise the callback, and a branch inside
// it stops that -- which is the heavily-null case, so it is the one that can
// least afford it.
template <typename T>
inline void patchStagedNulls(
    const SourceView<T>& source,
    T* dst,
    uint8_t* maskDst,
    int64_t firstRow,
    int64_t rows) {
  // Every row present until patched.
  if (maskDst) {
    std::memset(maskDst, 1, static_cast<size_t>(rows));
  }
  if (!source.hasNullBitmap()) {
    return;
  }

  // Just the null rows: whole null-free words are skipped.
  const auto begin = static_cast<int32_t>(firstRow);
  const auto end = static_cast<int32_t>(firstRow + rows);
  if (maskDst) {
    forEachNull(source, begin, end, [&](int32_t position) {
      const auto i = position - firstRow;
      dst[i] = T{0};
      maskDst[i] = 0;
    });
  } else {
    forEachNull(source, begin, end, [&](int32_t position) {
      dst[position - firstRow] = T{0};
    });
  }
}

// A direct column: row r's value is values[r].
template <typename T>
inline void stageDirectColumn(
    const SourceView<T>& source,
    T* dst,
    uint8_t* maskDst,
    int64_t firstRow,
    int64_t rows) {
  // The values, read in place.
  std::memcpy(
      dst, source.values() + firstRow, static_cast<size_t>(rows) * sizeof(T));

  // The nulls.
  patchStagedNulls<T>(source, dst, maskDst, firstRow, rows);
}

// An indexed column: row r's value is values[indices[r]]. A null row's index
// may be out of range for the values, so it is never read: the gather tests
// each row's null bit first, wherever the column has nulls.
template <typename T>
inline void stageIndexedColumn(
    const SourceView<T>& source,
    T* dst,
    uint8_t* maskDst,
    int64_t firstRow,
    int64_t rows) {
  // The values, read through the indices.
  const auto* values = source.values();
  const auto* indices = source.indices + firstRow;
  if (!source.hasNullBitmap()) {
    for (int64_t i = 0; i < rows; ++i) {
      dst[i] = values[indices[i]];
    }
  } else {
    for (int64_t i = 0; i < rows; ++i) {
      const auto position = static_cast<int32_t>(firstRow + i);
      dst[i] =
          isNullInBitmap(source.nulls, position) ? T{0} : values[indices[i]];
    }
  }

  // The nulls.
  patchStagedNulls<T>(source, dst, maskDst, firstRow, rows);
}

template <typename T>
inline void stageTileColumn(
    const SourceView<T>& source,
    T* dst,
    uint8_t* maskDst,
    int64_t firstRow,
    int64_t rows) {
  // Entirely null: nothing to read.
  if (source.isAllNull()) {
    std::fill_n(dst, rows, T{});
    if (maskDst) {
      std::memset(maskDst, 0, static_cast<size_t>(rows));
    }
    return;
  }

  // Otherwise read directly or through the indices.
  if (source.indices == nullptr) {
    stageDirectColumn<T>(source, dst, maskDst, firstRow, rows);
  } else {
    stageIndexedColumn<T>(source, dst, maskDst, firstRow, rows);
  }
}

// ---- Write-out: the staged tile into the output rows ------------------------
//
// transposeTile() walks a staged [rows x cols] tile, its columns `stagedStride`
// elements apart, in square blocks of the strategy's size for the element,
// kBlock<TElement>, a block's rows at a time and, within them, left to right.
// A block is read from the staged columns c onward, rows r onward, and written
// to rows r onward, columns c onward, of `out`, rows `stride` elements apart,
// by the strategy's transposeBlock(). Rows and columns past the last whole
// block are copied one element at a time, so nothing past `cols` is written.
template <typename TStrategy, typename TElement>
inline void transposeTile(
    const TElement* staged,
    int64_t stagedStride,
    TElement* out,
    int64_t stride,
    int64_t rows,
    int64_t cols) {
  // Whole blocks, then the columns past the last one in the same rows. The
  // column bound is tested per block rather than precomputed: a precomputed
  // one let the compiler version this loop, and the larger kernel measured
  // 5-7% slower.
  constexpr int64_t kBlock = TStrategy::template kBlock<TElement>;
  int64_t r = 0;
  if constexpr (kBlock > 1) {
    for (; r + kBlock <= rows; r += kBlock) {
      int64_t c = 0;
      for (; c + kBlock <= cols; c += kBlock) {
        const auto* src = staged + c * stagedStride + r;
        auto* dst = out + r * stride + c;
        TStrategy::transposeBlock(src, stagedStride, dst, stride);
      }
      for (; c < cols; ++c) {
        for (int64_t i = 0; i < kBlock; ++i) {
          out[(r + i) * stride + c] = staged[c * stagedStride + r + i];
        }
      }
    }
  }

  // The rows past the last whole block: every row without blocks.
  for (; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      out[r * stride + c] = staged[c * stagedStride + r];
    }
  }
}

// The output is written once and not read back, so an ordinary store to it
// pays for a line it never uses: a store to a line not in cache first reads
// the line in. That read is a third of the memory traffic when many writers
// share the memory bus, and even alone the stores queue up behind it. So the
// tile is not stored straight into the output: transposeTile() fills a band of
// rows in the scratch, and writeRow() copies each band row out, whole aligned
// lines through the strategy's storeLine(), which skips the read where the
// target can.
//
// A row's slice of a tile rarely starts or ends on a line boundary. The bytes
// before the row's first boundary share a line with output this call does not
// write, and take ordinary stores. The slice's partial last line is carried
// until the row's next column tile completes it, so it too goes out whole; the
// row's last tile writes its partial line as it is.
template <typename TStrategy>
inline void writeRow(
    uint8_t* dst,
    const uint8_t* src,
    int64_t size,
    LineCarry& carry,
    bool rowContinues) {
  // Complete the line the row's previous tile left in the carry.
  if (carry.size > 0) {
    const auto take = std::min(kLineBytes - carry.size, size);
    std::memcpy(carry.bytes + carry.size, src, take);
    carry.size += take;
    dst += take;
    src += take;
    size -= take;
    if (carry.size < kLineBytes && rowContinues) {
      return;
    }
    if (carry.size == kLineBytes) {
      TStrategy::storeLine(carry.line, carry.bytes);
    } else {
      std::memcpy(carry.line, carry.bytes, carry.size);
    }
    carry.size = 0;
  }

  // Up to the row's first line boundary: ordinary stores.
  const auto offset =
      static_cast<int64_t>(reinterpret_cast<uintptr_t>(dst) % kLineBytes);
  if (offset != 0) {
    const auto head = std::min(kLineBytes - offset, size);
    std::memcpy(dst, src, head);
    dst += head;
    src += head;
    size -= head;
  }

  // Whole lines.
  for (; size >= kLineBytes; size -= kLineBytes) {
    TStrategy::storeLine(dst, src);
    dst += kLineBytes;
    src += kLineBytes;
  }

  // The partial last line: carried while the row continues, else written.
  if (size > 0) {
    if (rowContinues) {
      std::memcpy(carry.bytes, src, size);
      carry.line = dst;
      carry.size = size;
    } else {
      std::memcpy(dst, src, size);
    }
  }
}

// Writes a staged [rows x cols] tile of TElement to `out`, rows `stride`
// elements apart: each band of kBlock<TElement> rows is transposed into the
// band buffer, its rows a whole number of lines apart, and each band row is
// written out by writeRow() with its own carry.
template <typename TStrategy, typename TElement>
inline void writeTile(
    const TElement* staged,
    int64_t stagedStride,
    TElement* out,
    int64_t stride,
    int64_t rows,
    int64_t cols,
    char* band,
    LineCarry* carries,
    bool rowsContinue) {
  // Band rows are a whole number of lines apart. A tile has at most
  // kMaxTileCols columns -- the mask shares its values' -- so the widest band,
  // rows rounded up to whole lines, has to fit the buffer.
  constexpr int64_t kBand = TStrategy::template kBlock<TElement>;
  constexpr auto lineRounded = [](int64_t bytes) {
    return (bytes + kLineBytes - 1) / kLineBytes * kLineBytes;
  };
  static_assert(
      kBand * lineRounded(kMaxTileCols * sizeof(TElement)) <=
          static_cast<int64_t>(sizeof(TileScratch::band)),
      "a band of the widest tile fits the band buffer");
  const auto rowBytes = cols * static_cast<int64_t>(sizeof(TElement));
  const auto bandStride =
      lineRounded(rowBytes) / static_cast<int64_t>(sizeof(TElement));
  auto* buffer = reinterpret_cast<TElement*>(band);
  for (int64_t r = 0; r < rows; r += kBand) {
    const auto bandRows = std::min(kBand, rows - r);
    transposeTile<TStrategy>(
        staged + r, stagedStride, buffer, bandStride, bandRows, cols);
    for (int64_t i = 0; i < bandRows; ++i) {
      writeRow<TStrategy>(
          reinterpret_cast<uint8_t*>(out + (r + i) * stride),
          reinterpret_cast<const uint8_t*>(buffer + i * bandStride),
          rowBytes,
          carries[r + i],
          rowsContinue);
    }
  }
}

// Writes the staged tile at output row r0, column c0: its values, then its
// mask from the staged bytes, which are already 0 or 1 and so valid bools.
// `rowsContinue` says another column tile follows in the same rows.
template <typename TStrategy, typename T>
inline void writeTileOut(
    TileScratch& scratch,
    int64_t stagedStride,
    T* data,
    bool* mask,
    int64_t stride,
    int64_t r0,
    int64_t c0,
    int64_t rows,
    int64_t cols,
    bool rowsContinue) {
  // The values.
  writeTile<TStrategy>(
      reinterpret_cast<const T*>(scratch.data),
      stagedStride,
      data + r0 * stride + c0,
      stride,
      rows,
      cols,
      scratch.band,
      scratch.carries[0],
      rowsContinue);

  // The mask, if any.
  if (mask == nullptr) {
    return;
  }
  writeTile<TStrategy>(
      scratch.mask,
      stagedStride,
      reinterpret_cast<uint8_t*>(mask) + r0 * stride + c0,
      stride,
      rows,
      cols,
      scratch.band,
      scratch.carries[1],
      rowsContinue);
}

// ---- Prefetching the next columns -------------------------------------------
//
// A column's slice of a tile is at most 128 rows, 512 B of 4-byte elements --
// too short for the hardware streamer to ramp up before staging moves on to
// the next column, so most of it would be demand misses. While staging one
// column, the executor therefore prefetches the slice -- an indexed column's
// indices, since its values are only known once they are read -- and null
// bitmap words of the column kPrefetchFeatures ahead. On production data any
// distance from 2 to 16 measured the same; 8 sits in the middle. Into L2 rather
// than L1: eight columns of eight lines each would otherwise compete for the
// core's few outstanding L1 misses. An entirely null column is staged by memset
// and reads nothing, so it is skipped.
constexpr int64_t kPrefetchFeatures = 8;

template <typename T>
inline void prefetchTileColumn(
    const SourceView<T>& source,
    int64_t firstRow,
    int64_t rows) {
  // An all-null column is staged by memset and reads nothing.
  if (source.isAllNull()) {
    return;
  }

  // Every line of the slice staging reads in order, from the line holding its
  // first byte: the indices of an indexed column, else its values.
  const auto lines = [&](const auto* slice) {
    const auto first = reinterpret_cast<uintptr_t>(slice + firstRow);
    const auto end = reinterpret_cast<uintptr_t>(slice + firstRow + rows);
    for (auto line = first & ~uintptr_t{63}; line < end; line += 64) {
      __builtin_prefetch(reinterpret_cast<const void*>(line), 0, 2);
    }
  };
  if (source.indices != nullptr) {
    lines(source.indices);
  } else {
    lines(source.values());
  }

  // The bitmap words the null patch walks: at most two lines.
  if (source.hasNullBitmap()) {
    __builtin_prefetch(source.nulls + firstRow / 64, 0, 2);
    __builtin_prefetch(source.nulls + (firstRow + rows - 1) / 64, 0, 2);
  }
}

// ---- The executor -----------------------------------------------------------
//
// Writes every position of [inputOffset, inputOffset + numRows) x [0, numCols)
// of the row-major output, from one view per output column in `sources`, in
// tiles of the call's shape, tileShape(). Row tiles are the outer loop and each
// tile's columns the inner one: every column of a row tile is staged, a tile of
// columns at a time, and each staged tile is written out before the next is
// staged. Staging a column prefetches the one kPrefetchFeatures ahead in
// staging order, which past a row tile's last column is the next row tile's
// first. The output's lines are complete when the last column tile of their
// rows is written, and the strategy's fence orders them before the call
// returns.
//
// transposeRunsWith() takes the strategy, so tests can run every one compiled
// into the target; transposeRunsTiled() runs the target's best. Callers reach
// it through BufferPopulate.h's transposeRuns(), which tiles only where tiling
// pays.
template <typename TStrategy, typename T>
void transposeRunsWith(
    std::span<const SourceView<T>> sources,
    T* data,
    bool* mask,
    int64_t stride,
    int64_t inputOffset,
    int64_t numRows) {
  static_assert(tileableElement<T>(), "a 4- or 8-byte element");
  auto& scratch = tileScratch();
  auto* sub = reinterpret_cast<T*>(scratch.data);
  auto* msub = scratch.mask;
  const auto numCols = static_cast<int64_t>(sources.size());
  const auto tile = tileShape<T>(numRows);

  for (int64_t r0 = 0; r0 < numRows; r0 += tile.rows) {
    const auto rows = std::min<int64_t>(tile.rows, numRows - r0);
    for (int64_t c0 = 0; c0 < numCols; c0 += tile.cols) {
      const auto cols = std::min<int64_t>(tile.cols, numCols - c0);
      for (int64_t cc = 0; cc < cols; ++cc) {
        // Prefetch the column kPrefetchFeatures ahead in staging order:
        // columns run 0..numCols-1 per row tile, so past the last one it is
        // the next row tile's.
        auto aheadCol = c0 + cc + kPrefetchFeatures;
        auto aheadRow = r0;
        if (aheadCol >= numCols) {
          aheadCol -= numCols;
          aheadRow += tile.rows;
        }
        if (aheadRow < numRows && aheadCol < numCols) {
          prefetchTileColumn<T>(
              sources[aheadCol],
              inputOffset + aheadRow,
              std::min<int64_t>(tile.rows, numRows - aheadRow));
        }

        stageTileColumn<T>(
            sources[c0 + cc],
            sub + cc * tile.rows,
            mask ? msub + cc * tile.rows : nullptr,
            inputOffset + r0,
            rows);
      }
      writeTileOut<TStrategy, T>(
          scratch,
          tile.rows,
          data,
          mask,
          stride,
          r0,
          c0,
          rows,
          cols,
          /*rowsContinue=*/c0 + cols < numCols);
    }
  }
  TStrategy::fenceStores();
}

template <typename T>
void transposeRunsTiled(
    std::span<const SourceView<T>> sources,
    T* data,
    bool* mask,
    int64_t stride,
    int64_t inputOffset,
    int64_t numRows) {
  transposeRunsWith<BestTile, T>(
      sources, data, mask, stride, inputOffset, numRows);
}

// ---- The gate ---------------------------------------------------------------
//
// Callers take the tiled path only when both checks pass, and otherwise copy
// column by column: tileableType() at compile time, tileableShape() at run
// time.

/// Whether callers should tile T on this target. Stated positively: anything
/// not recognised here falls back to the caller's column-by-column copy, so a
/// new type lands on the correct-but-slower path rather than a wrong one.
///
/// On only where the best strategy has a block for T's width. Without one --
/// everywhere, with the scalar strategy -- the write-out copies the tile an
/// element at a time, which may well still beat a column-by-column copy on the
/// blocking alone, but that is a guess, and nothing benchmarks it. Falling back
/// keeps an unmeasured width or target on the measured kernel.
///
/// Split from tileableShape() because callers test it with `if constexpr`, so
/// the tiled path is only compiled for an element type that fits the tile.
template <typename T>
constexpr bool tileableType() {
  return BestTile::template kBlock<T> > 1 && tileableElement<T>();
}

/// Whether a row-major call's shape suits tiling, given a type tileableType()
/// already accepted. Column-major needs no transpose: its columns are already
/// contiguous, and it has a bulk-copy path of its own.
///
/// `rowContiguous` says output row i reads position i of every source, with no
/// row skipped: the staging copy reads each source at those positions
/// directly, with no gather.
///
/// The column floor is not optional. An earlier tiled kernel in this codebase
/// was 1.4-2x SLOWER than a column-by-column copy at very small column counts,
/// because its gate had no minimum and nothing benchmarked the small end.
///
/// There is no row floor: the tile takes the call's shape, and a short call
/// still wins. A microbenchmark encoding a short batch on its own favours the
/// column-by-column copy below 64 rows, but only because its whole output then
/// fits in L2; a caller encoding slices of a larger buffer writes them into
/// cold memory, and there tiling won at every slice size measured, down to
/// slices of 1 to 16 rows.
///
/// The floor sits where tiling starts to win: against the column-by-column
/// copy on cold buffers, tiling is 0.45-0.9x at 6-20 columns, even at 30, and
/// 1.2-1.5x from 40, on one core or twenty, with or without a mask.
constexpr int64_t kMinTileCols = 32;

constexpr bool tileableShape(bool rowContiguous, int64_t numOutputCols) {
  return rowContiguous && numOutputCols >= kMinTileCols;
}

} // namespace facebook::a11::detail
