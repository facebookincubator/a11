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

// The AVX2 strategy for the tiled transpose in TiledTranspose.h: the
// in-register block transposes its write-out uses, 8x8 for 4-byte values, 4x4
// for 8-byte ones and 16x16 for the mask's bytes, and its non-temporal line
// stores. Everything else -- staging,
// the edges, the executor -- is shared by every strategy and lives there.

#pragma once

#include <cstddef>
#include <cstdint>

// <immintrin.h> hard-errors on any non-x86 target, and a11 is built for
// aarch64 too, so the header and every use of __m256 are compiled out wherever
// AVX2 is not enabled, rather than merely left uncalled: transpose8x8 is a
// plain function, and __m256 does not depend on a template parameter, so both
// are parsed even when nothing calls them.
#if defined(__AVX2__)
#define A11_TILE_AVX2 1
#include <immintrin.h>
#else
#define A11_TILE_AVX2 0
#endif

namespace facebook::a11::detail {

#if A11_TILE_AVX2

// ---- transpose8x8: an 8x8 float transpose in registers ----------------------
//
// On entry r[j] holds row j of an 8x8 block of floats, on exit r[i] holds
// column i. The write-out loads r[j] with eight consecutive rows of staged
// column j, so on exit r[i] is one output row across eight columns, ready for
// one contiguous store.
//
// Naming the input rows a..h, element k of row a is ak:
//
//   r0 = a0 a1 a2 a3 | a4 a5 a6 a7        r0 = a0 b0 c0 d0 | e0 f0 g0 h0
//   r1 = b0 b1 b2 b3 | b4 b5 b6 b7   ->   r1 = a1 b1 c1 d1 | e1 f1 g1 h1
//   ...                                   ...
//   r7 = h0 h1 h2 h3 | h4 h5 h6 h7        r7 = a7 b7 c7 d7 | e7 f7 g7 h7
//
// The `|` matters: a 256-bit register is two 128-bit lanes, and the unpack and
// shuffle instructions only move data within a lane. So the first two steps
// transpose 4x4 blocks inside each lane, and only the last step moves halves
// across lanes. That is 24 instructions for 64 floats; on Intel cores they all
// issue on the one shuffle port, so they cost about 24 cycles. Each step is
// spelled out at its block in the function.
inline void transpose8x8(__m256* r) {
  // Interleave pairs of rows. Per lane, unpacklo takes the lane's first two
  // elements of each input alternately and unpackhi its last two:
  //   t0 = unpacklo(a, b) = a0 b0 a1 b1 | a4 b4 a5 b5
  //   t1 = unpackhi(a, b) = a2 b2 a3 b3 | a6 b6 a7 b7
  // and likewise t2/t3 from c and d, t4/t5 from e and f, t6/t7 from g and h.
  __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]);
  __m256 t1 = _mm256_unpackhi_ps(r[0], r[1]);
  __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]);
  __m256 t3 = _mm256_unpackhi_ps(r[2], r[3]);
  __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]);
  __m256 t5 = _mm256_unpackhi_ps(r[4], r[5]);
  __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]);
  __m256 t7 = _mm256_unpackhi_ps(r[6], r[7]);

  // Combine interleaved pairs into four-row columns. Per lane, shuffle takes
  // two elements of its first input, then two of its second, as chosen by the
  // immediate: _MM_SHUFFLE(1, 0, 1, 0) picks each one's elements 0 and 1,
  // _MM_SHUFFLE(3, 2, 3, 2) its elements 2 and 3:
  //   s0 = shuffle(t0, t2, 1,0,1,0) = a0 b0 c0 d0 | a4 b4 c4 d4
  //   s1 = shuffle(t0, t2, 3,2,3,2) = a1 b1 c1 d1 | a5 b5 c5 d5
  //   s2 = shuffle(t1, t3, 1,0,1,0) = a2 b2 c2 d2 | a6 b6 c6 d6
  //   s3 = shuffle(t1, t3, 3,2,3,2) = a3 b3 c3 d3 | a7 b7 c7 d7
  // and s4..s7 the same for rows e..h. Each lane now holds the top or bottom
  // half of one output column: s0's low lane is column 0, its high lane
  // column 4.
  __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

  // Join the halves across lanes. permute2f128 builds its result from one
  // 128-bit lane of each input: 0x20 takes both low lanes, 0x31 both high:
  //   r0 = permute2f128(s0, s4, 0x20) = a0 b0 c0 d0 | e0 f0 g0 h0
  //   r4 = permute2f128(s0, s4, 0x31) = a4 b4 c4 d4 | e4 f4 g4 h4
  // and likewise columns 1..3 and 5..7 from s1..s3 with s5..s7.
  r[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
  r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
  r[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
  r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
  r[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
  r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
  r[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
  r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// ---- transpose4x4: a 4x4 8-byte transpose in registers ----------------------
//
// The 8-byte counterpart of transpose8x8: a 256-bit register holds four 8-byte
// elements, so the block is 4x4. On entry r[j] holds staged column j's four
// rows, on exit r[i] holds output row i's four columns. With rows a..d, two
// elements per 128-bit lane:
//
//   r0 = a0 a1 | a2 a3        r0 = a0 b0 | c0 d0
//   r1 = b0 b1 | b2 b3   ->   r1 = a1 b1 | c1 d1
//   r2 = c0 c1 | c2 c3        r2 = a2 b2 | c2 d2
//   r3 = d0 d1 | d2 d3        r3 = a3 b3 | c3 d3
//
// It is transpose8x8 with the middle step gone: each lane already holds a
// 2x2 block after one round of unpacks, so what is left is joining the lanes.
// That is 8 instructions for 16 elements.
inline void transpose4x4(__m256d* r) {
  // Interleave pairs of rows, per lane:
  //   t0 = unpacklo(a, b) = a0 b0 | a2 b2
  //   t1 = unpackhi(a, b) = a1 b1 | a3 b3
  // and likewise t2/t3 from c and d.
  __m256d t0 = _mm256_unpacklo_pd(r[0], r[1]);
  __m256d t1 = _mm256_unpackhi_pd(r[0], r[1]);
  __m256d t2 = _mm256_unpacklo_pd(r[2], r[3]);
  __m256d t3 = _mm256_unpackhi_pd(r[2], r[3]);

  // Join the halves across lanes, as in transpose8x8:
  //   r0 = permute2f128(t0, t2, 0x20) = a0 b0 | c0 d0
  //   r2 = permute2f128(t0, t2, 0x31) = a2 b2 | c2 d2
  // and columns 1 and 3 from t1 with t3.
  r[0] = _mm256_permute2f128_pd(t0, t2, 0x20);
  r[1] = _mm256_permute2f128_pd(t1, t3, 0x20);
  r[2] = _mm256_permute2f128_pd(t0, t2, 0x31);
  r[3] = _mm256_permute2f128_pd(t1, t3, 0x31);
}

// ---- transpose16x16: a 16x16 byte transpose in registers --------------------
//
// The 1-byte counterpart of transpose8x8: on entry v[i] holds 16 bytes of
// staged column i's mask, on exit v[j] holds the 16 bytes of output row j.
// transpose8x8 moves 32-bit elements, so bytes need their own.
//
// An SSE register is a single 128-bit lane, so there is no lane-crossing step:
// four rounds of unpacks interleave ever wider units -- bytes, then 2-byte,
// 4-byte and 8-byte pairs -- each round pairing registers that are 1, 2, 4 and
// then 8 apart in the input order. After the last round, register j holds
// byte j of every input column, in column order. That is 64 instructions for
// 256 bytes.
inline void transpose16x16(__m128i* v) {
  // Round 1: interleave the bytes of neighbouring registers.
  __m128i a[16];
  for (int i = 0; i < 8; ++i) {
    a[2 * i] = _mm_unpacklo_epi8(v[2 * i], v[2 * i + 1]);
    a[2 * i + 1] = _mm_unpackhi_epi8(v[2 * i], v[2 * i + 1]);
  }

  // Round 2: interleave 2-byte pairs of registers two apart.
  __m128i b[16];
  for (int i = 0; i < 4; ++i) {
    b[4 * i + 0] = _mm_unpacklo_epi16(a[4 * i + 0], a[4 * i + 2]);
    b[4 * i + 1] = _mm_unpackhi_epi16(a[4 * i + 0], a[4 * i + 2]);
    b[4 * i + 2] = _mm_unpacklo_epi16(a[4 * i + 1], a[4 * i + 3]);
    b[4 * i + 3] = _mm_unpackhi_epi16(a[4 * i + 1], a[4 * i + 3]);
  }

  // Round 3: interleave 4-byte pairs of registers four apart.
  __m128i c[16];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      c[8 * i + 2 * j] = _mm_unpacklo_epi32(b[8 * i + j], b[8 * i + j + 4]);
      c[8 * i + 2 * j + 1] = _mm_unpackhi_epi32(b[8 * i + j], b[8 * i + j + 4]);
    }
  }

  // Round 4: interleave 8-byte halves of registers eight apart.
  for (int j = 0; j < 8; ++j) {
    v[2 * j] = _mm_unpacklo_epi64(c[j], c[j + 8]);
    v[2 * j + 1] = _mm_unpackhi_epi64(c[j], c[j + 8]);
  }
}

// ---- The strategy ----------------------------------------------------------
//
// A block is read from the staged tile, column j at src + j * srcStride, and
// written to the output, row i at dst + i * dstStride.
struct Avx2Tile {
  // The block side for elements of `elementBytes`: 16x16 blocks of 1-byte
  // elements, the mask's, 8x8 blocks of 4-byte values and 4x4 blocks of 8-byte
  // ones; other widths are copied an element at a time.
  static constexpr int64_t blockFor(size_t elementBytes) {
    switch (elementBytes) {
      case 1:
        return 16;
      case 4:
        return 8;
      case 8:
        return 4;
      default:
        return 1;
    }
  }

  template <typename TElement>
  static constexpr int64_t kBlock = blockFor(sizeof(TElement));

  // kBlock staged columns of kBlock rows in, kBlock output rows out: sixteen
  // 16-byte stores for 1-byte elements, eight 32-byte stores for 4-byte ones
  // and four for 8-byte ones.
  template <typename TElement>
  static void transposeBlock(
      const TElement* src,
      int64_t srcStride,
      TElement* dst,
      int64_t dstStride) {
    if constexpr (sizeof(TElement) == 1) {
      // Load column i into register i.
      __m128i v[16];
      for (int i = 0; i < 16; ++i) {
        v[i] = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + i * srcStride));
      }

      // Transpose, and store register j as output row j.
      transpose16x16(v);
      for (int j = 0; j < 16; ++j) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j * dstStride), v[j]);
      }
    } else if constexpr (sizeof(TElement) == 8) {
      // Load column j into register j.
      __m256d v[4];
      for (int j = 0; j < 4; ++j) {
        v[j] = _mm256_loadu_pd(
            reinterpret_cast<const double*>(src + j * srcStride));
      }

      // Transpose, and store register i as output row i.
      transpose4x4(v);
      for (int i = 0; i < 4; ++i) {
        _mm256_storeu_pd(reinterpret_cast<double*>(dst + i * dstStride), v[i]);
      }
    } else {
      static_assert(sizeof(TElement) == 4, "an 8x8 block of 4-byte elements");

      // Load column j into register j.
      __m256 v[8];
      for (int j = 0; j < 8; ++j) {
        v[j] = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + j * srcStride));
      }

      // Transpose, and store register i as output row i.
      transpose8x8(v);
      for (int i = 0; i < 8; ++i) {
        _mm256_storeu_ps(reinterpret_cast<float*>(dst + i * dstStride), v[i]);
      }
    }
  }

  // One aligned 64-byte output line in two non-temporal stores, which write
  // the line without first reading it in; `src` need not be aligned.
  static void storeLine(uint8_t* dst, const uint8_t* src) {
    for (int half = 0; half < 2; ++half) {
      _mm256_stream_si256(
          reinterpret_cast<__m256i*>(dst + 32 * half),
          _mm256_loadu_si256(
              reinterpret_cast<const __m256i*>(src + 32 * half)));
    }
  }

  // Non-temporal stores are weakly ordered: an sfence makes them visible, in
  // order, before anything stored after it.
  static void fenceStores() {
    _mm_sfence();
  }
};

#endif // A11_TILE_AVX2

} // namespace facebook::a11::detail
