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

// Deliberately depends on NOTHING but SourceArena.h and gtest. SourceArena is
// meant to be usable by a producer that has no Velox, and the build target for
// this file is what keeps that true: adding a Velox include to the header
// breaks this test's compile rather than passing unnoticed.

#include <gtest/gtest.h>

#include <limits>

#include "a11/encoder/SourceArena.h"

namespace facebook::a11::detail {

TEST(SourceArenaTest, expandFillsEveryElement) {
  SourceArena arena;
  const auto* values = arena.expand<float>(5, 2.5f);
  const std::vector<float> expected(5, 2.5f);
  EXPECT_EQ(std::vector<float>(values, values + 5), expected);
}

TEST(SourceArenaTest, slicesCoexist) {
  // Every view built in one pass is consumed together, so a later slice must
  // not disturb an earlier one. This is why the storage hands out separate
  // buffers rather than growing a single one.
  SourceArena arena;
  const auto* first = arena.expand<int32_t>(4, 11);
  const auto* second = arena.expand<int32_t>(4, 22);
  EXPECT_EQ(first[3], 11) << "clobbered by the second slice";
  EXPECT_EQ(second[3], 22);
}

TEST(SourceArenaTest, slicesSurviveTheArenaGrowing) {
  // Enough slices to regrow the storage holding them several times over.
  // What moves is the handle for each slice, never the slice itself, so the
  // first one must still be where it was and still hold what was written.
  SourceArena arena;
  const auto* first = arena.expand<int32_t>(4, 11);
  for (int i = 0; i < 100; ++i) {
    arena.expand<int32_t>(4, i);
  }
  EXPECT_EQ(
      std::vector<int32_t>(first, first + 4), std::vector<int32_t>(4, 11));
}

TEST(SourceArenaTest, resetReusesStorageAtTheSameAddress) {
  // Reuse is the point: a fresh batch should not allocate again.
  SourceArena arena;
  const auto* before = arena.expand<int64_t>(8, 1);
  arena.reset();
  const auto* after = arena.expand<int64_t>(8, 2);
  EXPECT_EQ(before, after);
  EXPECT_EQ(after[0], 2);
}

TEST(SourceArenaTest, growsWhenAnElementTypeNeedsMoreBytes) {
  // Capacity is tracked in bytes, so the same slot serving a wider type has
  // to grow rather than hand back a buffer that is too short.
  SourceArena arena;
  arena.expand<int8_t>(16, 1);
  arena.reset();
  const auto* wide = arena.expand<double>(16, 3.5);
  for (int i = 0; i < 16; ++i) {
    ASSERT_DOUBLE_EQ(wide[i], 3.5) << "short buffer reused at element " << i;
  }
}

TEST(SourceArenaTest, slicesAreAlignedForTheirType) {
  // take() casts raw bytes to T, which is only sound if the address is
  // suitably aligned.
  SourceArena arena;
  EXPECT_EQ(
      reinterpret_cast<uintptr_t>(arena.take<double>(4)) % alignof(double), 0u);
  EXPECT_EQ(
      reinterpret_cast<uintptr_t>(arena.take<int64_t>(4)) % alignof(int64_t),
      0u);
}

TEST(SourceArenaTest, servesBoolAsOneBytePerElement) {
  // The case the untyped storage exists for: std::vector<bool> could not back
  // this, since it is bit-packed and has no bool* to hand out.
  SourceArena arena;
  auto* values = arena.take<bool>(3);
  values[0] = true;
  values[1] = false;
  values[2] = true;
  EXPECT_TRUE(values[0]);
  EXPECT_FALSE(values[1]);
  EXPECT_TRUE(values[2]);
}

TEST(SourceArenaTest, copyOwnsItsResult) {
  // The point of copy() is lifetime, not contents: the result must be the
  // arena's own storage, so a view over it survives whatever produced the
  // source. Distinct address, equal bytes.
  detail::SourceArena arena;
  const std::vector<uint64_t> source{0xdeadbeefULL, 0x1234ULL, 0ULL};

  const auto* copied = arena.copy(source.data(), 3);
  EXPECT_NE(copied, source.data()) << "must not hand back the caller's buffer";
  EXPECT_EQ(std::vector<uint64_t>(copied, copied + 3), source);
}

TEST(SourceArenaTest, copyOfNothingIsNullNotAnEmptySlice) {
  // take<T>(0) allocates nothing and hands back nullptr, and memcpy is
  // undefined on a null destination even for zero bytes -- so copy() guards
  // the count instead of reaching memcpy with one. Nothing else exercises
  // that guard, and deleting it leaves UB only a sanitizer would surface.
  detail::SourceArena arena;
  const std::vector<uint64_t> source{0xdeadbeefULL};

  EXPECT_EQ(arena.copy(source.data(), 0), nullptr);
}

TEST(SourceArenaTest, nullWordsForDoesNotOverflow) {
  // (positions + 63) / 64 is undefined near the top of int32_t, and
  // vector_size_t IS int32_t, so the type admits the input even though the
  // shape is implausible. The divide-then-adjust form is total.
  EXPECT_EQ(detail::nullWordsFor(0), 0);
  EXPECT_EQ(detail::nullWordsFor(1), 1);
  EXPECT_EQ(detail::nullWordsFor(64), 1);
  EXPECT_EQ(detail::nullWordsFor(65), 2);

  constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
  // kMax - 63 is exactly 64 * 33554431, and is the largest input the old form
  // could take without overflowing. One past it is where it became undefined.
  EXPECT_EQ(detail::nullWordsFor(kMax - 63), 33554431);
  // kMax = 64 * 33554431 + 63, so the trailing partial word rounds up.
  EXPECT_EQ(detail::nullWordsFor(kMax), 33554432);
}

TEST(SourceArenaTest, copiesCoexistWithOtherSlices) {
  // Slices handed out earlier must not move when a later one is added, which
  // is what lets a caller hold several copies at once -- the tiled path builds
  // one per column before consuming any of them.
  detail::SourceArena arena;
  const std::vector<int32_t> first{1, 2, 3};
  const std::vector<int32_t> second{40, 50, 60};

  const auto* a = arena.copy(first.data(), 3);
  const auto* b = arena.copy(second.data(), 3);
  EXPECT_EQ(std::vector<int32_t>(a, a + 3), first) << "first slice moved";
  EXPECT_EQ(std::vector<int32_t>(b, b + 3), second);
}

TEST(SourceArenaTest, arenaOwnedBorrowsWhatOutlivesTheView) {
  // The cheap case, and the one that decides the cost profile: a buffer the
  // producer vouches for is handed straight back.
  detail::SourceArena arena;
  const std::vector<uint64_t> nulls{~0ULL, ~0ULL};

  EXPECT_EQ(
      detail::arenaOwned(nulls.data(), /*isTransient=*/false, 2, arena),
      nulls.data());
  EXPECT_EQ(
      detail::arenaOwned<uint64_t>(nullptr, /*isTransient=*/true, 2, arena),
      nullptr);
}

TEST(SourceArenaTest, arenaOwnedCopiesWhatDoesNot) {
  // Transient storage is copied, and only as many elements as asked for --
  // which is where nullWordsFor() has to round up rather than down.
  detail::SourceArena arena;
  const std::vector<uint64_t> transient{0xabcdULL, 0x1234ULL};

  const auto* got = detail::arenaOwned(
      transient.data(), /*isTransient=*/true, detail::nullWordsFor(65), arena);
  ASSERT_NE(got, transient.data());
  EXPECT_EQ(std::vector<uint64_t>(got, got + 2), transient)
      << "65 positions span two words, so both must come across";
}

TEST(SourceArenaTest, arenaOwnedServesIndicesToo) {
  // Same helper, element counts rather than word counts.
  detail::SourceArena arena;
  const std::vector<int32_t> indices{5, 4, 3};

  EXPECT_EQ(
      detail::arenaOwned(indices.data(), /*isTransient=*/false, 3, arena),
      indices.data());

  const auto* copied =
      detail::arenaOwned(indices.data(), /*isTransient=*/true, 3, arena);
  ASSERT_NE(copied, indices.data());
  EXPECT_EQ(std::vector<int32_t>(copied, copied + 3), indices);
}

} // namespace facebook::a11::detail
