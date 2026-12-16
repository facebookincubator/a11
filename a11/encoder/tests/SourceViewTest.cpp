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

#include <limits>
#include <memory>

#include "a11/Exceptions.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/SourceViewAdapter.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

// Tests for sourceViewFromDecoded(), the one Velox-aware step between a
// DecodedVector and the plain-buffer view the kernels consume. Kept apart from
// the encoder tests because they sit a layer below: these build DecodedVectors
// by hand and inspect the view, rather than going through encode() and
// asserting tensors.
class SourceViewTest : public ::testing::Test,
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
std::vector<std::optional<float>> readView(
    const detail::SourceView<float>& view,
    int32_t size) {
  std::vector<std::optional<float>> out;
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

// A range compares by value and prints as the positions it covers, which is
// what a failed test shows.
TEST_F(SourceViewTest, vectorRangeComparesAndPrints) {
  const detail::VectorRange range{3, 4};
  EXPECT_EQ(range, (detail::VectorRange{3, 4}));
  EXPECT_NE(range, (detail::VectorRange{3, 5}));
  EXPECT_EQ(range.toString(), "[3, 7)");
  EXPECT_EQ(::testing::PrintToString(range), "[3, 7)");
}

// ---------------------------------------------------------------------------
// sourceViewFromDecoded: Velox decoding -> plain buffer view.
//
// The adapter is where the awkward cases get resolved, so that consumers only
// ever see the pointer convention. Each case below is a decision it makes that
// would otherwise have to be re-made (and could be got wrong) by every caller.
// ---------------------------------------------------------------------------

TEST_F(SourceViewTest, sourceViewCleanColumn) {
  detail::SourceArena arena;
  auto vector = makeFlatVector<float>({1.0f, 2.0f, 3.0f});
  velox::DecodedVector decoded(*vector);
  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  EXPECT_NE(view.values(), nullptr);
  EXPECT_EQ(view.nulls, nullptr) << "a null-free column must report no nulls";
  EXPECT_FALSE(view.isAllNull());
}

TEST_F(SourceViewTest, sourceViewFlaggedCleanReportsNoNulls) {
  detail::SourceArena arena;
  // A null buffer that exists but has no bit set. mayHaveNulls() is true here;
  // the adapter must resolve it to nulls == nullptr so the sparsely-null path
  // is not selected for null-free data.
  auto vector = makeNullableFlatVector<float>({1.0f, 2.0f, 3.0f});
  velox::DecodedVector decoded(*vector);
  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  EXPECT_EQ(view.nulls, nullptr);
  EXPECT_FALSE(view.isAllNull());
}

TEST_F(SourceViewTest, sourceViewAllNullColumn) {
  detail::SourceArena arena;
  auto vector =
      makeNullableFlatVector<float>({std::nullopt, std::nullopt, std::nullopt});
  velox::DecodedVector decoded(*vector);
  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  EXPECT_TRUE(view.isAllNull()) << "entirely-null column must drop its values";
  EXPECT_EQ(view.values(), nullptr);
}

TEST_F(SourceViewTest, sourceViewPartialColumn) {
  detail::SourceArena arena;
  auto vector = makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f});
  velox::DecodedVector decoded(*vector);
  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  EXPECT_NE(view.values(), nullptr);
  EXPECT_NE(view.nulls, nullptr);
  EXPECT_FALSE(view.isAllNull());
}

TEST_F(SourceViewTest, sourceViewUnpacksBool) {
  // Velox bit-packs bool, so it is unpacked into caller storage rather than
  // borrowed. Sized past one word so the word-skipping path is exercised
  // rather than just the first byte.
  constexpr velox::vector_size_t kSize = 130;
  auto vector =
      makeFlatVector<bool>(kSize, [](auto row) { return row % 3 == 0; });
  velox::DecodedVector decoded(*vector);

  detail::SourceArena arena;
  auto view = detail::sourceViewFromDecoded<bool>(decoded, kSize, arena);
  EXPECT_EQ(view.nulls, nullptr);

  std::vector<bool> unpacked(view.values(), view.values() + kSize);
  std::vector<bool> expected(kSize);
  for (velox::vector_size_t row = 0; row < kSize; ++row) {
    expected[row] = row % 3 == 0;
  }
  EXPECT_EQ(unpacked, expected);
}

TEST_F(SourceViewTest, sourceViewBoolOverNoElements) {
  // A zero-element view of a fresh arena slot: take<bool>(0) returns nullptr,
  // which the unpack must not pass to memset. UBSan (@mode/dev-asan) reports
  // the call otherwise.
  auto vector = makeFlatVector<bool>(std::vector<bool>{});
  velox::DecodedVector decoded(*vector);

  detail::SourceArena arena;
  auto view = detail::sourceViewFromDecoded<bool>(decoded, 0, arena);
  EXPECT_EQ(view.nulls, nullptr);
}

TEST_F(SourceViewTest, sourceViewBoolKeepsNullsSeparate) {
  // The value bits and the null bits are different bitmaps; unpacking one
  // must not disturb the other.
  auto vector = makeNullableFlatVector<bool>({true, std::nullopt, false});
  velox::DecodedVector decoded(*vector);

  detail::SourceArena arena;
  auto view = detail::sourceViewFromDecoded<bool>(decoded, 3, arena);
  ASSERT_NE(view.nulls, nullptr);
  EXPECT_TRUE(view.values()[0]);
  EXPECT_FALSE(view.values()[2]);
  EXPECT_TRUE(velox::bits::isBitNull(view.nulls, 1));
}

TEST_F(SourceViewTest, oneDictionaryLayerIsBorrowable) {
  // Not a test of DecodedVector -- that is Velox's -- but of whether the fast
  // path is reachable at all. If Velox ever starts composing at the first
  // wrapping, ownsIndices() turns true, every dictionary child silently starts
  // copying again, and nothing else here would notice.
  auto base = makeFlatVector<float>({1.0f, 2.0f, 3.0f});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto dict = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, base);
  velox::DecodedVector decoded(*dict);

  ASSERT_NE(decoded.indices(), nullptr);
  EXPECT_FALSE(decoded.ownsIndices())
      << "a single dictionary wrapping must stay borrowable";
}

TEST_F(SourceViewTest, sourceViewCapturesDictionaryAsIndices) {
  detail::SourceArena arena;
  // A dictionary is expressible, so it must come back as an indirection
  // rather than dropping the consumer to the per-element path.
  auto base = makeFlatVector<float>({1.0f, 2.0f, 3.0f});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto dict = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, base);
  velox::DecodedVector decoded(*dict);
  ASSERT_FALSE(decoded.isIdentityMapping());

  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  ASSERT_NE(view.indices, nullptr) << "dictionary must be carried as indices";
  EXPECT_EQ(view.nulls, nullptr);
  // Reading through the indirection reverses the base, per makeIndices.
  EXPECT_FLOAT_EQ(view.values()[view.indices[0]], 3.0f);
  EXPECT_FLOAT_EQ(view.values()[view.indices[2]], 1.0f);
}

TEST_F(SourceViewTest, sourceViewIdentityTakesNoIndices) {
  detail::SourceArena arena;
  // Asking an identity mapping for indices() makes Velox fill in an identity
  // array, so the direct case must stay direct.
  auto vector = makeFlatVector<float>({1.0f, 2.0f, 3.0f});
  velox::DecodedVector decoded(*vector);
  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  EXPECT_EQ(view.indices, nullptr);
}

TEST_F(SourceViewTest, sourceViewDictionaryNullsUseStreamSpace) {
  detail::SourceArena arena;
  // Nulls must be combined into stream-position space. The base's own null
  // buffer would be read at the wrong positions under the indirection: base
  // position 0 is null, which the reversal maps to stream slot 2.
  auto base = makeNullableFlatVector<float>({std::nullopt, 2.0f, 3.0f});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto dict = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, base);
  velox::DecodedVector decoded(*dict);

  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  ASSERT_NE(view.nulls, nullptr);
  ASSERT_NE(view.indices, nullptr);
  EXPECT_FALSE(velox::bits::isBitNull(view.nulls, 0));
  EXPECT_TRUE(velox::bits::isBitNull(view.nulls, 2))
      << "null must land at the stream position, not the base index";
}

TEST_F(SourceViewTest, sourceViewAllNullDictionary) {
  detail::SourceArena arena;
  // Every position null, reached through an indirection: still collapses to
  // the all-null shape, and the indices become irrelevant.
  auto base =
      makeNullableFlatVector<float>({std::nullopt, std::nullopt, std::nullopt});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto dict = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, base);
  velox::DecodedVector decoded(*dict);

  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  EXPECT_TRUE(view.isAllNull());
}

TEST_F(SourceViewTest, sourceViewFlatWithNoValuesBufferIsAllNull) {
  detail::SourceArena arena;
  // Velox omits the values buffer entirely for an all-null flat vector, so
  // this shape has to resolve to all-null rather than being refused -- one
  // refused child drops the whole row group off the tiled path.
  //
  // Built by hand: makeAllNullFlatVector() goes through BaseVector::create(),
  // which DOES allocate a values buffer, so it would not exercise this at all.
  constexpr velox::vector_size_t kSize = 200;
  auto nulls = velox::AlignedBuffer::allocate<bool>(
      kSize, pool_.get(), velox::bits::kNull);
  auto vector = std::make_shared<velox::FlatVector<float>>(
      pool_.get(),
      velox::REAL(),
      nulls,
      kSize,
      /*values=*/nullptr,
      std::vector<velox::BufferPtr>{});
  ASSERT_EQ(vector->valuesAsVoid(), nullptr) << "test would be vacuous";

  velox::DecodedVector decoded(*vector);
  auto view = detail::sourceViewFromDecoded<float>(decoded, kSize, arena);
  EXPECT_TRUE(view.isAllNull());
}

TEST_F(SourceViewTest, sourceViewNullConstantIsAllNull) {
  detail::SourceArena arena;
  // A null constant already means "every position null", so it maps onto the
  // all-null view with no broadcast needed. Sized past 64 on purpose: Velox
  // backs a null constant with one shared word, so anything that scanned
  // `size` bits of it would read off the end.
  auto constant =
      velox::BaseVector::createNullConstant(velox::REAL(), 200, pool_.get());
  velox::DecodedVector decoded(*constant);
  ASSERT_TRUE(decoded.isConstantMapping());

  auto view = detail::sourceViewFromDecoded<float>(decoded, 200, arena);
  EXPECT_TRUE(view.isAllNull());
  EXPECT_EQ(view.values(), nullptr);
}

TEST_F(SourceViewTest, sourceViewExpandsNonNullConstant) {
  // A non-null constant is expanded rather than given a broadcast state, so
  // it reaches kernels as an ordinary contiguous stream.
  auto constant = velox::BaseVector::createConstant(
      velox::REAL(), velox::variant(2.5f), 4, pool_.get());
  velox::DecodedVector decoded(*constant);
  ASSERT_TRUE(decoded.isConstantMapping());

  detail::SourceArena arena;
  auto view = detail::sourceViewFromDecoded<float>(decoded, 4, arena);
  EXPECT_EQ(view.nulls, nullptr);
  EXPECT_EQ(view.indices, nullptr) << "must look like any other flat stream";
  const std::vector<float> expected{2.5f, 2.5f, 2.5f, 2.5f};
  EXPECT_EQ(std::vector<float>(view.values(), view.values() + 4), expected);
}

TEST_F(SourceViewTest, sourceViewConstantWrappedAtNonZeroIndex) {
  // The adapter reads a constant's value and nullness at position 0, which
  // only works because a scalar ConstantVector resolves its index when it is
  // built -- setInternalState() copies valueAt(index_) into the single value
  // and drops the wrapper. Wrapping at index 3 and expecting 13.0 rather than
  // 10.0 is what pins that: if Velox ever stopped materialising here, or if
  // the adapter grew a real position-0 assumption, this fails.
  detail::SourceArena arena;
  auto flat = makeFlatVector<float>({10.0f, 11.0f, 12.0f, 13.0f});
  auto constant = velox::BaseVector::wrapInConstant(4, 3, flat);
  velox::DecodedVector decoded(*constant);

  auto view = detail::sourceViewFromDecoded<float>(decoded, 4, arena);
  const std::vector<float> expected{13.0f, 13.0f, 13.0f, 13.0f};
  EXPECT_EQ(std::vector<float>(view.values(), view.values() + 4), expected);
}

TEST_F(SourceViewTest, sourceViewConstantWrappedAtNullIndex) {
  // The same for nullness, which is the half that would fail silently: a
  // position-0 read here would see the non-null element 0 and expand garbage
  // instead of reporting the all-null shape.
  detail::SourceArena arena;
  auto flat = makeNullableFlatVector<float>({10.0f, std::nullopt, 12.0f});
  auto constant = velox::BaseVector::wrapInConstant(4, 1, flat);
  velox::DecodedVector decoded(*constant);

  auto view = detail::sourceViewFromDecoded<float>(decoded, 4, arena);
  EXPECT_TRUE(view.isAllNull());
}

TEST_F(SourceViewTest, sourceViewConstantThroughADictionary) {
  // A plain dictionary over a constant. DecodedVector still calls this a
  // constant mapping -- every index resolves to the same element -- so the
  // adapter reaches the constant branch either way. Recorded because the shape
  // is easy to assume is exotic; the case that actually needed the fix is
  // below.
  detail::SourceArena arena;
  auto constant = velox::BaseVector::createConstant(
      velox::REAL(), velox::variant(2.5f), 3, pool_.get());
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto dict =
      velox::BaseVector::wrapInDictionary(nullptr, indices, 3, constant);
  velox::DecodedVector decoded(*dict);
  ASSERT_FALSE(decoded.isIdentityMapping());

  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  EXPECT_EQ(view.indices, nullptr) << "an expanded constant needs no gather";
  EXPECT_EQ(view.nulls, nullptr);
  const std::vector<float> expected{2.5f, 2.5f, 2.5f};
  EXPECT_EQ(std::vector<float>(view.values(), view.values() + 3), expected);
}

TEST_F(SourceViewTest, sourceViewConstantThroughANullableDictionary) {
  // The shape that needed the fix. A wrapper adding nulls over a NON-null
  // constant takes DecodedVector down its extra-nulls path, which composes
  // indices and leaves isConstantMapping() false -- so keying the constant
  // branch off that predicate, as the adapter used to, dropped this case
  // through to the FLAT check and refused it. Keying off the base encoding
  // catches it. The wrapper's nulls also live only in the decoder's
  // stream-space bitmap, so they have to be merged rather than ignored.
  detail::SourceArena arena;
  auto constant = velox::BaseVector::createConstant(
      velox::REAL(), velox::variant(2.5f), 3, pool_.get());
  auto nulls = velox::AlignedBuffer::allocate<bool>(3, pool_.get(), false);
  auto* rawNulls = nulls->asMutable<uint64_t>();
  velox::bits::setNull(rawNulls, 0, true);
  velox::bits::setNull(rawNulls, 1, false);
  velox::bits::setNull(rawNulls, 2, false);
  auto indices = makeIndices(3, [](auto i) { return i; });
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, constant);
  velox::DecodedVector decoded(*dict);

  auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  const std::vector<std::optional<float>> expected{std::nullopt, 2.5f, 2.5f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(SourceViewTest, sourceViewConstantThroughAnAllNullDictionary) {
  // The same wrapper, but nulling EVERY position. Velox has no all-null view,
  // so it hands back a bitmap with no bit set; SourceView requires that shape
  // be spelled `values == nullptr` instead, and this is the only branch that
  // normalises it. Left un-normalised, a kernel would take the sparse path and
  // patch over an expanded buffer none of whose elements are reachable.
  //
  // Sized past one word so the scan cannot answer from the first load.
  detail::SourceArena arena;
  constexpr velox::vector_size_t kSize = 100;
  auto constant = velox::BaseVector::createConstant(
      velox::REAL(), velox::variant(2.5f), kSize, pool_.get());
  auto nulls = velox::AlignedBuffer::allocate<bool>(kSize, pool_.get(), false);
  auto* rawNulls = nulls->asMutable<uint64_t>();
  velox::bits::fillBits(rawNulls, 0, kSize, /*value=*/false);
  auto indices = makeIndices(kSize, [](auto i) { return i; });
  auto dict =
      velox::BaseVector::wrapInDictionary(nulls, indices, kSize, constant);
  velox::DecodedVector decoded(*dict);

  auto view = detail::sourceViewFromDecoded<float>(decoded, kSize, arena);
  EXPECT_TRUE(view.isAllNull());
  EXPECT_EQ(view.values(), nullptr);
  EXPECT_EQ(view.nulls, nullptr) << "the all-null shape carries no bitmap";
}

TEST_F(SourceViewTest, sourceViewConstantsCoexistAcrossColumns) {
  // Views built in one pass are consumed together, so expanding a second
  // constant must not disturb the first -- the reason the storage hands out
  // stable buffers rather than growing one.
  auto first = velox::BaseVector::createConstant(
      velox::REAL(), velox::variant(1.0f), 4, pool_.get());
  auto second = velox::BaseVector::createConstant(
      velox::REAL(), velox::variant(9.0f), 4, pool_.get());

  detail::SourceArena arena;
  velox::DecodedVector firstDecoded(*first);
  auto firstView = detail::sourceViewFromDecoded<float>(firstDecoded, 4, arena);
  velox::DecodedVector secondDecoded(*second);
  auto secondView =
      detail::sourceViewFromDecoded<float>(secondDecoded, 4, arena);

  EXPECT_FLOAT_EQ(firstView.values()[3], 1.0f) << "clobbered by the second";
  EXPECT_FLOAT_EQ(secondView.values()[3], 9.0f);
}

TEST_F(SourceViewTest, sourceViewRejectsNullConstantOfWrongType) {
  detail::SourceArena arena;
  // All-null does not excuse a type mismatch: a BIGINT child cannot silently
  // become a float column of zeros just because it happens to be empty.
  auto constant =
      velox::BaseVector::createNullConstant(velox::BIGINT(), 128, pool_.get());
  velox::DecodedVector decoded(*constant);
  EXPECT_THROW(
      detail::sourceViewFromDecoded<float>(decoded, 128, arena),
      facebook::a11::Error);
}

// ---- forEachNull -----------------------------------------------------------

namespace {

// The reference the walk has to match: what isNullAt() reports, position by
// position. Every case below compares against this rather than against a
// hand-written expectation, so an off-by-one in the word masking cannot be
// baked into both sides.
template <typename T>
std::vector<int32_t>
nullsByScan(const detail::SourceView<T>& source, int32_t begin, int32_t end) {
  std::vector<int32_t> positions;
  for (int32_t position = begin; position < end; ++position) {
    if (detail::isNullAt(source, position)) {
      positions.push_back(position);
    }
  }
  return positions;
}

template <typename T>
std::vector<int32_t>
nullsByWalk(const detail::SourceView<T>& source, int32_t begin, int32_t end) {
  std::vector<int32_t> positions;
  detail::forEachNull(
      source, begin, end, [&](int32_t p) { positions.push_back(p); });
  return positions;
}

} // namespace

TEST_F(SourceViewTest, forEachNullMatchesIsNullAtOverEveryWindow) {
  // Unaligned begin AND end, spanning several words, are where a bitmap walk
  // goes wrong -- so sweep every window rather than picking a few.
  constexpr int32_t kSize = 200;
  std::vector<float> values(kSize, 1.0f);
  std::vector<uint64_t> nulls((kSize + 63) / 64, ~0ULL);
  for (int32_t i = 0; i < kSize; ++i) {
    if (i % 7 == 0 || i == 64 || i == 63 || i == 127) {
      nulls[i >> 6] &= ~(1ULL << (i & 63)); // clear == null
    }
  }
  const auto source =
      detail::SourceView<float>::withNulls(values.data(), nulls.data());

  for (int32_t begin = 0; begin < 130; ++begin) {
    for (int32_t end = begin; end < 130; ++end) {
      ASSERT_EQ(
          nullsByWalk(source, begin, end), nullsByScan(source, begin, end))
          << "window [" << begin << ", " << end << ")";
    }
  }
}

TEST_F(SourceViewTest, forEachNullSweepsAWhollyNullWord) {
  // A word with every bit null takes a counted loop rather than the bit walk.
  // Sweeping windows across it is what checks the handoff: the fast path only
  // applies to whole interior words, so the same word has to be walked bit by
  // bit when a window clips either of its ends.
  constexpr int32_t kSize = 200;
  std::vector<float> values(kSize, 1.0f);
  std::vector<uint64_t> nulls((kSize + 63) / 64, ~0ULL);
  nulls[1] = 0; // bits 64..127 all null
  nulls[0] &= ~(1ULL << 3);
  nulls[2] &= ~(1ULL << 5);
  const auto source =
      detail::SourceView<float>::withNulls(values.data(), nulls.data());

  for (int32_t begin = 0; begin < 200; ++begin) {
    for (int32_t end = begin; end < 200; ++end) {
      ASSERT_EQ(
          nullsByWalk(source, begin, end), nullsByScan(source, begin, end))
          << "window [" << begin << ", " << end << ")";
    }
  }
}

TEST_F(SourceViewTest, forEachNullHandlesTheDegenerateShapes) {
  std::vector<float> values(100, 1.0f);

  // No bitmap: nothing is null, so the walk must not touch source.nulls.
  const auto clean = detail::SourceView<float>::clean(values.data());
  EXPECT_TRUE(nullsByWalk(clean, 0, 100).empty());

  // All-null carries no bitmap either, but every position IS null. Getting
  // this backwards would silently skip the patch for an entirely-null column.
  const auto allNull = detail::SourceView<float>::allNull();
  EXPECT_EQ(
      nullsByWalk(allNull, 10, 14), (std::vector<int32_t>{10, 11, 12, 13}));

  // A word with no nulls at all is the case the walk exists to skip; it must
  // still be skipped correctly rather than skipped over.
  std::vector<uint64_t> nulls(4, ~0ULL);
  nulls[2] &= ~(1ULL << 5);
  const auto sparse =
      detail::SourceView<float>::withNulls(values.data(), nulls.data());
  EXPECT_EQ(nullsByWalk(sparse, 0, 200), (std::vector<int32_t>{133}));
}

TEST_F(SourceViewTest, forEachNullNearTheLargestPosition) {
  // Windows in the last word of positions an int32_t holds, starting on and
  // off its boundary: the walk must not step past the window's end to find
  // the next word. Only the bitmap's last word is written or read.
  constexpr int32_t kLastWord = std::numeric_limits<int32_t>::max() / 64;
  constexpr int32_t kWordBegin = kLastWord * 64;
  const auto nulls = std::make_unique_for_overwrite<uint64_t[]>(kLastWord + 1);
  nulls[kLastWord] = ~((1ULL << 0) | (1ULL << 4) | (1ULL << 63));
  const float value = 1.0f;
  const auto source = detail::SourceView<float>::withNulls(&value, nulls.get());

  for (const auto [begin, end] :
       {std::pair{kWordBegin, kWordBegin + 1},
        std::pair{kWordBegin + 4, kWordBegin + 5},
        std::pair{kWordBegin, std::numeric_limits<int32_t>::max()},
        std::pair{kWordBegin + 3, std::numeric_limits<int32_t>::max()}}) {
    EXPECT_EQ(nullsByWalk(source, begin, end), nullsByScan(source, begin, end))
        << "window [" << begin << ", " << end << ")";
  }
}

// ---- Decoder independence --------------------------------------------------
//
// A view outlives the DecodedVector it was built from. Velox materialises
// combined wrappings into storage the decoder owns and overwrites on the next
// decode(), so anything that came from there is copied into the arena. What is
// borrowed is the INPUT VECTOR's buffers, which outlive the encode anyway.

TEST_F(SourceViewTest, viewDoesNotPointAtDecoderStorage) {
  // The invariant, asserted directly rather than by trying to observe a
  // use-after-free: the view must hold nothing with the decoder's storage
  // duration. Which pointers those are is not uniform, and this shape has one
  // of each -- the decoder gathers the base's nulls into stream space and owns
  // the result, but adopts the single dictionary's index buffer by pointer, so
  // that one belongs to the input vector and is safe to keep.
  detail::SourceArena arena;
  auto base = makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto dict = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, base);
  velox::DecodedVector decoded(*dict);

  const auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  ASSERT_NE(view.nulls, nullptr);
  ASSERT_NE(view.indices, nullptr);
  ASSERT_TRUE(decoded.ownsNulls());
  EXPECT_NE(view.nulls, decoded.nulls())
      << "composed nulls are the decoder's, so they must be copied";
  ASSERT_FALSE(decoded.ownsIndices());
  EXPECT_EQ(view.indices, decoded.indices())
      << "an adopted index buffer is the input's, so copying it is waste";
}

TEST_F(SourceViewTest, viewSurvivesDestructionOfItsDecoder) {
  // The same guarantee stated the other way: nothing the view points at may
  // have the decoder's storage duration.
  detail::SourceArena arena;
  auto base = makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto dict = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, base);

  detail::SourceView<float> view;
  {
    velox::DecodedVector decoded(*dict);
    view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  }

  const std::vector<std::optional<float>> expected{3.0f, std::nullopt, 1.0f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(SourceViewTest, identityMappedNullsAreBorrowedNotCopied) {
  // The cost side of the contract. An identity mapping hands back the input
  // vector's own bitmap, which already outlives the decoder, so nothing is
  // copied -- this is what keeps the common sparsely-null column free. If this
  // ever fails, every such column starts paying size/8 bytes per encode.
  detail::SourceArena arena;
  auto vector = makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f});
  velox::DecodedVector decoded(*vector);
  ASSERT_TRUE(decoded.isIdentityMapping());

  const auto view = detail::sourceViewFromDecoded<float>(decoded, 3, arena);
  EXPECT_EQ(view.nulls, vector->rawNulls())
      << "identity mapping must borrow the vector's bitmap, not copy it";
}

// ---- sourceViewFromRowChild ------------------------------------------------
//
// The fold that lets a kernel read ONE stream instead of a parent decoder plus
// a child view. Each case below is a way the two can disagree -- about which
// positions are null, or about which base row a position resolves to -- that
// the kernel must never have to reconcile itself.

TEST_F(SourceViewTest, rowChildPassesThroughWhenParentAddsNothing) {
  // The common case, and the one that has to cost nothing: an identity,
  // null-free parent contributes neither nulls nor a mapping, so the child's
  // view is handed back as-is rather than copied through the arena.
  detail::SourceArena arena;
  auto child = makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f});
  auto row = makeRowVector({"0"}, {child});
  velox::DecodedVector rowDecoded(*row);
  velox::DecodedVector childDecoded(*child);
  ASSERT_TRUE(rowDecoded.isIdentityMapping());
  ASSERT_FALSE(rowDecoded.hasNulls());

  const auto direct =
      detail::sourceViewFromDecoded<float>(childDecoded, 3, arena);
  const auto folded = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/true,
      /*parentHasNull=*/false);

  EXPECT_EQ(folded.values(), direct.values()) << "must not copy the values";
  EXPECT_EQ(folded.nulls, direct.nulls) << "must not rebuild the bitmap";
  EXPECT_EQ(folded.indices, direct.indices);
}

TEST_F(SourceViewTest, rowChildMergesParentNullsIntoTheChild) {
  // Null at either level means null at that position, so the merge is an AND
  // over Velox's set-means-NOT-null convention. Getting the polarity backwards
  // would produce the union of the non-nulls instead.
  detail::SourceArena arena;
  auto child = makeNullableFlatVector<float>({1.0f, 2.0f, std::nullopt, 4.0f});
  auto row = makeRowVector({"0"}, {child}, [](velox::vector_size_t position) {
    return position == 1;
  });
  velox::DecodedVector rowDecoded(*row);
  velox::DecodedVector childDecoded(*child);
  ASSERT_TRUE(rowDecoded.hasNulls());

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      4,
      arena,
      /*parentDirect=*/true,
      /*parentHasNull=*/true);

  const std::vector<std::optional<float>> expected{
      1.0f, std::nullopt, std::nullopt, 4.0f};
  EXPECT_EQ(readView(view, 4), expected);
}

TEST_F(SourceViewTest, rowChildTakesParentNullsWhenTheChildHasNone) {
  // The child contributes no bitmap to AND against, so the parent's becomes
  // the merged one. A memcpy rather than a loop, which is easy to skip.
  detail::SourceArena arena;
  auto child = makeFlatVector<float>({1.0f, 2.0f, 3.0f, 4.0f});
  auto row = makeRowVector({"0"}, {child}, [](velox::vector_size_t position) {
    return position == 2;
  });
  velox::DecodedVector rowDecoded(*row);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      4,
      arena,
      /*parentDirect=*/true,
      /*parentHasNull=*/true);

  const std::vector<std::optional<float>> expected{
      1.0f, 2.0f, std::nullopt, 4.0f};
  EXPECT_EQ(readView(view, 4), expected);
}

TEST_F(SourceViewTest, rowChildKeepsAnAllNullChildAllNull) {
  // A null row cannot un-null a value, and an all-null child has no values
  // pointer to compose against, so the parent is irrelevant here.
  detail::SourceArena arena;
  auto child =
      makeNullableFlatVector<float>({std::nullopt, std::nullopt, std::nullopt});
  auto row = makeRowVector({"0"}, {child}, [](velox::vector_size_t position) {
    return position == 0;
  });
  velox::DecodedVector rowDecoded(*row);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/true,
      /*parentHasNull=*/true);

  EXPECT_TRUE(view.isAllNull());
}

TEST_F(SourceViewTest, rowChildReScreensAMergeThatCameOutAllNull) {
  // The parent and child are each partly null and together cover everything.
  // SourceView spells all-null as `values == nullptr`, NOT as a bitmap with no
  // bit set, so the merge has to re-screen or it hands the kernel a shape the
  // convention says cannot exist.
  detail::SourceArena arena;
  auto child = makeNullableFlatVector<float>({1.0f, std::nullopt});
  auto row = makeRowVector({"0"}, {child}, [](velox::vector_size_t position) {
    return position == 0;
  });
  velox::DecodedVector rowDecoded(*row);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      2,
      arena,
      /*parentDirect=*/true,
      /*parentHasNull=*/true);

  EXPECT_TRUE(view.isAllNull());
  EXPECT_EQ(view.nulls, nullptr) << "all-null carries no bitmap";
}

TEST_F(SourceViewTest, rowChildComposesANonIdentityParentMapping) {
  // A dictionary-wrapped ROW resolves output position i to some other base
  // row, so the child has to be read through that mapping. Reversing the rows
  // means a view that ignored the mapping would return them in input order.
  detail::SourceArena arena;
  auto child = makeFlatVector<float>({10.0f, 11.0f, 12.0f});
  auto row = makeRowVector({"0"}, {child});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto wrapped = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, row);
  velox::DecodedVector rowDecoded(*wrapped);
  velox::DecodedVector childDecoded(*child);
  ASSERT_FALSE(rowDecoded.isIdentityMapping());

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/false,
      /*parentHasNull=*/false);

  const std::vector<std::optional<float>> expected{12.0f, 11.0f, 10.0f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(SourceViewTest, rowChildResolvesNullsThroughANonIdentityParent) {
  // Both levels contribute under the mapping: the parent nulls output slot 0,
  // and the child's null at base row 1 has to land at the output slot the
  // mapping sends there rather than at slot 1.
  detail::SourceArena arena;
  auto child = makeNullableFlatVector<float>({10.0f, std::nullopt, 12.0f});
  auto row = makeRowVector({"0"}, {child});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto wrapped = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, row);
  auto rowWithNulls = wrapped;
  rowWithNulls->setNull(0, true);
  velox::DecodedVector rowDecoded(*rowWithNulls);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/false,
      /*parentHasNull=*/true);

  // Slot 0 null from the parent; slot 1 maps to base row 1, which is null.
  const std::vector<std::optional<float>> expected{
      std::nullopt, std::nullopt, 10.0f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(SourceViewTest, rowChildComposesThroughADictionaryChild) {
  // Two indirections stacked: the parent maps output slots to base rows, and
  // the child maps base rows to its own base. Composition has to apply both,
  // in that order -- the one line in the fold that reads child.indices. The
  // two mappings are different permutations so getting either wrong, or
  // applying them in the wrong order, gives a different answer.
  detail::SourceArena arena;
  auto base = makeFlatVector<float>({10.0f, 11.0f, 12.0f});
  auto childIndices = makeIndices(3, [](auto i) { return 2 - i; });
  auto child =
      velox::BaseVector::wrapInDictionary(nullptr, childIndices, 3, base);
  auto row = makeRowVector({"0"}, {child});
  auto rowIndices = makeIndices(3, [](auto i) { return (i + 1) % 3; });
  auto wrapped =
      velox::BaseVector::wrapInDictionary(nullptr, rowIndices, 3, row);
  velox::DecodedVector rowDecoded(*wrapped);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/false,
      /*parentHasNull=*/false);

  // slot i -> base row (i+1)%3 -> child reverses -> base[2 - (i+1)%3].
  const std::vector<std::optional<float>> expected{11.0f, 10.0f, 12.0f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(SourceViewTest, rowChildComposesAConstantChild) {
  // A constant child has no indices of its own -- the adapter expanded it into
  // the arena -- so composition must index that expansion by base row rather
  // than reaching for an indirection that is not there.
  detail::SourceArena arena;
  auto child = velox::BaseVector::createConstant(
      velox::REAL(), velox::variant(2.5f), 3, pool_.get());
  auto row = makeRowVector({"0"}, {child});
  auto rowIndices = makeIndices(3, [](auto i) { return 2 - i; });
  auto wrapped =
      velox::BaseVector::wrapInDictionary(nullptr, rowIndices, 3, row);
  velox::DecodedVector rowDecoded(*wrapped);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/false,
      /*parentHasNull=*/false);

  const std::vector<std::optional<float>> expected{2.5f, 2.5f, 2.5f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(SourceViewTest, rowChildComposesABoolChild) {
  // Bool is the one type whose values are built rather than borrowed, so the
  // composition indexes arena storage instead of the input vector. The pattern
  // is deliberately not symmetric: a reversal that was silently dropped would
  // still pass on a palindrome.
  detail::SourceArena arena;
  auto child = makeFlatVector<bool>({true, true, false});
  auto row = makeRowVector({"0"}, {child});
  auto rowIndices = makeIndices(3, [](auto i) { return 2 - i; });
  auto wrapped =
      velox::BaseVector::wrapInDictionary(nullptr, rowIndices, 3, row);
  velox::DecodedVector rowDecoded(*wrapped);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<bool>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/false,
      /*parentHasNull=*/false);

  const std::vector<bool> expected{false, true, true};
  std::vector<bool> got;
  for (int32_t position = 0; position < 3; ++position) {
    got.push_back(detail::valueAt(view, position));
  }
  EXPECT_EQ(got, expected);
}

TEST_F(SourceViewTest, rowChildMergesParentNullsOverADictionaryChild) {
  // The direct branch hands the child's indices straight through while
  // replacing its bitmap with the merge, so this checks the two do not get
  // separated: the values must still be read through the child's mapping.
  detail::SourceArena arena;
  auto base = makeFlatVector<float>({10.0f, 11.0f, 12.0f});
  auto childIndices = makeIndices(3, [](auto i) { return 2 - i; });
  auto child =
      velox::BaseVector::wrapInDictionary(nullptr, childIndices, 3, base);
  auto row = makeRowVector(
      {"0"}, {child}, [](velox::vector_size_t p) { return p == 0; });
  velox::DecodedVector rowDecoded(*row);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/true,
      /*parentHasNull=*/true);

  const std::vector<std::optional<float>> expected{std::nullopt, 11.0f, 10.0f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(SourceViewTest, rowChildFoldsAConstantRowParent) {
  // A CONSTANT ROW is a third mapping class -- neither identity nor
  // dictionary. DecodedVector reports isConstantMapping() and resolves every
  // output slot to the same base row through index(), so the composition path
  // handles it without knowing that is what it is. Every slot must read row 1.
  detail::SourceArena arena;
  auto child = makeFlatVector<float>({10.0f, 11.0f, 12.0f});
  auto row = makeRowVector({"0"}, {child});
  auto constantRow = velox::BaseVector::wrapInConstant(3, 1, row);
  velox::DecodedVector rowDecoded(*constantRow);
  velox::DecodedVector childDecoded(*child);
  ASSERT_FALSE(rowDecoded.isIdentityMapping());
  ASSERT_TRUE(rowDecoded.isConstantMapping());

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      rowDecoded.isIdentityMapping(),
      rowDecoded.hasNulls());

  const std::vector<std::optional<float>> expected{11.0f, 11.0f, 11.0f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(SourceViewTest, rowChildFoldsANullConstantRowParent) {
  // The null constant ROW. Velox backs it with a single shared word
  // (constantNullMask_) and answers isNullAt() from bit 0 regardless of
  // position, so every slot is null and the fold must collapse to the all-null
  // shape rather than walking a bitmap that is one word long.
  detail::SourceArena arena;
  auto child = makeFlatVector<float>({10.0f, 11.0f, 12.0f});
  auto row = makeRowVector({"0"}, {child});
  row->setNull(1, true);
  auto constantRow = velox::BaseVector::wrapInConstant(3, 1, row);
  velox::DecodedVector rowDecoded(*constantRow);
  velox::DecodedVector childDecoded(*child);
  ASSERT_TRUE(rowDecoded.hasNulls());

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      rowDecoded.isIdentityMapping(),
      rowDecoded.hasNulls());

  EXPECT_TRUE(view.isAllNull());
}

TEST_F(SourceViewTest, rowChildAttachesNoBitmapWhenNothingIsNull) {
  // A dictionary-wrapped ROW with no nulls over a null-free child: the fold
  // visits every position, finds none null, and must come back with NO bitmap.
  // Attaching one that has no null bit set is the flagged-clean shape the
  // SourceView convention exists to keep out -- sourceViewFromDecoded()
  // normalises it away, so the fold must not put it back.
  detail::SourceArena arena;
  auto child = makeFlatVector<float>({10.0f, 11.0f, 12.0f});
  auto row = makeRowVector({"0"}, {child});
  auto indices = makeIndices(3, [](auto i) { return 2 - i; });
  auto wrapped = velox::BaseVector::wrapInDictionary(nullptr, indices, 3, row);
  velox::DecodedVector rowDecoded(*wrapped);
  velox::DecodedVector childDecoded(*child);

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      3,
      arena,
      /*parentDirect=*/false,
      /*parentHasNull=*/false);

  EXPECT_FALSE(view.hasNullBitmap())
      << "a bitmap with no null bit set is the shape the convention forbids";
  EXPECT_FALSE(view.hasNulls());
  const std::vector<std::optional<float>> expected{12.0f, 11.0f, 10.0f};
  EXPECT_EQ(readView(view, 3), expected);
}

TEST_F(
    SourceViewTest,
    rowChildAttachesNoBitmapWhenParentNullsFallOutsideTheWindow) {
  // parentHasNull says the ROW has a null SOMEWHERE, not inside the window
  // being encoded. Here the only null row is past rowsEnd, so the merge over
  // [0, rowsEnd) has no null bit -- again the forbidden shape, reached from
  // the direct branch rather than the composition one.
  detail::SourceArena arena;
  auto child =
      makeFlatVector<float>({10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f});
  auto row = makeRowVector(
      {"0"}, {child}, [](velox::vector_size_t p) { return p == 5; });
  velox::DecodedVector rowDecoded(*row);
  velox::DecodedVector childDecoded(*child);
  ASSERT_TRUE(rowDecoded.hasNulls());

  const auto view = detail::sourceViewFromRowChild<float>(
      rowDecoded,
      childDecoded,
      /*rowsEnd=*/3,
      arena,
      /*parentDirect=*/true,
      /*parentHasNull=*/true);

  EXPECT_FALSE(view.hasNullBitmap())
      << "the encoded window is null-free even though the ROW is not";
  const std::vector<std::optional<float>> expected{10.0f, 11.0f, 12.0f};
  EXPECT_EQ(readView(view, 3), expected);
}

// ---- sourceViewThroughWrap -------------------------------------------------
//
// A child read through a wrap, indices plus nulls: how a nested ROW's leaf is
// read through every level above it.

TEST_F(SourceViewTest, throughWrapReadsEachRowsWrappedEntry) {
  // A dictionary child, entries 0..2 reading base values 3, null and 1, read
  // in the order 2, null row, 0, 1: a null row and a null entry are both null.
  detail::SourceArena arena;
  auto child = velox::BaseVector::wrapInDictionary(
      nullptr,
      makeIndices({2, 1, 0}),
      3,
      makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f}));
  velox::DecodedVector childDecoded(*child);
  const auto childView =
      detail::sourceViewFromDecoded<float>(childDecoded, 3, arena);
  const std::vector<int32_t> wrapIndices{2, 0, 0, 1};
  const std::vector<uint64_t> wrapNulls{0b1101};

  const auto view = detail::sourceViewThroughWrap<float>(
      childView, 3, {wrapIndices.data(), wrapNulls.data()}, 4, arena);

  const std::vector<std::optional<float>> expected{
      1.0f, std::nullopt, 3.0f, std::nullopt};
  EXPECT_EQ(readView(view, 4), expected);
}

TEST_F(SourceViewTest, throughWrapMergesNullsAcrossWords) {
  // 150 rows, three null-bitmap words, reading a 100-entry child backwards
  // and around: every 5th entry null, every 7th row null.
  detail::SourceArena arena;
  constexpr int32_t kEntries = 100;
  constexpr int32_t kRows = 150;
  auto child = makeFlatVector<float>(
      kEntries,
      [](auto entry) { return static_cast<float>(entry); },
      [](auto entry) { return entry % 5 == 0; });
  velox::DecodedVector childDecoded(*child);
  const auto childView =
      detail::sourceViewFromDecoded<float>(childDecoded, kEntries, arena);
  std::vector<int32_t> wrapIndices(kRows);
  std::vector<uint64_t> wrapNulls(velox::bits::nwords(kRows), ~0ULL);
  std::vector<std::optional<float>> expected(kRows);
  for (int32_t row = 0; row < kRows; ++row) {
    wrapIndices[row] = (kEntries - 1 - row % kEntries);
    if (row % 7 == 0) {
      velox::bits::clearBit(wrapNulls.data(), row);
    } else if (wrapIndices[row] % 5 != 0) {
      expected[row] = static_cast<float>(wrapIndices[row]);
    }
  }

  const auto view = detail::sourceViewThroughWrap<float>(
      childView,
      kEntries,
      {wrapIndices.data(), wrapNulls.data()},
      kRows,
      arena);

  EXPECT_EQ(readView(view, kRows), expected);
}

TEST_F(SourceViewTest, throughWrapBorrowsItsIndicesForAChildWithoutAny) {
  // A flat child has no indices of its own: the wrap's are the view's, as is.
  detail::SourceArena arena;
  auto child = makeFlatVector<float>({1.0f, 2.0f});
  velox::DecodedVector childDecoded(*child);
  const auto childView =
      detail::sourceViewFromDecoded<float>(childDecoded, 2, arena);
  const std::vector<int32_t> wrapIndices{1, 0};

  const auto view = detail::sourceViewThroughWrap<float>(
      childView, 2, {wrapIndices.data(), nullptr}, 2, arena);

  EXPECT_EQ(view.indices, wrapIndices.data());
  EXPECT_EQ(view.nulls, nullptr);
  const std::vector<std::optional<float>> expected{2.0f, 1.0f};
  EXPECT_EQ(readView(view, 2), expected);
}

TEST_F(SourceViewTest, throughWrapOfNoPresentRowIsAllNull) {
  // Every row null, over a child with values: all null, not a bitmap with no
  // bit set.
  detail::SourceArena arena;
  auto child = makeFlatVector<float>({1.0f, 2.0f});
  velox::DecodedVector childDecoded(*child);
  const auto childView =
      detail::sourceViewFromDecoded<float>(childDecoded, 2, arena);
  const std::vector<int32_t> wrapIndices{0, 0};
  const std::vector<uint64_t> wrapNulls{0};

  const auto view = detail::sourceViewThroughWrap<float>(
      childView, 2, {wrapIndices.data(), wrapNulls.data()}, 2, arena);

  EXPECT_TRUE(view.isAllNull());
}

TEST_F(SourceViewTest, throughWrapOfAnEmptyChildIsAllNull) {
  // No entries for any row to read, so every row must be null: index 0 of the
  // null rows is never read.
  detail::SourceArena arena;
  auto child = makeFlatVector<float>(std::vector<float>{});
  velox::DecodedVector childDecoded(*child);
  const auto childView =
      detail::sourceViewFromDecoded<float>(childDecoded, 0, arena);
  const std::vector<int32_t> wrapIndices{0, 0};
  const std::vector<uint64_t> wrapNulls{0};

  const auto view = detail::sourceViewThroughWrap<float>(
      childView, 0, {wrapIndices.data(), wrapNulls.data()}, 2, arena);

  EXPECT_TRUE(view.isAllNull());
}

TEST_F(SourceViewTest, throughIdentityWrapMergesItsNullsWordWise) {
  // An identity wrap with row 1 null over a child with entry 2 null: each row
  // reads its own entry, null at either.
  detail::SourceArena arena;
  auto child = makeNullableFlatVector<float>({1.0f, 2.0f, std::nullopt});
  velox::DecodedVector childDecoded(*child);
  const auto childView =
      detail::sourceViewFromDecoded<float>(childDecoded, 3, arena);
  const std::vector<uint64_t> wrapNulls{0b101};

  const auto view = detail::sourceViewThroughWrap<float>(
      childView, 3, {nullptr, wrapNulls.data()}, 3, arena);

  const std::vector<std::optional<float>> expected{
      1.0f, std::nullopt, std::nullopt};
  EXPECT_EQ(readView(view, 3), expected);
}

// ---- wrapOf and composeWraps ---------------------------------------------
//
// A ROW level's own wrap, and one wrap read through another: how each level
// of a nested ROW composes the wrap its leaf children are read through.

TEST_F(SourceViewTest, wrapOfAFlatNullFreeRowIsIdentity) {
  // Nothing to map and nothing null: no indices, no bitmap.
  detail::SourceArena arena;
  auto row = makeRowVector({"0"}, {makeFlatVector<float>({1.0f, 2.0f})});
  velox::DecodedVector decoded(*row);

  const auto wrap = detail::wrapOf(decoded, 2, true, false, arena);

  EXPECT_EQ(wrap.indices, nullptr);
  EXPECT_EQ(wrap.nulls, nullptr);
}

TEST_F(SourceViewTest, wrapOfADictionaryBorrowsItsIndices) {
  // A null-free dictionary's indices are the wrap's as they are.
  detail::SourceArena arena;
  auto indices = makeIndices({1, 0});
  auto row = velox::BaseVector::wrapInDictionary(
      nullptr,
      indices,
      2,
      makeRowVector({"0"}, {makeFlatVector<float>({1.0f, 2.0f})}));
  velox::DecodedVector decoded(*row);

  const auto wrap = detail::wrapOf(decoded, 2, false, false, arena);

  EXPECT_EQ(wrap.indices, indices->as<int32_t>());
  EXPECT_EQ(wrap.nulls, nullptr);
}

TEST_F(SourceViewTest, wrapOfANullableDictionaryReadsEntryZeroAtNullRows) {
  // Row 1 is null but its dictionary index is 2: the wrap reads entry 0
  // there, and borrows the decode's nulls.
  detail::SourceArena arena;
  auto row = velox::BaseVector::wrapInDictionary(
      velox::allocateNulls(3, pool_.get(), velox::bits::kNotNull),
      makeIndices({1, 2, 0}),
      3,
      makeRowVector({"0"}, {makeFlatVector<float>({1.0f, 2.0f, 3.0f})}));
  row->setNull(1, true);
  velox::DecodedVector decoded(*row);

  const auto wrap = detail::wrapOf(decoded, 3, false, true, arena);

  const std::vector<int32_t> expected{1, 0, 0};
  EXPECT_EQ(std::vector<int32_t>(wrap.indices, wrap.indices + 3), expected);
  EXPECT_EQ(wrap.nulls, decoded.nulls());
}

TEST_F(SourceViewTest, wrapOfAMaybeNullRowWithoutABitmapHasNoNulls) {
  // `hasNull` only says the ROW may have nulls: a decode without a bitmap
  // has none, and its indices pass through as they are.
  detail::SourceArena arena;
  auto indices = makeIndices({1, 0});
  auto row = velox::BaseVector::wrapInDictionary(
      nullptr,
      indices,
      2,
      makeRowVector({"0"}, {makeFlatVector<float>({1.0f, 2.0f})}));
  velox::DecodedVector decoded(*row);

  const auto wrap = detail::wrapOf(decoded, 2, false, true, arena);

  EXPECT_EQ(wrap.indices, indices->as<int32_t>());
  EXPECT_EQ(wrap.nulls, nullptr);
}

TEST_F(SourceViewTest, composeWrapsReadsTheInnerWrapThroughTheOuter) {
  // Outer rows read inner rows 2, null, 0 and 1; inner rows read entries 1, 0
  // and 2 with row 1 null: rows 0 and 2 present, at entries 2 and 1. Null
  // rows read whatever inner entry their index reaches.
  detail::SourceArena arena;
  const std::vector<int32_t> outerIndices{2, 0, 0, 1};
  const std::vector<uint64_t> outerNulls{0b1101};
  const std::vector<int32_t> innerIndices{1, 0, 2};
  const std::vector<uint64_t> innerNulls{0b101};

  const auto wrap = detail::composeWraps(
      {outerIndices.data(), outerNulls.data()},
      4,
      {innerIndices.data(), innerNulls.data()},
      3,
      arena);

  const std::vector<int32_t> expectedIndices{2, 1, 1, 0};
  EXPECT_EQ(
      std::vector<int32_t>(wrap.indices, wrap.indices + 4), expectedIndices);
  ASSERT_NE(wrap.nulls, nullptr);
  EXPECT_EQ(wrap.nulls[0] & 0b1111, 0b0101);
}

TEST_F(SourceViewTest, composeWrapsOverAnEmptyStreamIsTheOuterWrap) {
  // Only null rows can read a stream with no rows: the outer wrap as it is,
  // never reading the inner one.
  detail::SourceArena arena;
  const std::vector<int32_t> outerIndices{0, 0};
  const std::vector<uint64_t> outerNulls{0};

  const auto wrap = detail::composeWraps(
      {outerIndices.data(), outerNulls.data()},
      2,
      {nullptr, nullptr},
      0,
      arena);

  EXPECT_EQ(wrap.indices, outerIndices.data());
  EXPECT_EQ(wrap.nulls, outerNulls.data());
}

TEST_F(SourceViewTest, constantViewDoesNotPointAtDecoderStorage) {
  // The constant path transfers ownership too, and it needs TWO wrappings to
  // test: with one, DecodedVector hands back that wrapper's own null bitmap,
  // which already outlives the decoder -- so the transfer is a no-op and a
  // one-level test would pass even with it removed. Two force Velox to AND the
  // bitmaps together into its own storage, which is what must be copied.
  detail::SourceArena arena;
  auto constant = velox::BaseVector::createConstant(
      velox::REAL(), velox::variant(2.5f), 4, pool_.get());

  auto innerNulls = velox::AlignedBuffer::allocate<bool>(4, pool_.get(), false);
  auto* rawInner = innerNulls->asMutable<uint64_t>();
  for (int32_t i = 0; i < 4; ++i) {
    velox::bits::setNull(rawInner, i, i == 0);
  }
  auto innerIndices = makeIndices(4, [](auto i) { return i; });
  auto inner = velox::BaseVector::wrapInDictionary(
      innerNulls, innerIndices, 4, constant);

  auto outerNulls = velox::AlignedBuffer::allocate<bool>(4, pool_.get(), false);
  auto* rawOuter = outerNulls->asMutable<uint64_t>();
  for (int32_t i = 0; i < 4; ++i) {
    velox::bits::setNull(rawOuter, i, i == 3);
  }
  auto outerIndices = makeIndices(4, [](auto i) { return i; });
  auto outer =
      velox::BaseVector::wrapInDictionary(outerNulls, outerIndices, 4, inner);

  velox::DecodedVector decoded(*outer);
  ASSERT_EQ(decoded.base()->encoding(), velox::VectorEncoding::Simple::CONSTANT)
      << "must still reach the constant path";

  const auto view = detail::sourceViewFromDecoded<float>(decoded, 4, arena);
  ASSERT_NE(view.nulls, nullptr);
  EXPECT_NE(view.nulls, decoded.nulls())
      << "the constant path must own its bitmap too";

  const std::vector<std::optional<float>> expected{
      std::nullopt, 2.5f, 2.5f, std::nullopt};
  EXPECT_EQ(readView(view, 4), expected);
}

} // namespace facebook::a11::encoder
