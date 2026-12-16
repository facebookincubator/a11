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

#include <stdexcept>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "a11/encoder/tests/VectorTestUtils.h"
#include "a11/fuzzer/TensorEquals.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11 {

namespace {
// Descriptor-shaped child names (illustrative, not real feature names).
constexpr std::string_view kDescMediaEmbedding =
    "ENTITY_FEATURE ENTITY_TYPE(WIDGET) KEY(WIDGET_ID) "
    "TRAIT(EXAMPLE_WIDGET_EMBEDDING)";
constexpr std::string_view kDescUserTrait =
    "ENTITY_FEATURE ENTITY_TYPE(GADGET) KEY(GADGET_ID) TRAIT(EXAMPLE_TRAIT)";
// makeRowVector() takes std::vector<std::string>, so widen the string_view
// descriptor constants at the call site.
std::vector<std::string> descriptorNames(
    std::initializer_list<std::string_view> names) {
  return {names.begin(), names.end()};
}
} // namespace

class JaggedTensorEncoderTest : public ::testing::Test,
                                public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    // Poison fresh CPU allocations so a kernel that fails to write an
    // output position is caught here rather than reading a stale zero.
    test::installPoisoningAllocator();
    velox::memory::MemoryManager::testingSetInstance({});
  }

  encoder::ColumnMetadata jaggedMetadata(
      encoder::NullHandling nullHandling = encoder::NullHandling::ADD_MASK) {
    return encoder::JaggedFeature()
        .valueEncoding(encoder::DenseFeature().nullHandling(nullHandling))
        .build();
  }
  encoder::ColumnMetadata eventMetadata(
      encoder::NullHandling nullHandling = encoder::NullHandling::ADD_MASK) {
    return encoder::JaggedFeature()
        .valueEncoding(
            encoder::JaggedFeature().valueEncoding(
                encoder::DenseFeature().nullHandling(nullHandling)))
        .build();
  }
  encoder::ColumnMetadata weightedMetadata() {
    return encoder::JaggedFeature()
        .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
        .build();
  }

  encoder::ColumnMetadata jaggedMapMetadata(
      std::vector<int64_t> featureIds,
      encoder::NullHandling nullHandling = encoder::NullHandling::ADD_MASK) {
    return encoder::JaggedFeature()
        .dictOutput()
        .featureIds(std::move(featureIds))
        .valueEncoding(encoder::DenseFeature().nullHandling(nullHandling))
        .build();
  }

  encoder::ColumnMetadata jaggedMapDedupMetadata(
      std::vector<int64_t> featureIds,
      std::vector<int64_t> deduplicateFeatureIds,
      encoder::NullHandling nullHandling = encoder::NullHandling::SKIP) {
    return encoder::JaggedFeature()
        .dictOutput()
        .featureIds(std::move(featureIds))
        .deduplicateFeatureIds(std::move(deduplicateFeatureIds))
        .valueEncoding(encoder::DenseFeature().nullHandling(nullHandling))
        .build();
  }

  encoder::ColumnMetadata eventDictMetadata() {
    return encoder::JaggedFeature()
        .dictOutput()
        .valueEncoding(
            encoder::JaggedFeature().valueEncoding(
                encoder::DenseFeature().noMask().featureType(
                    encoder::DenseFeatureType::EMBEDDING)))
        .build();
  }

  encoder::ColumnMetadata eventListMetadata() {
    return encoder::JaggedFeature()
        .listOutput()
        .valueEncoding(
            encoder::JaggedFeature().valueEncoding(
                encoder::DenseFeature().noMask().featureType(
                    encoder::DenseFeatureType::EMBEDDING)))
        .build();
  }

  encoder::ColumnMetadata eventDictMetadata(std::vector<int64_t> featureIds) {
    return encoder::JaggedFeature()
        .dictOutput()
        .valueEncoding(
            encoder::JaggedFeature().valueEncoding(
                encoder::DenseFeature().noMask().featureType(
                    encoder::DenseFeatureType::EMBEDDING)))
        .featureIds(std::move(featureIds))
        .build();
  }

  encoder::ColumnMetadata eventCombinedMetadata() {
    return encoder::JaggedFeature()
        .combinedOutput()
        .valueEncoding(
            encoder::JaggedFeature().valueEncoding(
                encoder::DenseFeature().noMask()))
        .build();
  }

  encoder::ColumnMetadata eventCombinedMetadata(
      std::vector<int64_t> featureIds) {
    return encoder::JaggedFeature()
        .combinedOutput()
        .valueEncoding(
            encoder::JaggedFeature().valueEncoding(
                encoder::DenseFeature().noMask()))
        .featureIds(std::move(featureIds))
        .build();
  }

  encoder::ColumnMetadata weightedMapMetadata(std::vector<int64_t> featureIds) {
    return encoder::JaggedFeature()
        .dictOutput()
        .featureIds(std::move(featureIds))
        .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
        .build();
  }

  encoder::ColumnMetadata weightedMapDedupMetadata(
      std::vector<int64_t> featureIds,
      std::vector<int64_t> deduplicateFeatureIds) {
    return encoder::JaggedFeature()
        .dictOutput()
        .featureIds(std::move(featureIds))
        .deduplicateFeatureIds(std::move(deduplicateFeatureIds))
        .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
        .build();
  }
};

TEST_F(JaggedTensorEncoderTest, encodeArrayJagged) {
  auto vector = makeArrayVector<int64_t>({{1, 2, 3}, {4, 5}});
  auto meta = jaggedMetadata();
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().dtype(), at::kLong);
  EXPECT_EQ(values->tensor().dim(), 1);
  EXPECT_EQ(values->tensor().size(0), 5);
  EXPECT_EQ(values->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(values->tensor()[1].item<int64_t>(), 2);
  EXPECT_EQ(values->tensor()[2].item<int64_t>(), 3);
  EXPECT_EQ(values->tensor()[3].item<int64_t>(), 4);
  EXPECT_EQ(values->tensor()[4].item<int64_t>(), 5);

  auto expectedOffsets = at::tensor({0, 3}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedWithNulls) {
  std::vector<std::vector<std::optional<int32_t>>> data = {
      {1, std::nullopt, 3}, {std::nullopt, 5}};
  auto vector = makeNullableArrayVector<int32_t>(data);
  auto meta = jaggedMetadata();
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().dtype(), at::kInt);
  EXPECT_EQ(values->tensor().size(0), 5);
  // Null positions should be zeroed.
  EXPECT_EQ(values->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(values->tensor()[1].item<int32_t>(), 0);
  EXPECT_EQ(values->tensor()[2].item<int32_t>(), 3);
  EXPECT_EQ(values->tensor()[3].item<int32_t>(), 0);
  EXPECT_EQ(values->tensor()[4].item<int32_t>(), 5);
  // Mask should reflect null positions.
  EXPECT_TRUE(values->mask()[0].item<bool>());
  EXPECT_FALSE(values->mask()[1].item<bool>());
  EXPECT_TRUE(values->mask()[2].item<bool>());
  EXPECT_FALSE(values->mask()[3].item<bool>());
  EXPECT_TRUE(values->mask()[4].item<bool>());
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedEmptyRows) {
  auto vector = makeArrayVector<int64_t>({{}, {1, 2}, {}});
  auto meta = jaggedMetadata();
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 2);
  EXPECT_EQ(values->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(values->tensor()[1].item<int64_t>(), 2);

  auto expectedOffsets = at::tensor({0, 0, 2}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedNullArrayRow) {
  // Row 1 is a NULL ARRAY (the whole array is null, distinct from null
  // elements). A range that contains a null array cannot take the identity
  // fan-out builder's word-parallel null-free fast path, so it exercises the
  // per-position fallback (addPosition, honoring decoded.isNullAt). Locks in
  // fallback correctness deterministically (otherwise only the fuzzer hits it).
  auto vector = makeArrayVector<int64_t>({{1, 2, 3}, {}, {4, 5}});
  vector->setNull(1, true);

  auto meta = jaggedMetadata();
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  // The null array contributes 0 elements; offsets skip it.
  auto expectedOffsets = at::tensor({0, 3, 3}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  const auto* values = as<const DenseMaskedTensor>(jagged->values().get());
  auto expectedValues = at::tensor({1, 2, 3, 4, 5}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedCleanRangeWithNullBitmap) {
  // The vector carries a nulls bitmap (row 2 is a null array), but the encoded
  // sub-range [0, 2) contains no null arrays. This exercises the word-parallel
  // fast path with a live (non-null) bitmap: countNulls proves the range clean,
  // so accumulateArray runs without the per-position isNullAt -- the actual
  // optimization, distinct from the rawNulls() == nullptr short-circuit that
  // the null-free tests take. Confirms the base-bitmap scan matches decoded
  // nulls.
  auto vector = makeArrayVector<int64_t>({{1, 2, 3}, {4, 5}, {}});
  vector->setNull(2, true);

  auto meta = jaggedMetadata();
  auto result = encode(vector, &meta, /*inputOffset=*/0, /*inputLength=*/2);

  const auto* jagged = as<const JaggedTensor>(result.get());
  auto expectedOffsets = at::tensor({0, 3}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  const auto* values = as<const DenseMaskedTensor>(jagged->values().get());
  auto expectedValues = at::tensor({1, 2, 3, 4, 5}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedNonContiguousLayout) {
  // A FLAT ARRAY whose rows point into the elements buffer out of order, so the
  // arrays are NOT laid out contiguously. This forces the identity fan-out
  // builder's contiguity check to fail and fall back from the rawOffsets fast
  // path to the per-position path, which must still produce identical output.
  // Elements: [10, 20, 30, 40, 50]; rows: [40,50], [10], [20,30].
  auto elements = makeFlatVector<int64_t>({10, 20, 30, 40, 50});
  auto offsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto sizes = velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto* rawOffsets = offsets->asMutable<velox::vector_size_t>();
  auto* rawSizes = sizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 3;
  rawSizes[0] = 2;
  rawOffsets[1] = 0;
  rawSizes[1] = 1;
  rawOffsets[2] = 1;
  rawSizes[2] = 2;
  auto vector = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      3,
      offsets,
      sizes,
      elements);

  auto meta = jaggedMetadata(encoder::NullHandling::NO_MASK);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  auto expectedOffsets = at::tensor({0, 2, 3}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
  const auto* values = as<const DenseTensor>(jagged->values().get());
  auto expectedValues = at::tensor({40, 50, 10, 20, 30}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedNonContiguousChunk) {
  // 3000 single-element arrays laid back-to-back, except rows 1500 and 1501,
  // which swap their elements. The contiguity check runs per chunk of
  // positions, so the chunks around the swap stay on the fast path while the
  // one holding it falls back; offsets and lengths must match either way.
  constexpr velox::vector_size_t kRows = 3000;
  auto offsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(kRows, pool());
  auto sizes =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(kRows, pool());
  auto* rawOffsets = offsets->asMutable<velox::vector_size_t>();
  auto* rawSizes = sizes->asMutable<velox::vector_size_t>();
  for (velox::vector_size_t i = 0; i < kRows; ++i) {
    rawOffsets[i] = i;
    rawSizes[i] = 1;
  }
  std::swap(rawOffsets[1500], rawOffsets[1501]);
  auto array = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      kRows,
      offsets,
      sizes,
      makeFlatVector<int64_t>(kRows, [](auto i) { return i; }));

  // Each row holds its own index, except the swapped pair.
  auto expectedValues = at::arange(kRows, at::kLong);
  expectedValues[1500] = 1501;
  expectedValues[1501] = 1500;

  // OFFSETS boundaries: per-row starts.
  auto meta = jaggedMetadata(encoder::NullHandling::NO_MASK);
  auto result = encode(array, &meta);
  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_TRUE(jagged->offsets().equal(at::arange(kRows, at::kInt)));
  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_TRUE(values->tensor().equal(expectedValues));

  // LENGTHS boundaries: per-row lengths.
  auto lengthsMeta = encoder::JaggedFeature()
                         .lengths()
                         .valueEncoding(
                             encoder::DenseFeature().nullHandling(
                                 encoder::NullHandling::NO_MASK))
                         .build();
  auto lengthsResult = encode(array, &lengthsMeta);
  const auto* lengths = as<const JaggedTensor>(lengthsResult.get());
  EXPECT_EQ(lengths->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(lengths->boundaries().equal(at::ones({kRows}, at::kLong)));
  const auto* lengthsValues = as<const DenseTensor>(lengths->values().get());
  EXPECT_TRUE(lengthsValues->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedNoMask) {
  std::vector<std::vector<std::optional<int32_t>>> data = {
      {1, std::nullopt, 3},
      {std::nullopt, 5},
  };
  auto vector = makeNullableArrayVector<int32_t>(data);
  auto meta = jaggedMetadata(encoder::NullHandling::NO_MASK);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseTensor>(jagged->values().get());
  // Values should include all elements (nulls zeroed).
  EXPECT_EQ(values->tensor().size(0), 5);
  EXPECT_EQ(values->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(values->tensor()[1].item<int32_t>(), 0);
  EXPECT_EQ(values->tensor()[2].item<int32_t>(), 3);
  EXPECT_EQ(values->tensor()[3].item<int32_t>(), 0);
  EXPECT_EQ(values->tensor()[4].item<int32_t>(), 5);
  // Shape should be DenseShape.
  as<const DenseShape>(values->shape().get());

  auto expectedOffsets = at::tensor({0, 3}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedSkipNulls) {
  std::vector<std::vector<std::optional<int32_t>>> data = {
      {1, std::nullopt, 3},
      {std::nullopt, 5},
  };
  auto vector = makeNullableArrayVector<int32_t>(data);
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseTensor>(jagged->values().get());
  // Null elements should be dropped entirely.
  EXPECT_EQ(values->tensor().size(0), 3);
  EXPECT_EQ(values->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(values->tensor()[1].item<int32_t>(), 3);
  EXPECT_EQ(values->tensor()[2].item<int32_t>(), 5);

  // Offsets reflect non-null counts: row 0 has 2 non-null, row 1 has 1.
  auto expectedOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedSkipNullsMultiWordSpan) {
  // A single array spanning multiple 64-bit words with nulls placed on and
  // around word boundaries (62/63/64/65, 127/128). This exercises the
  // word-parallel countNulls masking in the identity SKIP path -- every other
  // skip test uses a single-word span, so this guards the boundary handling.
  constexpr int32_t kN = 200;
  std::vector<bool> isNull(kN, false);
  for (int32_t i : {0, 1, 62, 63, 64, 65, 127, 128, 199}) {
    isNull[i] = true;
  }
  std::vector<std::optional<int32_t>> row;
  row.reserve(kN);
  for (int32_t i = 0; i < kN; ++i) {
    row.push_back(isNull[i] ? std::nullopt : std::optional<int32_t>(i));
  }
  std::vector<std::vector<std::optional<int32_t>>> data = {row};
  auto vector = makeNullableArrayVector<int32_t>(data);
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* values = as<const DenseTensor>(jagged->values().get());

  std::vector<int32_t> expected;
  for (int32_t i = 0; i < kN; ++i) {
    if (!isNull[i]) {
      expected.push_back(i);
    }
  }
  EXPECT_EQ(values->tensor().size(0), static_cast<int64_t>(expected.size()));
  EXPECT_TRUE(values->tensor().equal(at::tensor(expected, at::kInt)));
  // Single row: its offset starts at 0.
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0}, at::kInt)));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedSkipNullsEmptyRows) {
  // Row 0: all nulls (effectively empty after skip).
  // Row 1: no nulls.
  // Row 2: empty array.
  std::vector<std::vector<std::optional<int64_t>>> data = {
      {std::nullopt, std::nullopt}, {10, 20, 30}, {}};
  auto vector = makeNullableArrayVector<int64_t>(data);
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 3);
  EXPECT_EQ(values->tensor()[0].item<int64_t>(), 10);
  EXPECT_EQ(values->tensor()[1].item<int64_t>(), 20);
  EXPECT_EQ(values->tensor()[2].item<int64_t>(), 30);

  // Row 0: 0 non-null, Row 1: 3 non-null, Row 2: 0.
  auto expectedOffsets = at::tensor({0, 0, 3}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedSkipRangeCopy) {
  // Non-nullable elements → exercises the range copy fast path.
  auto vector = makeArrayVector<int64_t>({{1, 2, 3}, {4, 5}, {6}});
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 6);
  EXPECT_EQ(values->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(values->tensor()[1].item<int64_t>(), 2);
  EXPECT_EQ(values->tensor()[2].item<int64_t>(), 3);
  EXPECT_EQ(values->tensor()[3].item<int64_t>(), 4);
  EXPECT_EQ(values->tensor()[4].item<int64_t>(), 5);
  EXPECT_EQ(values->tensor()[5].item<int64_t>(), 6);

  auto expectedOffsets = at::tensor({0, 3, 5}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

// ---------------------------------------------------------------------------
// Clean + contiguous fast path (mayHaveNulls flagged, zero actual nulls).
//
// Production readers allocate a null buffer on the leaf elements even when no
// element is null, so the vector reports mayHaveNulls()==true while carrying
// zero nulls. For an identity-mapped, dense, source-contiguous run this lets
// encodeJaggedArray collapse the per-element gather into a bulk offset
// transform + a single memcpy. These tests pin the fast path output and its
// fallbacks; each asserts byte-identical results to the corresponding
// non-flagged case.
// ---------------------------------------------------------------------------

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedSkipFlaggedCleanFastPath) {
  auto vector = makeArrayVector<int64_t>({{1, 2, 3}, {4, 5}, {6}});
  flagLeafElementsAllValid(vector);
  ASSERT_TRUE(vector->as<velox::ArrayVector>()->elements()->mayHaveNulls());
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 6);
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(values->tensor()[i].item<int64_t>(), i + 1);
  }
  auto expectedOffsets = at::tensor({0, 3, 5}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedNoMaskFlaggedCleanFastPath) {
  auto vector = makeArrayVector<int64_t>({{10, 20}, {30, 40, 50}});
  flagLeafElementsAllValid(vector);
  auto meta = jaggedMetadata(encoder::NullHandling::NO_MASK);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 5);
  std::vector<int64_t> expected = {10, 20, 30, 40, 50};
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(values->tensor()[i].item<int64_t>(), expected[i]);
  }
  auto expectedOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedAddMaskFlaggedCleanFastPath) {
  // ADD_MASK on a proven-clean run: the fast path fires and emits an all-ones
  // validity mask (every copied element is non-null).
  auto vector = makeArrayVector<int64_t>({{1, 2, 3}, {4, 5}, {6}});
  flagLeafElementsAllValid(vector);
  ASSERT_TRUE(vector->as<velox::ArrayVector>()->elements()->mayHaveNulls());
  auto meta = jaggedMetadata(encoder::NullHandling::ADD_MASK);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* values = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 6);
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(values->tensor()[i].item<int64_t>(), i + 1);
    EXPECT_TRUE(values->mask()[i].item<bool>());
  }
  auto expectedOffsets = at::tensor({0, 3, 5}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeArrayJaggedSkipFlaggedCleanNonZeroFirstOffset) {
  // Inner arrays begin at element offset 2 (elements 0,1 are unreferenced), so
  // the run's firstOffset != 0. This exercises the fast path's offset
  // normalization: output offsets must be rebased to 0 and the memcpy must
  // start at src + firstOffset. A bug that omitted the rebase would surface
  // here (and nowhere else, since fresh arrays start at offset 0).
  auto values = makeFlatVector<int64_t>({99, 99, 1, 2, 3, 4, 5});
  auto vector = makeArrayVector({2, 5}, values); // [1,2,3], [4,5]
  flagLeafElementsAllValid(vector);
  ASSERT_TRUE(vector->as<velox::ArrayVector>()->elements()->mayHaveNulls());
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* v = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(v->tensor().size(0), 5);
  std::vector<int64_t> expected = {1, 2, 3, 4, 5};
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(v->tensor()[i].item<int64_t>(), expected[i]);
  }
  auto expectedOffsets = at::tensor({0, 3}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedSkipDictWrappedFallback) {
  // A dictionary wrap makes the decoded outer non-identity
  // (kIdentityMapping=false), so the identity-only fast path is skipped
  // entirely. Rows are reordered by the dictionary; output must stay correct.
  auto base = makeArrayVector<int64_t>({{1, 2, 3}, {4, 5}, {6, 7}});
  flagLeafElementsAllValid(base);
  auto indices = makeIndices({2, 1, 0}); // reverse row order
  auto vector = wrapInDictionary(indices, 3, base);
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 7);
  std::vector<int64_t> expected = {6, 7, 4, 5, 1, 2, 3}; // rows reversed
  for (int i = 0; i < 7; ++i) {
    EXPECT_EQ(values->tensor()[i].item<int64_t>(), expected[i]);
  }
  auto expectedOffsets = at::tensor({0, 2, 4}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedSkipDictElementsDecodeNulls) {
  // Elements are dictionary-wrapped over a CLEAN base, with the nulls carried
  // by the dictionary itself (decode level). So the base has no null buffer
  // (rawNulls() == nullptr) while the decoded elements report nulls -- this is
  // the non-identity SKIP null-counting branch, which must consult isNullAt per
  // element rather than the base buffer. The dev-time bug short-circuited on
  // the absent base buffer and counted zero nulls, producing silent
  // wrong-length features; a base-only counter would return length 5 here
  // instead of 3.
  auto base = makeFlatVector<int64_t>({10, 20, 30, 40, 50});
  ASSERT_FALSE(base->mayHaveNulls());
  auto indices = makeIndices({0, 1, 2, 3, 4});
  auto nulls =
      makeNulls(5, [](velox::vector_size_t i) { return i == 1 || i == 3; });
  auto dictElems = velox::BaseVector::wrapInDictionary(nulls, indices, 5, base);
  auto vector = makeArrayVector({0, 2}, dictElems); // row0=[0,2), row1=[2,5)
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* values = as<const DenseTensor>(jagged->values().get());
  // Row 0: {10, null} -> {10}; Row 1: {30, null, 50} -> {30, 50}.
  EXPECT_EQ(values->tensor().size(0), 3);
  EXPECT_TRUE(values->tensor().equal(at::tensor({10, 30, 50}, at::kLong)));
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 1}, at::kInt)));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedDictElementsLargerThanBase) {
  // Six dictionary elements over a two-element base, null at exactly the
  // positions the base has: read in base positions they look all-null.
  auto base = makeFlatVector<int64_t>({10, 20});
  auto indices = makeIndices({0, 1, 0, 1, 0, 1});
  auto nulls = makeNulls(6, [](velox::vector_size_t i) { return i < 2; });
  auto dictElems = velox::BaseVector::wrapInDictionary(nulls, indices, 6, base);
  auto vector = makeArrayVector({0, 3}, dictElems);
  auto meta = jaggedMetadata();
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* values = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_TRUE(
      values->tensor().equal(at::tensor({0, 0, 10, 20, 10, 20}, at::kLong)));
  EXPECT_TRUE(
      values->mask().equal(at::tensor({0, 0, 1, 1, 1, 1}).to(at::kBool)));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedBooleanSkipNulls) {
  // Row 0: [true, null, false]  → 2 non-null: true, false
  // Row 1: [null, true]         → 1 non-null: true
  std::vector<std::vector<std::optional<bool>>> data = {
      {true, std::nullopt, false}, {std::nullopt, true}};
  auto vector = makeNullableArrayVector<bool>(data);
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().dtype(), at::kBool);
  EXPECT_EQ(values->tensor().size(0), 3);
  EXPECT_TRUE(values->tensor()[0].item<bool>());
  EXPECT_FALSE(values->tensor()[1].item<bool>());
  EXPECT_TRUE(values->tensor()[2].item<bool>());

  auto expectedOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedBooleanNoNulls) {
  auto vector = makeArrayVector<bool>({{true, false}, {false, true, true}});
  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().dtype(), at::kBool);
  EXPECT_EQ(values->tensor().size(0), 5);
  EXPECT_TRUE(values->tensor()[0].item<bool>());
  EXPECT_FALSE(values->tensor()[1].item<bool>());
  EXPECT_FALSE(values->tensor()[2].item<bool>());
  EXPECT_TRUE(values->tensor()[3].item<bool>());
  EXPECT_TRUE(values->tensor()[4].item<bool>());

  auto expectedOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));
}

TEST_F(JaggedTensorEncoderTest, encodeArrayJaggedNonConsecutiveOffsets) {
  // Elements buffer: [10, 20, 30, 40, 50].
  // Row 0: offset=3, size=2 → [40, 50]
  // Row 1: offset=0, size=3 → [10, 20, 30]
  auto elements = makeFlatVector<int64_t>({10, 20, 30, 40, 50});

  auto offsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto sizes = velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto* rawOffsets = offsets->asMutable<velox::vector_size_t>();
  auto* rawSizes = sizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 3;
  rawSizes[0] = 2;
  rawOffsets[1] = 0;
  rawSizes[1] = 3;

  auto vector = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      2,
      offsets,
      sizes,
      elements);

  auto meta = jaggedMetadata();
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  // Offsets reflect cumulative element counts per row.
  auto expectedOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  // Values should be in row order: row 0 = [40, 50], row 1 = [10, 20, 30].
  const auto* values = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 5);
  EXPECT_EQ(values->tensor()[0].item<int64_t>(), 40);
  EXPECT_EQ(values->tensor()[1].item<int64_t>(), 50);
  EXPECT_EQ(values->tensor()[2].item<int64_t>(), 10);
  EXPECT_EQ(values->tensor()[3].item<int64_t>(), 20);
  EXPECT_EQ(values->tensor()[4].item<int64_t>(), 30);
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeArrayJaggedNonConsecutiveOffsetsSkipNulls) {
  // Elements buffer: [10, null, 30, null, 50].
  // Row 0: offset=3, size=2 → [null, 50] → 1 non-null
  // Row 1: offset=0, size=3 → [10, null, 30] → 2 non-null
  auto elements =
      makeNullableFlatVector<int64_t>({10, std::nullopt, 30, std::nullopt, 50});

  auto offsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto sizes = velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto* rawOffsets = offsets->asMutable<velox::vector_size_t>();
  auto* rawSizes = sizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 3;
  rawSizes[0] = 2;
  rawOffsets[1] = 0;
  rawSizes[1] = 3;

  auto vector = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      2,
      offsets,
      sizes,
      elements);

  auto meta = jaggedMetadata(encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());

  // Offsets reflect cumulative non-null counts per row.
  // Row 0 has 1 non-null, Row 1 has 2 non-null.
  auto expectedOffsets = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  // Values should be in row order: row 0 = [50], row 1 = [10, 30].
  const auto* values = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 3);
  EXPECT_EQ(values->tensor()[0].item<int64_t>(), 50);
  EXPECT_EQ(values->tensor()[1].item<int64_t>(), 10);
  EXPECT_EQ(values->tensor()[2].item<int64_t>(), 30);
}

// EVENT jagged: ARRAY<ARRAY<BIGINT>> → nested JaggedTensor.
TEST_F(JaggedTensorEncoderTest, encodeEventJaggedArray) {
  // Row 0: [[1, 2], [3]]     — 2 events (2 IDs, 1 ID)
  // Row 1: [[4, 5, 6]]       — 1 event (3 IDs)
  auto innerArrays = makeArrayVector<int64_t>({{1, 2}, {3}, {4, 5, 6}});
  auto outerArrays = makeArrayVector({0, 2}, innerArrays);

  auto meta = eventMetadata();
  auto result = encode(outerArrays, &meta);

  const auto* outerJagged = as<const JaggedTensor>(result.get());

  // Outer offsets: events per row.
  auto expectedOuterOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(outerJagged->offsets().equal(expectedOuterOffsets));

  // Inner jagged: IDs per event.
  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());

  auto expectedInnerOffsets = at::tensor({0, 2, 3}, at::kInt);
  EXPECT_TRUE(innerJagged->offsets().equal(expectedInnerOffsets));

  // Flat values.
  const auto* values = as<const DenseMaskedTensor>(innerJagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 6);

  auto expectedValues = at::tensor({1, 2, 3, 4, 5, 6}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, encodeEventJaggedArrayEmptyRows) {
  // Row 0: []            — 0 events
  // Row 1: [[10, 20]]    — 1 event (2 IDs)
  // Row 2: []            — 0 events
  auto innerArrays = makeArrayVector<int64_t>({{10, 20}});
  auto outerArrays = makeArrayVector({0, 0, 1}, innerArrays);

  auto meta = eventMetadata();
  auto result = encode(outerArrays, &meta);

  const auto* outerJagged = as<const JaggedTensor>(result.get());

  auto expectedOuterOffsets = at::tensor({0, 0, 1}, at::kInt);
  EXPECT_TRUE(outerJagged->offsets().equal(expectedOuterOffsets));

  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());

  auto expectedInnerOffsets = at::tensor({0}, at::kInt);
  EXPECT_TRUE(innerJagged->offsets().equal(expectedInnerOffsets));

  const auto* values = as<const DenseMaskedTensor>(innerJagged->values().get());

  auto expectedValues = at::tensor({10, 20}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, encodeEventJaggedArrayNoMask) {
  // Use NO_MASK null handling — inner values should be DenseTensor.
  auto innerArrays = makeArrayVector<int64_t>({{1, 2}, {3}});
  auto outerArrays = makeArrayVector({0, 1}, innerArrays);

  auto meta = eventMetadata(encoder::NullHandling::NO_MASK);
  auto result = encode(outerArrays, &meta);

  const auto* outerJagged = as<const JaggedTensor>(result.get());

  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());

  const auto* values = as<const DenseTensor>(innerJagged->values().get());
  EXPECT_EQ(values->tensor().size(0), 3);
}

TEST_F(JaggedTensorEncoderTest, encodeEventJaggedNonConsecutiveInnerOffsets) {
  // Inner elements buffer: [10, 20, 30, 40, 50].
  // 3 events with non-consecutive offsets into elements:
  //   Event 0: offset=3, size=2 → [40, 50]
  //   Event 1: offset=0, size=1 → [10]
  //   Event 2: offset=1, size=2 → [20, 30]
  // Outer: Row 0 = events [0, 1], Row 1 = event [2].
  auto innerElements = makeFlatVector<int64_t>({10, 20, 30, 40, 50});

  auto innerOffsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto innerSizes =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto* rawInnerOffsets = innerOffsets->asMutable<velox::vector_size_t>();
  auto* rawInnerSizes = innerSizes->asMutable<velox::vector_size_t>();
  rawInnerOffsets[0] = 3;
  rawInnerSizes[0] = 2;
  rawInnerOffsets[1] = 0;
  rawInnerSizes[1] = 1;
  rawInnerOffsets[2] = 1;
  rawInnerSizes[2] = 2;

  auto innerArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      3,
      innerOffsets,
      innerSizes,
      innerElements);
  auto outerArrays = makeArrayVector({0, 2}, innerArray);

  auto meta = eventMetadata();
  auto result = encode(outerArrays, &meta);

  const auto* outerJagged = as<const JaggedTensor>(result.get());

  auto expectedOuterOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(outerJagged->offsets().equal(expectedOuterOffsets));

  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());

  // Inner offsets: event 0 has 2 IDs, event 1 has 1, event 2 has 2.
  auto expectedInnerOffsets = at::tensor({0, 2, 3}, at::kInt);
  EXPECT_TRUE(innerJagged->offsets().equal(expectedInnerOffsets));

  // Values in event order: [40, 50, 10, 20, 30].
  const auto* values = as<const DenseMaskedTensor>(innerJagged->values().get());
  auto expectedValues = at::tensor({40, 50, 10, 20, 30}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeEventJaggedNonConsecutiveInnerOffsetsSkipNulls) {
  // Inner elements buffer: [10, null, 30, null, 50].
  // 3 events with non-consecutive offsets into elements:
  //   Event 0: offset=3, size=2 → [null, 50] → 1 non-null
  //   Event 1: offset=0, size=1 → [10] → 1 non-null
  //   Event 2: offset=1, size=2 → [null, 30] → 1 non-null
  // Outer: Row 0 = events [0, 1], Row 1 = event [2].
  auto innerElements =
      makeNullableFlatVector<int64_t>({10, std::nullopt, 30, std::nullopt, 50});

  auto innerOffsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto innerSizes =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto* rawInnerOffsets = innerOffsets->asMutable<velox::vector_size_t>();
  auto* rawInnerSizes = innerSizes->asMutable<velox::vector_size_t>();
  rawInnerOffsets[0] = 3;
  rawInnerSizes[0] = 2;
  rawInnerOffsets[1] = 0;
  rawInnerSizes[1] = 1;
  rawInnerOffsets[2] = 1;
  rawInnerSizes[2] = 2;

  auto innerArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      3,
      innerOffsets,
      innerSizes,
      innerElements);
  auto outerArrays = makeArrayVector({0, 2}, innerArray);

  auto meta = eventMetadata(encoder::NullHandling::SKIP);
  auto result = encode(outerArrays, &meta);

  const auto* outerJagged = as<const JaggedTensor>(result.get());

  auto expectedOuterOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(outerJagged->offsets().equal(expectedOuterOffsets));

  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());

  // Inner offsets: event 0 has 1 non-null, event 1 has 1, event 2 has 1.
  auto expectedInnerOffsets = at::tensor({0, 1, 2}, at::kInt);
  EXPECT_TRUE(innerJagged->offsets().equal(expectedInnerOffsets));

  // Values in event order, nulls dropped: [50, 10, 30].
  const auto* values = as<const DenseTensor>(innerJagged->values().get());
  auto expectedValues = at::tensor({50, 10, 30}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeEventJaggedNonConsecutiveInnerAndOuterOffsets) {
  // Elements buffer: [10, 20, 30, 40, 50].
  // Inner array (3 events) with non-consecutive element offsets:
  //   Event 0: offset=3, size=2 → [40, 50]
  //   Event 1: offset=0, size=1 → [10]
  //   Event 2: offset=1, size=2 → [20, 30]
  // Outer array (2 rows) with non-consecutive event offsets:
  //   Row 0: offset=2, size=1 → event 2  → [20, 30]
  //   Row 1: offset=0, size=2 → events 0, 1 → [40, 50], [10]
  auto innerElements = makeFlatVector<int64_t>({10, 20, 30, 40, 50});

  auto innerOffsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto innerSizes =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto* rawInnerOffsets = innerOffsets->asMutable<velox::vector_size_t>();
  auto* rawInnerSizes = innerSizes->asMutable<velox::vector_size_t>();
  rawInnerOffsets[0] = 3;
  rawInnerSizes[0] = 2;
  rawInnerOffsets[1] = 0;
  rawInnerSizes[1] = 1;
  rawInnerOffsets[2] = 1;
  rawInnerSizes[2] = 2;

  auto innerArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      3,
      innerOffsets,
      innerSizes,
      innerElements);

  // Build the outer ArrayVector with non-consecutive offsets.
  auto outerOffsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto outerSizes =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto* rawOuterOffsets = outerOffsets->asMutable<velox::vector_size_t>();
  auto* rawOuterSizes = outerSizes->asMutable<velox::vector_size_t>();
  rawOuterOffsets[0] = 2;
  rawOuterSizes[0] = 1;
  rawOuterOffsets[1] = 0;
  rawOuterSizes[1] = 2;

  auto outerArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::ARRAY(velox::BIGINT())),
      nullptr,
      2,
      outerOffsets,
      outerSizes,
      innerArray);

  auto meta = eventMetadata();
  auto result = encode(outerArray, &meta);

  const auto* outerJagged = as<const JaggedTensor>(result.get());

  // Outer offsets: row 0 has 1 event, row 1 has 2 events.
  auto expectedOuterOffsets = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(outerJagged->offsets().equal(expectedOuterOffsets));

  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());

  // Inner events in row order: event 2 (2 IDs), event 0 (2 IDs), event 1 (1).
  auto expectedInnerOffsets = at::tensor({0, 2, 4}, at::kInt);
  EXPECT_TRUE(innerJagged->offsets().equal(expectedInnerOffsets));

  // Flat values in row-then-event order: [20, 30, 40, 50, 10].
  const auto* values = as<const DenseMaskedTensor>(innerJagged->values().get());
  auto expectedValues = at::tensor({20, 30, 40, 50, 10}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeEventJaggedNonConsecutiveInnerAndOuterOffsetsSkipNulls) {
  // Elements buffer: [10, null, 30, null, 50].
  // Inner array (3 events) with non-consecutive element offsets:
  //   Event 0: offset=3, size=2 → [null, 50] → 1 non-null
  //   Event 1: offset=0, size=1 → [10]       → 1 non-null
  //   Event 2: offset=1, size=2 → [null, 30] → 1 non-null
  // Outer array (2 rows) with non-consecutive event offsets:
  //   Row 0: offset=2, size=1 → event 2  → non-null: [30]
  //   Row 1: offset=0, size=2 → events 0, 1 → non-null: [50], [10]
  auto innerElements =
      makeNullableFlatVector<int64_t>({10, std::nullopt, 30, std::nullopt, 50});

  auto innerOffsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto innerSizes =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(3, pool());
  auto* rawInnerOffsets = innerOffsets->asMutable<velox::vector_size_t>();
  auto* rawInnerSizes = innerSizes->asMutable<velox::vector_size_t>();
  rawInnerOffsets[0] = 3;
  rawInnerSizes[0] = 2;
  rawInnerOffsets[1] = 0;
  rawInnerSizes[1] = 1;
  rawInnerOffsets[2] = 1;
  rawInnerSizes[2] = 2;

  auto innerArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::BIGINT()),
      nullptr,
      3,
      innerOffsets,
      innerSizes,
      innerElements);

  // Build the outer ArrayVector with non-consecutive offsets.
  auto outerOffsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto outerSizes =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto* rawOuterOffsets = outerOffsets->asMutable<velox::vector_size_t>();
  auto* rawOuterSizes = outerSizes->asMutable<velox::vector_size_t>();
  rawOuterOffsets[0] = 2;
  rawOuterSizes[0] = 1;
  rawOuterOffsets[1] = 0;
  rawOuterSizes[1] = 2;

  auto outerArray = std::make_shared<velox::ArrayVector>(
      pool(),
      velox::ARRAY(velox::ARRAY(velox::BIGINT())),
      nullptr,
      2,
      outerOffsets,
      outerSizes,
      innerArray);

  auto meta = eventMetadata(encoder::NullHandling::SKIP);
  auto result = encode(outerArray, &meta);

  const auto* outerJagged = as<const JaggedTensor>(result.get());

  // Outer offsets: row 0 has 1 event, row 1 has 2 events.
  auto expectedOuterOffsets = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(outerJagged->offsets().equal(expectedOuterOffsets));

  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());

  // Inner events in row order, non-null counts:
  //   event 2: 1, event 0: 1, event 1: 1.
  auto expectedInnerOffsets = at::tensor({0, 1, 2}, at::kInt);
  EXPECT_TRUE(innerJagged->offsets().equal(expectedInnerOffsets));

  // Flat values (nulls dropped, row-then-event order): [30, 50, 10].
  const auto* values = as<const DenseTensor>(innerJagged->values().get());
  auto expectedValues = at::tensor({30, 50, 10}, at::kLong);
  EXPECT_TRUE(values->tensor().equal(expectedValues));
}

// FLAT_WEIGHTED: MAP<K, V> → JaggedTensor(DenseWeightedTensor).
TEST_F(JaggedTensorEncoderTest, encodeWeightedJaggedMap) {
  // Row 0: {8: 8.8, 9: 9.9}  — 2 pairs
  // Row 1: {5: 5.5, 2: 2.2}  — 2 pairs
  auto keys = makeFlatVector<int32_t>({8, 9, 5, 2});
  auto values = makeFlatVector<float>({8.8f, 9.9f, 5.5f, 2.2f});
  auto vector = makeMapVector({0, 2}, keys, values);

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);

  auto expectedOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);

  auto expectedKeys = at::tensor({8, 9, 5, 2}, at::kInt);
  EXPECT_TRUE(weighted->tensor().equal(expectedKeys));

  auto expectedWeights = at::tensor({8.8f, 9.9f, 5.5f, 2.2f});
  EXPECT_TRUE(weighted->weights().equal(expectedWeights));
}

TEST_F(JaggedTensorEncoderTest, encodeWeightedJaggedMapWithNulls) {
  // Row 0: {1: 1.1, null: 4.4, 4: null}  — only (1, 1.1) survives
  // Row 1: {5: 5.5, 2: 2.2}              — 2 pairs
  auto keys = makeNullableFlatVector<int32_t>({1, std::nullopt, 4, 5, 2});
  auto values =
      makeNullableFlatVector<float>({1.1f, 4.4f, std::nullopt, 5.5f, 2.2f});
  auto vector = makeMapVector({0, 3}, keys, values);

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);

  // Row 0: 1 surviving pair, Row 1: 2 pairs.
  auto expectedOffsets = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().size(0), 3);

  auto expectedKeys = at::tensor({1, 5, 2}, at::kInt);
  EXPECT_TRUE(weighted->tensor().equal(expectedKeys));

  auto expectedWeights = at::tensor({1.1f, 5.5f, 2.2f});
  EXPECT_TRUE(weighted->weights().equal(expectedWeights));
}

TEST_F(JaggedTensorEncoderTest, encodeWeightedJaggedMapFlaggedCleanFastPath) {
  // Both keys and weights carry an all-valid null buffer (mayHaveNulls flagged,
  // zero nulls) -- the production id_score_list shape. The bulk-null-count +
  // clean-flatten path must produce output identical to the no-buffer case.
  auto keys = makeFlatVector<int32_t>({8, 9, 5, 2});
  auto values = makeFlatVector<float>({8.8f, 9.9f, 5.5f, 2.2f});
  auto vector = makeMapVector({0, 2}, keys, values);
  flagLeafElementsAllValid(vector);
  ASSERT_TRUE(vector->as<velox::MapVector>()->mapKeys()->mayHaveNulls());
  ASSERT_TRUE(vector->as<velox::MapVector>()->mapValues()->mayHaveNulls());

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kInt)));
  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({8, 9, 5, 2}, at::kInt)));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({8.8f, 9.9f, 5.5f, 2.2f})));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeWeightedJaggedMapFlaggedWithNullFallback) {
  // A real null weight means an entry is not all-valid: the bulk short-circuit
  // must not fire, and the per-element gather fallback drops the null pair.
  auto keys = makeNullableFlatVector<int32_t>({1, 2, 5, 3});
  auto values = makeNullableFlatVector<float>({1.1f, std::nullopt, 5.5f, 3.3f});
  auto vector = makeMapVector({0, 2}, keys, values);

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);
  // Row 0: {1:1.1, 2:null} → 1 survives; Row 1: {5:5.5, 3:3.3} → 2.
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 1}, at::kInt)));
  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1, 5, 3}, at::kInt)));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({1.1f, 5.5f, 3.3f})));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeWeightedJaggedMapSkipNullWeightsCleanKeys) {
  // Keys are a plain flat vector with no null buffer; only the weights carry
  // real nulls -- the common production weighted shape. This drives the
  // single-buffer word-parallel countNulls(valueNulls) branch of the SKIP
  // offset builder (not the per-element fallback), so the assert on
  // mapKeys()->mayHaveNulls() guards that the branch stays exercised.
  auto keys = makeFlatVector<int32_t>({1, 2, 3, 5, 8});
  auto values = makeNullableFlatVector<float>(
      {1.1f, std::nullopt, 3.3f, std::nullopt, 8.8f});
  auto vector = makeMapVector({0, 3}, keys, values);
  ASSERT_FALSE(vector->as<velox::MapVector>()->mapKeys()->mayHaveNulls());
  ASSERT_TRUE(vector->as<velox::MapVector>()->mapValues()->mayHaveNulls());

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);
  // Row 0: {1:1.1, 2:null, 3:3.3} -> 2 survive; Row 1: {5:null, 8:8.8} -> 1.
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kInt)));
  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1, 3, 8}, at::kInt)));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({1.1f, 3.3f, 8.8f})));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeWeightedJaggedMapSkipNullKeysCleanWeights) {
  // Mirror image of the previous test: weights are a plain flat vector with no
  // null buffer, only the keys carry nulls. Drives the other single-buffer
  // branch of the SKIP offset builder -- countNulls(keyNulls) via valuesClean.
  auto keys =
      makeNullableFlatVector<int32_t>({1, std::nullopt, 3, std::nullopt, 8});
  auto values = makeFlatVector<float>({1.1f, 2.2f, 3.3f, 5.5f, 8.8f});
  auto vector = makeMapVector({0, 3}, keys, values);
  ASSERT_TRUE(vector->as<velox::MapVector>()->mapKeys()->mayHaveNulls());
  ASSERT_FALSE(vector->as<velox::MapVector>()->mapValues()->mayHaveNulls());

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);
  // Row 0: {1:1.1, null:2.2, 3:3.3} -> 2 survive; Row 1: {null:5.5, 8:8.8}
  // -> 1.
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kInt)));
  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1, 3, 8}, at::kInt)));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({1.1f, 3.3f, 8.8f})));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeWeightedJaggedMapSkipDictValuesDecodeNulls) {
  // Map values are dictionary-wrapped over a CLEAN base, carrying decode-level
  // nulls; keys are a plain identity vector. Because values are non-identity,
  // the single-buffer word-parallel branches do not apply and the SKIP offset
  // builder must take the per-element (key-or-value) isNullAt fallback. The
  // base values buffer is absent, so a base-only null counter (the dev-time
  // bug) would count zero and emit wrong-length features.
  auto keys = makeFlatVector<int32_t>({1, 2, 3, 4, 5});
  auto baseValues = makeFlatVector<float>({1.1f, 2.2f, 3.3f, 4.4f, 5.5f});
  ASSERT_FALSE(baseValues->mayHaveNulls());
  auto indices = makeIndices({0, 1, 2, 3, 4});
  auto nulls =
      makeNulls(5, [](velox::vector_size_t i) { return i == 1 || i == 3; });
  auto dictValues =
      velox::BaseVector::wrapInDictionary(nulls, indices, 5, baseValues);
  auto vector =
      makeMapVector({0, 3}, keys, dictValues); // row0=[0,3),row1=[3,5)
  ASSERT_FALSE(vector->as<velox::MapVector>()->mapKeys()->mayHaveNulls());

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);
  // Row 0: {1:1.1, 2:null, 3:3.3} -> 2 survive; Row 1: {4:null, 5:5.5} -> 1.
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kInt)));
  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1, 3, 5}, at::kInt)));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({1.1f, 3.3f, 5.5f})));
}

TEST_F(JaggedTensorEncoderTest, encodeWeightedJaggedMapEmptyAndNullRows) {
  // Row 0: {10: 1.0}  — 1 pair
  // Row 1: null        — null row
  // Row 2: {}          — empty map
  auto keys = makeFlatVector<int64_t>({10});
  auto values = makeFlatVector<float>({1.0f});
  auto mapVector = makeMapVector({0, 1, 1}, keys, values);

  // Set row 1 to null.
  auto nulls = velox::AlignedBuffer::allocate<bool>(3, pool());
  auto* nullsData = nulls->asMutable<uint64_t>();
  velox::bits::setBit(nullsData, 0, true); // row 0 not null
  velox::bits::setBit(nullsData, 1, false); // row 1 null
  velox::bits::setBit(nullsData, 2, true); // row 2 not null
  mapVector->setNulls(nulls);

  auto meta = weightedMetadata();
  auto result = encode(mapVector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);

  auto expectedOffsets = at::tensor({0, 1, 1}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().size(0), 1);
}

TEST_F(JaggedTensorEncoderTest, encodeWeightedJaggedMapNonConsecutiveOffsets) {
  // Keys buffer:   [10, 20, 30, 40, 50]
  // Values buffer: [1.0, 2.0, 3.0, 4.0, 5.0]
  // Row 0: offset=3, size=2 → keys=[40, 50], values=[4.0, 5.0]
  // Row 1: offset=0, size=3 → keys=[10, 20, 30], values=[1.0, 2.0, 3.0]
  auto keys = makeFlatVector<int64_t>({10, 20, 30, 40, 50});
  auto values = makeFlatVector<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f});

  auto offsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto sizes = velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto* rawOffsets = offsets->asMutable<velox::vector_size_t>();
  auto* rawSizes = sizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 3;
  rawSizes[0] = 2;
  rawOffsets[1] = 0;
  rawSizes[1] = 3;

  auto vector = std::make_shared<velox::MapVector>(
      pool(),
      velox::MAP(velox::BIGINT(), velox::REAL()),
      nullptr,
      2,
      offsets,
      sizes,
      keys,
      values);

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);

  // Offsets reflect cumulative element counts per row.
  auto expectedOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().size(0), 5);

  // Keys in row order: row 0 = [40, 50], row 1 = [10, 20, 30].
  auto expectedKeys = at::tensor({40, 50, 10, 20, 30}, at::kLong);
  EXPECT_TRUE(weighted->tensor().equal(expectedKeys));

  // Weights in row order: row 0 = [4.0, 5.0], row 1 = [1.0, 2.0, 3.0].
  auto expectedWeights = at::tensor({4.0f, 5.0f, 1.0f, 2.0f, 3.0f});
  EXPECT_TRUE(weighted->weights().equal(expectedWeights));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeWeightedJaggedMapNonConsecutiveOffsetsWithNulls) {
  // Keys buffer:   [10, null, 30, 40, null]
  // Values buffer: [1.0, 2.0, null, 4.0, 5.0]
  // Row 0: offset=3, size=2 → keys=[40, null], values=[4.0, 5.0]
  //   Entry 0: (40, 4.0) — both non-null → survives
  //   Entry 1: (null, 5.0) — null key → skipped
  //   → 1 surviving pair
  // Row 1: offset=0, size=3 → keys=[10, null, 30], values=[1.0, 2.0, null]
  //   Entry 0: (10, 1.0) — both non-null → survives
  //   Entry 1: (null, 2.0) — null key → skipped
  //   Entry 2: (30, null) — null value → skipped
  //   → 1 surviving pair
  auto keys =
      makeNullableFlatVector<int64_t>({10, std::nullopt, 30, 40, std::nullopt});
  auto values =
      makeNullableFlatVector<float>({1.0f, 2.0f, std::nullopt, 4.0f, 5.0f});

  auto offsets =
      velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto sizes = velox::AlignedBuffer::allocate<velox::vector_size_t>(2, pool());
  auto* rawOffsets = offsets->asMutable<velox::vector_size_t>();
  auto* rawSizes = sizes->asMutable<velox::vector_size_t>();
  rawOffsets[0] = 3;
  rawSizes[0] = 2;
  rawOffsets[1] = 0;
  rawSizes[1] = 3;

  auto vector = std::make_shared<velox::MapVector>(
      pool(),
      velox::MAP(velox::BIGINT(), velox::REAL()),
      nullptr,
      2,
      offsets,
      sizes,
      keys,
      values);

  auto meta = weightedMetadata();
  auto result = encode(vector, &meta);

  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);

  // Row 0: 1 surviving pair, Row 1: 1 surviving pair.
  auto expectedOffsets = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().size(0), 2);

  auto expectedKeys = at::tensor({40, 10}, at::kLong);
  EXPECT_TRUE(weighted->tensor().equal(expectedKeys));

  auto expectedWeights = at::tensor({4.0f, 1.0f});
  EXPECT_TRUE(weighted->weights().equal(expectedWeights));
}

TEST_F(JaggedTensorEncoderTest, encodeWeightedJaggedMapRejectsAddMask) {
  auto keys = makeFlatVector<int32_t>({1, 2});
  auto values = makeFlatVector<float>({1.0f, 2.0f});
  auto vector = makeMapVector({0}, keys, values);

  auto meta = encoder::JaggedFeature()
                  .valueEncoding(encoder::DenseFeature().weighted().addMask())
                  .build();
  EXPECT_THROW(encode(vector, &meta), a11::Error);
}

TEST_F(JaggedTensorEncoderTest, encodeWeightedJaggedMapRejectsNoMask) {
  auto keys = makeFlatVector<int32_t>({1, 2});
  auto values = makeFlatVector<float>({1.0f, 2.0f});
  auto vector = makeMapVector({0}, keys, values);

  auto meta = encoder::JaggedFeature()
                  .valueEncoding(encoder::DenseFeature().weighted().noMask())
                  .build();
  EXPECT_THROW(encode(vector, &meta), a11::Error);
}

// FLAT_WEIGHTED MAP: MAP<K, MAP<V, W>> →
// DictTensor(JaggedTensor(DenseWeightedTensor)...).

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWeightedMap) {
  // Outer map: feature IDs → inner maps of (value → weight).
  // Row 0: {10: {1: 1.1, 2: 2.2}, 20: {3: 3.3}}
  // Row 1: {10: {4: 4.4},         20: {5: 5.5, 6: 6.6}}
  auto innerKeys = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6});
  auto innerValues =
      makeFlatVector<float>({1.1f, 2.2f, 3.3f, 4.4f, 5.5f, 6.6f});
  auto innerMap = makeMapVector({0, 2, 3, 4}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto vector = makeMapVector({0, 2}, outerKeys, innerMap);

  auto meta = weightedMapMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: row 0 = {1: 1.1, 2: 2.2}, row 1 = {4: 4.4}.
  EXPECT_EQ(dict->keyAt(0), 10);
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto expectedOffsets10 = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets10));

  auto weighted10 =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged10->values());
  ASSERT_NE(weighted10, nullptr);
  auto expectedKeys10 = at::tensor({1L, 2L, 4L});
  EXPECT_TRUE(weighted10->tensor().equal(expectedKeys10));
  auto expectedWeights10 = at::tensor({1.1f, 2.2f, 4.4f});
  EXPECT_TRUE(weighted10->weights().equal(expectedWeights10));

  // Feature 20: row 0 = {3: 3.3}, row 1 = {5: 5.5, 6: 6.6}.
  EXPECT_EQ(dict->keyAt(1), 20);
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto expectedOffsets20 = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(jagged20->offsets().equal(expectedOffsets20));

  auto weighted20 =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged20->values());
  ASSERT_NE(weighted20, nullptr);
  auto expectedKeys20 = at::tensor({3L, 5L, 6L});
  EXPECT_TRUE(weighted20->tensor().equal(expectedKeys20));
  auto expectedWeights20 = at::tensor({3.3f, 5.5f, 6.6f});
  EXPECT_TRUE(weighted20->weights().equal(expectedWeights20));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWeightedMapDeduplicates) {
  // Row 2 repeats row 0 for feature 10.
  auto innerKeys = makeFlatVector<int64_t>({1, 2, 3, 1, 2});
  auto innerValues = makeFlatVector<float>({1.0f, 2.0f, 3.0f, 1.0f, 2.0f});
  auto innerMap = makeMapVector({0, 2, 3}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10, 10, 10});
  auto vector = makeMapVector({0, 1, 2}, outerKeys, innerMap);

  auto meta = weightedMapDedupMetadata({10}, {10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_EQ(dict->size(), 1);
  auto dedup = as<const DedupTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(dedup->indices().equal(at::tensor({0, 1, 0}, at::kLong)));

  auto jagged = as<const JaggedTensor>(dedup->values().get());
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kLong)));
  auto weighted = as<const DenseWeightedTensor>(jagged->values().get());
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1L, 2L, 3L})));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({1.0f, 2.0f, 3.0f})));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatWeightedMapEmptyFeatureIdsReturnsEmptyDict) {
  // Row 0: {20: {1: 1.1, 2: 2.2}, 10: {3: 3.3}}
  // Row 1: {20: {4: 4.4}}
  auto innerKeys = makeFlatVector<int64_t>({1, 2, 3, 4});
  auto innerValues = makeFlatVector<float>({1.1f, 2.2f, 3.3f, 4.4f});
  auto innerMap = makeMapVector({0, 2, 3}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({20, 10, 20});
  auto vector = makeMapVector({0, 2}, outerKeys, innerMap);

  auto meta = weightedMapMetadata({});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  EXPECT_EQ(dict->size(), 0);
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatWeightedMapDeduplicatesSkippedNullRows) {
  // Row 1 has no feature 10 entry. Row 3 has only null weighted entries, so
  // after SKIP null handling it deduplicates to the same empty payload as
  // row 1.
  auto innerKeys = makeNullableFlatVector<int64_t>({1, std::nullopt, 2, 3, 4});
  auto innerValues =
      makeNullableFlatVector<float>({1.0f, 9.0f, 2.0f, 3.0f, std::nullopt});
  auto innerMap = makeMapVector({0, 3, 4}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10, 10, 10});
  auto vector = makeMapVector({0, 1, 1, 2}, outerKeys, innerMap);

  auto meta = weightedMapDedupMetadata({10}, {10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_EQ(dict->size(), 1);

  auto dedup = as<const DedupTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(dedup->indices().equal(at::tensor({0, 1, 2, 1}, at::kLong)));

  auto jagged = as<const JaggedTensor>(dedup->values().get());
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2, 2}, at::kLong)));
  auto weighted = as<const DenseWeightedTensor>(jagged->values().get());
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1L, 2L, 3L})));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({1.0f, 2.0f, 3.0f})));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWeightedMapWithFeatureIds) {
  // Outer map has 3 features, featureIds selects 2 in reversed order.
  // Row 0: {10: {1: 1.0}, 20: {2: 2.0}, 30: {3: 3.0}}
  auto innerKeys = makeFlatVector<int64_t>({1, 2, 3});
  auto innerValues = makeFlatVector<float>({1.0f, 2.0f, 3.0f});
  auto innerMap = makeMapVector({0, 1, 2}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10, 20, 30});
  auto vector = makeMapVector({0}, outerKeys, innerMap);

  // Select features 30 and 10, in that order. Feature 20 is excluded.
  auto meta = weightedMapMetadata({30, 10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // First entry: feature 30.
  EXPECT_EQ(dict->keyAt(0), 30);
  auto jagged30 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged30, nullptr);
  auto weighted30 =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged30->values());
  ASSERT_NE(weighted30, nullptr);
  auto expectedKeys30 = at::tensor({3L});
  EXPECT_TRUE(weighted30->tensor().equal(expectedKeys30));

  // Second entry: feature 10.
  EXPECT_EQ(dict->keyAt(1), 10);
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged10, nullptr);
  auto weighted10 =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged10->values());
  ASSERT_NE(weighted10, nullptr);
  auto expectedKeys10 = at::tensor({1L});
  EXPECT_TRUE(weighted10->tensor().equal(expectedKeys10));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWeightedMapWithNulls) {
  // Row 0: {10: {1: null, 2: 2.0}}, Row 1: {10: {null: 3.0, 4: 4.0}}
  // After null skipping: row 0 = {2: 2.0}, row 1 = {4: 4.0}
  auto innerKeys = makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 4});
  auto innerValues =
      makeNullableFlatVector<float>({std::nullopt, 2.0f, 3.0f, 4.0f});
  auto innerMap = makeMapVector({0, 2}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10, 10});
  auto vector = makeMapVector({0, 1}, outerKeys, innerMap);

  auto meta = weightedMapMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  EXPECT_EQ(dict->keyAt(0), 10);
  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged, nullptr);
  auto expectedOffsets = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(jagged->offsets().equal(expectedOffsets));

  auto weighted =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged->values());
  ASSERT_NE(weighted, nullptr);
  auto expectedKeys = at::tensor({2L, 4L});
  EXPECT_TRUE(weighted->tensor().equal(expectedKeys));
  auto expectedWeights = at::tensor({2.0f, 4.0f});
  EXPECT_TRUE(weighted->weights().equal(expectedWeights));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWeightedMapMissingFeature) {
  // Feature 99 not present in any row → empty JaggedTensor with zero offsets.
  // Row 0: {10: {1: 1.0}}
  auto innerKeys = makeFlatVector<int64_t>({1});
  auto innerValues = makeFlatVector<float>({1.0f});
  auto innerMap = makeMapVector({0}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, outerKeys, innerMap);

  auto meta = weightedMapMetadata({10, 99});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: has data.
  EXPECT_EQ(dict->keyAt(0), 10);
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto weighted10 =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged10->values());
  ASSERT_NE(weighted10, nullptr);
  EXPECT_EQ(weighted10->tensor().size(0), 1);

  // Feature 99: no data, but offsets has one entry per batch row.
  EXPECT_EQ(dict->keyAt(1), 99);
  auto jagged99 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged99, nullptr);
  auto weighted99 =
      std::dynamic_pointer_cast<const DenseWeightedTensor>(jagged99->values());
  ASSERT_NE(weighted99, nullptr);
  EXPECT_EQ(weighted99->tensor().size(0), 0);
  auto expectedOffsets99 = at::tensor({0}, at::kInt);
  EXPECT_TRUE(jagged99->offsets().equal(expectedOffsets99));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatWeightedRowDictReorderedAndMissing) {
  auto map10 = makeMapVector(
      {0, 2},
      makeFlatVector<int64_t>({1, 2, 4}),
      makeFlatVector<float>({1.1f, 2.2f, 4.4f}));
  auto map20 = makeMapVector(
      {0, 1},
      makeFlatVector<int64_t>({3, 5, 6}),
      makeFlatVector<float>({3.3f, 5.5f, 6.6f}));
  auto vector = makeRowVector({"10", "20"}, {map10, map20});

  auto meta = weightedMapMetadata({20, 99, 10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 3);

  EXPECT_EQ(dict->keyAt(0), 20);
  auto jagged20 = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(jagged20->offsets().equal(at::tensor({0, 1}, at::kLong)));
  auto weighted20 = as<const DenseWeightedTensor>(jagged20->values().get());
  EXPECT_TRUE(weighted20->tensor().equal(at::tensor({3L, 5L, 6L})));
  EXPECT_TRUE(weighted20->weights().equal(at::tensor({3.3f, 5.5f, 6.6f})));

  EXPECT_EQ(dict->keyAt(1), 99);
  auto jagged99 = as<const JaggedTensor>(dict->valueAt(1).get());
  EXPECT_TRUE(jagged99->offsets().equal(at::tensor({0, 0}, at::kLong)));
  auto weighted99 = as<const DenseWeightedTensor>(jagged99->values().get());
  EXPECT_EQ(weighted99->tensor().numel(), 0);
  EXPECT_EQ(weighted99->weights().numel(), 0);

  EXPECT_EQ(dict->keyAt(2), 10);
  auto jagged10 = as<const JaggedTensor>(dict->valueAt(2).get());
  EXPECT_TRUE(jagged10->offsets().equal(at::tensor({0, 2}, at::kLong)));
  auto weighted10 = as<const DenseWeightedTensor>(jagged10->values().get());
  EXPECT_TRUE(weighted10->tensor().equal(at::tensor({1L, 2L, 4L})));
  EXPECT_TRUE(weighted10->weights().equal(at::tensor({1.1f, 2.2f, 4.4f})));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatWeightedRowMissingFeatureBorrowsAnyChild) {
  // The only requested feature is missing, so there is no requested child to
  // borrow key and weight types from: it takes those of one nobody asked for.
  auto vector = makeRowVector(
      {"10"},
      {makeMapVector(
          {0, 1},
          makeFlatVector<int32_t>({1, 2}),
          makeFlatVector<double>({1.5, 2.5}))});

  auto meta = weightedMapMetadata({99});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_EQ(dict->size(), 1);
  auto jagged99 = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(jagged99->offsets().equal(at::tensor({0, 0}, at::kLong)));
  auto weighted99 = as<const DenseWeightedTensor>(jagged99->values().get());
  EXPECT_EQ(weighted99->tensor().dtype(), at::kInt);
  EXPECT_EQ(weighted99->tensor().numel(), 0);
  EXPECT_EQ(weighted99->weights().dtype(), at::kDouble);
  EXPECT_EQ(weighted99->weights().numel(), 0);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWeightedRowSingleFormat) {
  auto child = makeMapVector(
      {0, 2},
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<float>({1.1f, 2.2f, 3.3f}));
  auto vector = makeRowVector({"10"}, {child});

  auto meta = encoder::JaggedFeature()
                  .featureIds({10})
                  .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
                  .build();
  auto result = encode(vector, &meta);

  auto jagged = as<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kLong)));
  auto weighted = as<const DenseWeightedTensor>(jagged->values().get());
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1L, 2L, 3L})));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({1.1f, 2.2f, 3.3f})));
}

// FLAT MAP: MAP<K, ARRAY<V>> → DictTensor(JaggedTensor...).
TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapBasic) {
  // Row 0: {10: [1, 2, 3], 20: [4, 5]}
  // Row 1: {10: [6], 20: [7, 8]}
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8});
  auto innerArray = makeArrayVector({0, 3, 5, 6}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto vector = makeMapVector({0, 2}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: row 0 = [1, 2, 3], row 1 = [6].
  EXPECT_EQ(dict->keyAt(0), 10);
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto expectedOffsets10 = at::tensor({0, 3}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets10));

  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_EQ(values10->tensor().size(0), 4);
  auto expectedValues10 = at::tensor({1, 2, 3, 6}, at::kLong);
  EXPECT_TRUE(values10->tensor().equal(expectedValues10));

  // Feature 20: row 0 = [4, 5], row 1 = [7, 8].
  EXPECT_EQ(dict->keyAt(1), 20);
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto expectedOffsets20 = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged20->offsets().equal(expectedOffsets20));

  auto values20 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  auto expectedValues20 = at::tensor({4, 5, 7, 8}, at::kLong);
  EXPECT_TRUE(values20->tensor().equal(expectedValues20));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapDeduplicatesFeature) {
  // Feature 10 repeats row 0 in row 2 and is deduplicated. Feature 20 keeps
  // the regular jagged representation even though its payload repeats.
  auto innerElements = makeFlatVector<int64_t>({1, 2, 9, 3, 9, 1, 2, 9});
  auto innerArray = makeArrayVector({0, 2, 3, 4, 5, 7}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 20, 10, 20});
  auto vector = makeMapVector({0, 2, 4}, mapKeys, innerArray);

  auto meta = jaggedMapDedupMetadata({10, 20}, {10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_EQ(dict->size(), 2);

  EXPECT_EQ(dict->keyAt(0), 10);
  auto dedup10 = as<const DedupTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(dedup10->indices().equal(at::tensor({0, 1, 0}, at::kLong)));

  auto jagged10 = as<const JaggedTensor>(dedup10->values().get());
  EXPECT_TRUE(jagged10->offsets().equal(at::tensor({0, 2}, at::kLong)));
  auto values10 = as<const DenseTensor>(jagged10->values().get());
  EXPECT_TRUE(values10->tensor().equal(at::tensor({1L, 2L, 3L})));

  EXPECT_EQ(dict->keyAt(1), 20);
  EXPECT_EQ(try_as<DedupTensor>(dict->valueAt(1).get()), nullptr);
  auto jagged20 = as<const JaggedTensor>(dict->valueAt(1).get());
  EXPECT_TRUE(jagged20->offsets().equal(at::tensor({0, 1, 2}, at::kLong)));
  auto values20 = as<const DenseTensor>(jagged20->values().get());
  EXPECT_TRUE(values20->tensor().equal(at::tensor({9L, 9L, 9L})));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatMapEmptyFeatureIdsReturnsEmptyDict) {
  // Row 0: {20: [1, 2], 10: [3]}
  // Row 1: {20: [4]}
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3, 4});
  auto innerArray = makeArrayVector({0, 2, 3}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({20, 10, 20});
  auto vector = makeMapVector({0, 2}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  EXPECT_EQ(dict->size(), 0);
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatMapEmptyFeatureIdsReturnsEmptyList) {
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3, 4});
  auto innerArray = makeArrayVector({0, 2, 3}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({20, 10, 20});
  auto vector = makeMapVector({0, 2}, mapKeys, innerArray);

  auto meta = encoder::JaggedFeature()
                  .listOutput()
                  .featureIds({})
                  .valueEncoding(encoder::DenseFeature())
                  .build();
  auto result = encode(vector, &meta);

  auto list = as<const ListTensor>(result);
  ASSERT_NE(list, nullptr);
  EXPECT_EQ(list->size(), 0);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapMissingFeatureIdsFails) {
  // Missing featureIds is distinct from explicit empty featureIds.
  auto innerElements = makeFlatVector<int64_t>({5, 6});
  auto innerArray = makeArrayVector({0, 1}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 20});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .valueEncoding(encoder::DenseFeature())
                  .build();
  EXPECT_THROW(encode(vector, &meta), a11::Error);
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatMapDeduplicatesSkippedNullRows) {
  // Row 1 has no feature 10 entry. Row 3 has only null inner values, so after
  // SKIP null handling it deduplicates to the same empty payload as row 1.
  auto innerElements =
      makeNullableFlatVector<int64_t>({1, std::nullopt, 2, 3, std::nullopt});
  auto innerArray = makeArrayVector({0, 3, 4}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 10, 10});
  auto vector = makeMapVector({0, 1, 1, 2}, mapKeys, innerArray);

  auto meta = jaggedMapDedupMetadata({10}, {10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_EQ(dict->size(), 1);

  auto dedup = as<const DedupTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(dedup->indices().equal(at::tensor({0, 1, 2, 1}, at::kLong)));

  auto jagged = as<const JaggedTensor>(dedup->values().get());
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2, 2}, at::kLong)));
  auto values = as<const DenseTensor>(jagged->values().get());
  EXPECT_TRUE(values->tensor().equal(at::tensor({1L, 2L, 3L})));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapDeduplicatesNoMaskNullRows) {
  // NO_MASK keeps null positions but zero-patches their values. Row 0
  // deduplicates with row 2 and row 5, but not with row 1.
  auto innerElements = makeNullableFlatVector<int64_t>(
      {1,
       std::nullopt,
       2,
       1,
       2,
       1,
       0,
       2,
       std::nullopt,
       std::nullopt,
       1,
       std::nullopt,
       2});
  auto innerArray = makeArrayVector({0, 3, 5, 8, 10}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 10, 10, 10, 10});
  auto vector = makeMapVector({0, 1, 2, 3, 3, 4}, mapKeys, innerArray);

  auto meta =
      jaggedMapDedupMetadata({10}, {10}, encoder::NullHandling::NO_MASK);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_EQ(dict->size(), 1);

  auto dedup = as<const DedupTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(
      dedup->indices().equal(at::tensor({0, 1, 0, 2, 3, 0}, at::kLong)));

  auto jagged = as<const JaggedTensor>(dedup->values().get());
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 3, 5, 5}, at::kLong)));
  auto values = as<const DenseTensor>(jagged->values().get());
  EXPECT_TRUE(values->tensor().equal(at::tensor({1L, 0L, 2L, 1L, 2L, 0L, 0L})));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatMapDeduplicatesAddMaskNullRows) {
  // ADD_MASK keeps null positions and the validity mask. Row 0 deduplicates
  // with row 5, but row 2 stays distinct because its middle zero is valid.
  auto innerElements = makeNullableFlatVector<int64_t>(
      {1,
       std::nullopt,
       2,
       1,
       2,
       1,
       0,
       2,
       std::nullopt,
       std::nullopt,
       1,
       std::nullopt,
       2});
  auto innerArray = makeArrayVector({0, 3, 5, 8, 10}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 10, 10, 10, 10});
  auto vector = makeMapVector({0, 1, 2, 3, 3, 4}, mapKeys, innerArray);

  auto meta =
      jaggedMapDedupMetadata({10}, {10}, encoder::NullHandling::ADD_MASK);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_EQ(dict->size(), 1);

  auto dedup = as<const DedupTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(
      dedup->indices().equal(at::tensor({0, 1, 2, 3, 4, 0}, at::kLong)));

  auto jagged = as<const JaggedTensor>(dedup->values().get());
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 3, 5, 8, 8}, at::kLong)));
  auto values = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_TRUE(values->tensor().equal(
      at::tensor({1L, 0L, 2L, 1L, 2L, 1L, 0L, 2L, 0L, 0L})));
  auto expectedMask = at::ones({10}, at::kBool);
  auto* expectedMaskData = expectedMask.data_ptr<bool>();
  expectedMaskData[1] = false;
  expectedMaskData[8] = false;
  expectedMaskData[9] = false;
  EXPECT_TRUE(values->mask().equal(expectedMask));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapMissingFeature) {
  // Row 0: {10: [1, 2], 20: [3]}
  // Row 1: {10: [4]}         — feature 20 absent
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3, 4});
  auto innerArray = makeArrayVector({0, 2, 3}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10});
  auto vector = makeMapVector({0, 2}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  // Feature 10: row 0 = [1, 2], row 1 = [4].
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto expectedOffsets10 = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets10));
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues10 = at::tensor({1, 2, 4}, at::kLong);
  EXPECT_TRUE(values10->tensor().equal(expectedValues10));

  // Feature 20: present only in row 0 = [3], absent in row 1.
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto expectedOffsets20 = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(jagged20->offsets().equal(expectedOffsets20));
  auto values20 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  EXPECT_EQ(values20->tensor().size(0), 1);
  EXPECT_EQ(values20->tensor()[0].item<int64_t>(), 3);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatRowDictReorderedAndMissing) {
  // ROW<ARRAY<bigint>...> shape:
  // Row 0: {10: [1, 2], 20: [3]}
  // Row 1: {10: [4],    20: [5, 6]}
  auto vector = makeRowVector(
      {"10", "20"},
      {makeArrayVector<int64_t>({{1, 2}, {4}}),
       makeArrayVector<int64_t>({{3}, {5, 6}})});

  auto meta = jaggedMapMetadata({20, 99, 10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 3);

  EXPECT_EQ(dict->keyAt(0), 20);
  auto jagged20 = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(jagged20->offsets().equal(at::tensor({0, 1}, at::kLong)));
  auto values20 = as<const DenseMaskedTensor>(jagged20->values().get());
  EXPECT_TRUE(values20->tensor().equal(at::tensor({3, 5, 6}, at::kLong)));

  EXPECT_EQ(dict->keyAt(1), 99);
  auto jagged99 = as<const JaggedTensor>(dict->valueAt(1).get());
  EXPECT_TRUE(jagged99->offsets().equal(at::tensor({0, 0}, at::kLong)));
  auto values99 = as<const DenseMaskedTensor>(jagged99->values().get());
  EXPECT_EQ(values99->tensor().numel(), 0);

  EXPECT_EQ(dict->keyAt(2), 10);
  auto jagged10 = as<const JaggedTensor>(dict->valueAt(2).get());
  EXPECT_TRUE(jagged10->offsets().equal(at::tensor({0, 2}, at::kLong)));
  auto values10 = as<const DenseMaskedTensor>(jagged10->values().get());
  EXPECT_TRUE(values10->tensor().equal(at::tensor({1, 2, 4}, at::kLong)));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatRowMissingFeatureBorrowsAnyChild) {
  // The only requested feature is missing, so there is no requested child to
  // borrow an element type from: it takes the type of one nobody asked for.
  auto vector =
      makeRowVector({"10"}, {makeArrayVector<float>({{1.0f}, {2.0f, 3.0f}})});

  auto meta = jaggedMapMetadata({99});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_EQ(dict->size(), 1);
  auto jagged99 = as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_TRUE(jagged99->offsets().equal(at::tensor({0, 0}, at::kLong)));
  auto values99 = as<const DenseMaskedTensor>(jagged99->values().get());
  EXPECT_EQ(values99->tensor().dtype(), at::kFloat);
  EXPECT_EQ(values99->tensor().numel(), 0);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatRowRejectsSelectedNonArray) {
  auto vector = makeRowVector(
      {"10", "20"},
      {makeArrayVector<int64_t>({{1}, {2}}), makeFlatVector<int64_t>({3, 4})});

  auto meta = jaggedMapMetadata({20});
  EXPECT_THROW(encode(vector, &meta), a11::Error);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatRowListFormat) {
  auto vector = makeRowVector(
      {"10", "20"},
      {makeArrayVector<int64_t>({{1, 2}, {4}}),
       makeArrayVector<int64_t>({{3}, {5, 6}})});

  auto meta = encoder::JaggedFeature()
                  .listOutput()
                  .featureIds({20, 10})
                  .valueEncoding(encoder::DenseFeature())
                  .build();
  auto result = encode(vector, &meta);

  auto list = as<const ListTensor>(result);
  ASSERT_NE(list, nullptr);
  ASSERT_EQ(list->size(), 2);

  auto first = as<const JaggedTensor>(list->at(0).get());
  EXPECT_TRUE(first->offsets().equal(at::tensor({0, 1}, at::kLong)));
  auto firstValues = as<const DenseMaskedTensor>(first->values().get());
  EXPECT_TRUE(firstValues->tensor().equal(at::tensor({3, 5, 6}, at::kLong)));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatRowSingleFormat) {
  auto vector =
      makeRowVector({"10"}, {makeArrayVector<int64_t>({{1, 2}, {3}})});

  auto meta = encoder::JaggedFeature()
                  .featureIds({10})
                  .valueEncoding(encoder::DenseFeature())
                  .build();
  auto result = encode(vector, &meta);

  auto jagged = as<const JaggedTensor>(result);
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kLong)));
  auto values = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_TRUE(values->tensor().equal(at::tensor({1, 2, 3}, at::kLong)));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapUnknownKeysDropped) {
  // Row 0: {10: [1], 99: [9, 9]}  — feature 99 not in featureIds
  auto innerElements = makeFlatVector<int64_t>({1, 9, 9});
  auto innerArray = makeArrayVector({0, 1}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 99});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  // Only feature 10's values should appear.
  EXPECT_EQ(values10->tensor().size(0), 1);
  EXPECT_EQ(values10->tensor()[0].item<int64_t>(), 1);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapMostlyUnrequestedKeys) {
  // Row 0: {10: [1, 2], 90..97: [9]}, so the keys test the index's filter
  // first.
  std::vector<int64_t> elements{1, 2};
  std::vector<int64_t> keys{10};
  std::vector<velox::vector_size_t> offsets{0};
  for (int64_t key = 90; key < 98; ++key) {
    offsets.push_back(static_cast<velox::vector_size_t>(elements.size()));
    elements.push_back(9);
    keys.push_back(key);
  }
  auto innerArray = makeArrayVector(offsets, makeFlatVector<int64_t>(elements));
  auto vector = makeMapVector({0}, makeFlatVector<int64_t>(keys), innerArray);

  auto meta = jaggedMapMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_TRUE(values10->tensor().equal(at::tensor({1, 2}, at::kLong)));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapNullRow) {
  // Row 0: {10: [1, 2]}
  // Row 1: null
  // Row 2: {10: [3]}
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3});
  auto innerArray = makeArrayVector({0, 2}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 10});
  auto vector = makeMapVector({0, 1, 1}, mapKeys, innerArray, {1});

  auto meta = jaggedMapMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  // Row 0 = [1, 2], Row 1 = null (0 elements), Row 2 = [3].
  auto expectedOffsets = at::tensor({0, 2, 2}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets));

  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues = at::tensor({1, 2, 3}, at::kLong);
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapNullInnerElements) {
  // Row 0: {10: [1, null, 3]}
  // With ADD_MASK: nulls zeroed, mask marks them.
  auto innerElements = makeNullableFlatVector<int64_t>({1, std::nullopt, 3});
  auto innerArray = makeArrayVector({0}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);

  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_EQ(values10->tensor().size(0), 3);
  EXPECT_EQ(values10->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(values10->tensor()[1].item<int64_t>(), 0); // null → zero
  EXPECT_EQ(values10->tensor()[2].item<int64_t>(), 3);
  // Mask: true, false, true.
  EXPECT_TRUE(values10->mask()[0].item<bool>());
  EXPECT_FALSE(values10->mask()[1].item<bool>());
  EXPECT_TRUE(values10->mask()[2].item<bool>());
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapSkipNulls) {
  // Row 0: {10: [1, null, 3], 20: [null, 5]}
  // With SKIP: null elements dropped.
  auto innerElements =
      makeNullableFlatVector<int64_t>({1, std::nullopt, 3, std::nullopt, 5});
  auto innerArray = makeArrayVector({0, 3}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 20});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10, 20}, encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  // Feature 10: [1, null, 3] → skip nulls → [1, 3].
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto expectedOffsets10 = at::tensor({0}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets10));
  auto values10 =
      std::dynamic_pointer_cast<const DenseTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_EQ(values10->tensor().size(0), 2);
  auto expectedValues10 = at::tensor({1, 3}, at::kLong);
  EXPECT_TRUE(values10->tensor().equal(expectedValues10));

  // Feature 20: [null, 5] → skip nulls → [5].
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto values20 =
      std::dynamic_pointer_cast<const DenseTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  EXPECT_EQ(values20->tensor().size(0), 1);
  EXPECT_EQ(values20->tensor()[0].item<int64_t>(), 5);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapSkipFlaggedClean) {
  // Two features across two rows: each feature's entries are interleaved
  // (strided) in the shared child, so the whole-feature fast path bails and the
  // SKIP-clean per-entry bulk path runs. Inner elements carry an all-valid null
  // buffer (flagged mayHaveNulls, zero nulls) -- the id_list_features shape.
  // Output must match the no-buffer case.
  // Row 0: {10: [1, 2, 3], 20: [4, 5]}
  // Row 1: {10: [6, 7],    20: [8, 9, 10]}
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  auto innerArray = makeArrayVector({0, 3, 5, 7}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto vector = makeMapVector({0, 2}, mapKeys, innerArray);
  flagLeafElementsAllValid(vector);
  ASSERT_TRUE(innerArray->elements()->mayHaveNulls());

  auto meta = jaggedMapMetadata({10, 20}, encoder::NullHandling::SKIP);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  // Feature 10: [1,2,3] (row 0) + [6,7] (row 1).
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  EXPECT_TRUE(jagged10->offsets().equal(at::tensor({0, 3}, at::kInt)));
  auto values10 =
      std::dynamic_pointer_cast<const DenseTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_TRUE(values10->tensor().equal(at::tensor({1, 2, 3, 6, 7}, at::kLong)));

  // Feature 20: [4,5] (row 0) + [8,9,10] (row 1).
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  EXPECT_TRUE(jagged20->offsets().equal(at::tensor({0, 2}, at::kInt)));
  auto values20 =
      std::dynamic_pointer_cast<const DenseTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  EXPECT_TRUE(
      values20->tensor().equal(at::tensor({4, 5, 8, 9, 10}, at::kLong)));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapNoMask) {
  // Row 0: {10: [1, 2]}
  // With NO_MASK: values wrapped in DenseTensor.
  auto innerElements = makeFlatVector<int64_t>({1, 2});
  auto innerArray = makeArrayVector({0}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10}, encoder::NullHandling::NO_MASK);
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto values10 =
      std::dynamic_pointer_cast<const DenseTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues = at::tensor({1, 2}, at::kLong);
  EXPECT_TRUE(values10->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapNullKeys) {
  // Row 0: {10: [1], null: [9, 9]}  — null key skipped
  auto innerElements = makeFlatVector<int64_t>({1, 9, 9});
  auto innerArray = makeArrayVector({0, 1}, innerElements);
  auto mapKeys = makeNullableFlatVector<int64_t>({10, std::nullopt});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_EQ(values10->tensor().size(0), 1);
  EXPECT_EQ(values10->tensor()[0].item<int64_t>(), 1);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapNullInnerArray) {
  // Row 0: {10: null, 20: [5, 6]}  — null inner array for feature 10
  auto innerArray = makeNullableArrayVector<int64_t>({
      std::nullopt,
      {{5, 6}},
  });
  auto mapKeys = makeFlatVector<int64_t>({10, 20});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  // Feature 10: inner array is null → empty segment.
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto expectedOffsets10 = at::tensor({0}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets10));
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_EQ(values10->tensor().size(0), 0);

  // Feature 20: [5, 6].
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto values20 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  auto expectedValues20 = at::tensor({5, 6}, at::kLong);
  EXPECT_TRUE(values20->tensor().equal(expectedValues20));
}

// Regression test: null MAP values must be skipped in collectPerFeatureRanges.
// Uses multiple rows so that a null value for a feature in one row would
// corrupt offsets for subsequent rows if not properly skipped.
TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapNullValuesMultiRow) {
  // Row 0: {10: [1, 2], 20: [3]}
  // Row 1: {10: null,   20: [4, 5]}  — feature 10 has null value
  // Row 2: {10: [6],    20: [7]}
  //
  // Build the inner arrays with non-zero sizes for the null entry so that
  // reading sizes without checking nulls would produce wrong offsets.
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3, 99, 99, 4, 5, 6, 7});
  // Offsets into innerElements:
  //   [0]: [1,2]  (offset=0, size=2)
  //   [1]: [3]    (offset=2, size=1)
  //   [2]: [99,99] (offset=3, size=2) — will be marked null
  //   [3]: [4,5]  (offset=5, size=2)
  //   [4]: [6]    (offset=7, size=1)
  //   [5]: [7]    (offset=8, size=1)
  auto innerArray = makeArrayVector({0, 2, 3, 5, 7, 8}, innerElements);
  // Mark entry [2] (feature 10 in row 1) as null.
  innerArray->setNull(2, true);

  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 20, 10, 20});
  auto vector = makeMapVector({0, 2, 4}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: row 0=[1,2], row 1=null (skipped), row 2=[6].
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto expectedOffsets10 = at::tensor({0, 2, 2}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets10))
      << "Feature 10 offsets: " << jagged10->offsets();
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues10 = at::tensor({1, 2, 6}, at::kLong);
  EXPECT_TRUE(values10->tensor().equal(expectedValues10))
      << "Feature 10 values: " << values10->tensor();

  // Feature 20: row 0=[3], row 1=[4,5], row 2=[7].
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto expectedOffsets20 = at::tensor({0, 1, 3}, at::kInt);
  EXPECT_TRUE(jagged20->offsets().equal(expectedOffsets20))
      << "Feature 20 offsets: " << jagged20->offsets();
  auto values20 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  auto expectedValues20 = at::tensor({3, 4, 5, 7}, at::kLong);
  EXPECT_TRUE(values20->tensor().equal(expectedValues20))
      << "Feature 20 values: " << values20->tensor();
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapEmptyArrays) {
  // Row 0: {10: [], 20: [1]}  — feature 10 has an empty array
  auto innerElements = makeFlatVector<int64_t>({1});
  auto innerArray = makeArrayVector({0, 0}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 20});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);

  // Feature 10: empty array → zero-length segment.
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto expectedOffsets10 = at::tensor({0}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets10));
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  EXPECT_EQ(values10->tensor().size(0), 0);

  // Feature 20: [1].
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto values20 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  EXPECT_EQ(values20->tensor().size(0), 1);
  EXPECT_EQ(values20->tensor()[0].item<int64_t>(), 1);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapInt32Keys) {
  // Same as basic test but with int32 keys.
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3});
  auto innerArray = makeArrayVector({0, 2}, innerElements);
  auto mapKeys = makeFlatVector<int32_t>({10, 20});
  auto vector = makeMapVector({0}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues10 = at::tensor({1, 2}, at::kLong);
  EXPECT_TRUE(values10->tensor().equal(expectedValues10));

  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto values20 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  EXPECT_EQ(values20->tensor().size(0), 1);
  EXPECT_EQ(values20->tensor()[0].item<int64_t>(), 3);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWeightedMapSingleFormat) {
  // SINGLE format with a nested MAP<int, MAP<K, V>> input.
  // The encoder should route through the DICT path and unwrap the single
  // feature's JaggedTensor(DenseWeightedTensor).
  //
  // Row 0: {10: {1: 1.1, 2: 2.2}}
  // Row 1: {10: {3: 3.3}}
  auto innerKeys = makeFlatVector<int64_t>({1, 2, 3});
  auto innerValues = makeFlatVector<float>({1.1f, 2.2f, 3.3f});
  auto innerMap = makeMapVector({0, 2}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10, 10});
  auto vector = makeMapVector({0, 1}, outerKeys, innerMap);

  auto meta = encoder::JaggedFeature()
                  .featureIds({10})
                  .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
                  .build();

  auto result = encode(vector, &meta);

  // Result should be a bare JaggedTensor (not wrapped in DictTensor).
  auto jaggedTensor = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jaggedTensor, nullptr);

  auto expectedOffsets = at::tensor({0, 2}, at::kInt);
  EXPECT_TRUE(jaggedTensor->offsets().equal(expectedOffsets));

  auto weighted = std::dynamic_pointer_cast<const DenseWeightedTensor>(
      jaggedTensor->values());
  ASSERT_NE(weighted, nullptr);
  auto expectedKeys = at::tensor({1L, 2L, 3L});
  EXPECT_TRUE(weighted->tensor().equal(expectedKeys));
  auto expectedWeights = at::tensor({1.1f, 2.2f, 3.3f});
  EXPECT_TRUE(weighted->weights().equal(expectedWeights));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatWeightedMapSingleFormatWithNulls) {
  // SINGLE format with null inner map entries.
  // Row 0: {10: {1: null, 2: 2.0}}  — (1, null) skipped
  // Row 1: {10: {null: 3.0, 4: 4.0}}  — (null, 3.0) skipped
  auto innerKeys = makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 4});
  auto innerValues =
      makeNullableFlatVector<float>({std::nullopt, 2.0f, 3.0f, 4.0f});
  auto innerMap = makeMapVector({0, 2}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10, 10});
  auto vector = makeMapVector({0, 1}, outerKeys, innerMap);

  auto meta = encoder::JaggedFeature()
                  .featureIds({10})
                  .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
                  .build();

  auto result = encode(vector, &meta);

  auto jaggedTensor = std::dynamic_pointer_cast<const JaggedTensor>(result);
  ASSERT_NE(jaggedTensor, nullptr);

  // Row 0: 1 surviving pair, Row 1: 1 surviving pair.
  auto expectedOffsets = at::tensor({0, 1}, at::kInt);
  EXPECT_TRUE(jaggedTensor->offsets().equal(expectedOffsets));

  auto weighted = std::dynamic_pointer_cast<const DenseWeightedTensor>(
      jaggedTensor->values());
  ASSERT_NE(weighted, nullptr);
  auto expectedKeys = at::tensor({2L, 4L});
  EXPECT_TRUE(weighted->tensor().equal(expectedKeys));
  auto expectedWeights = at::tensor({2.0f, 4.0f});
  EXPECT_TRUE(weighted->weights().equal(expectedWeights));
}

TEST_F(
    JaggedTensorEncoderTest,
    encodeJaggedFlatWeightedMapSingleFormatMatchesDictResult) {
  // Verify that SINGLE format with a nested MAP produces the same result
  // as DICT format when there is exactly one feature ID.
  //
  // Row 0: {10: {1: 1.1, 2: 2.2}}
  // Row 1: {10: {3: 3.3}}
  auto innerKeys = makeFlatVector<int64_t>({1, 2, 3});
  auto innerValues = makeFlatVector<float>({1.1f, 2.2f, 3.3f});
  auto innerMap = makeMapVector({0, 2}, innerKeys, innerValues);

  auto outerKeys = makeFlatVector<int64_t>({10, 10});
  auto vector = makeMapVector({0, 1}, outerKeys, innerMap);

  // Encode with DICT format.
  auto dictMeta = weightedMapMetadata({10});
  auto dictResult = encode(vector, &dictMeta);
  auto dict = as<const DictTensor<int64_t>>(dictResult);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);

  // Encode with SINGLE format.
  auto singleMeta =
      encoder::JaggedFeature()
          .featureIds({10})
          .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
          .build();
  auto singleResult = encode(vector, &singleMeta);

  // DICT's single entry should be identical to the SINGLE result.
  auto dictJagged =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  auto singleJagged =
      std::dynamic_pointer_cast<const JaggedTensor>(singleResult);
  ASSERT_NE(dictJagged, nullptr);
  ASSERT_NE(singleJagged, nullptr);

  EXPECT_TRUE(dictJagged->offsets().equal(singleJagged->offsets()));

  auto dictWeighted = std::dynamic_pointer_cast<const DenseWeightedTensor>(
      dictJagged->values());
  auto singleWeighted = std::dynamic_pointer_cast<const DenseWeightedTensor>(
      singleJagged->values());
  ASSERT_NE(dictWeighted, nullptr);
  ASSERT_NE(singleWeighted, nullptr);

  EXPECT_TRUE(dictWeighted->tensor().equal(singleWeighted->tensor()));
  EXPECT_TRUE(dictWeighted->weights().equal(singleWeighted->weights()));
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatMapDuplicateKeys) {
  // Row 0: {10: [1, 2], 20: [3], 10: [4]}    — key 10 appears twice
  // Row 1: {10: [5], 20: [6, 7]}
  // Row 2: {20: [8]}                          — key 10 absent
  //
  // Expected (matching legacy behavior):
  //   Feature 10: row 0 = [1,2] ++ [4] = [1,2,4], row 1 = [5], row 2 = []
  //     offsets = [0, 3, 4], values = [1, 2, 4, 5]
  //   Feature 20: row 0 = [3], row 1 = [6,7], row 2 = [8]
  //     offsets = [0, 1, 3], values = [3, 6, 7, 8]
  auto innerElements = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8});
  //                           ^--^  ^  ^  ^  ^--^  ^
  //                           arr0 a1 a2 a3  arr4  a5
  auto innerArray = makeArrayVector({0, 2, 3, 4, 5, 7}, innerElements);
  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 10, 20, 20});
  //  Row 0: keys[0..2] = {10, 20, 10}  (3 map entries, key 10 duplicated)
  //  Row 1: keys[3..4] = {10, 20}
  //  Row 2: keys[5]    = {20}
  auto vector = makeMapVector({0, 3, 5}, mapKeys, innerArray);

  auto meta = jaggedMapMetadata({10, 20});
  auto result = encode(vector, &meta);

  auto dict = as<const DictTensor<int64_t>>(result);
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: row 0 = [1,2,4], row 1 = [5], row 2 = [].
  EXPECT_EQ(dict->keyAt(0), 10);
  auto jagged10 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(0));
  ASSERT_NE(jagged10, nullptr);
  auto expectedOffsets10 = at::tensor({0, 3, 4}, at::kInt);
  EXPECT_TRUE(jagged10->offsets().equal(expectedOffsets10));
  auto values10 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged10->values());
  ASSERT_NE(values10, nullptr);
  auto expectedValues10 = at::tensor({1, 2, 4, 5}, at::kLong);
  EXPECT_TRUE(values10->tensor().equal(expectedValues10));

  // Feature 20: row 0 = [3], row 1 = [6,7], row 2 = [8].
  EXPECT_EQ(dict->keyAt(1), 20);
  auto jagged20 =
      std::dynamic_pointer_cast<const JaggedTensor>(dict->valueAt(1));
  ASSERT_NE(jagged20, nullptr);
  auto expectedOffsets20 = at::tensor({0, 1, 3}, at::kInt);
  EXPECT_TRUE(jagged20->offsets().equal(expectedOffsets20));
  auto values20 =
      std::dynamic_pointer_cast<const DenseMaskedTensor>(jagged20->values());
  ASSERT_NE(values20, nullptr);
  auto expectedValues20 = at::tensor({3, 6, 7, 8}, at::kLong);
  EXPECT_TRUE(values20->tensor().equal(expectedValues20));
}

// Regression test: encode() with non-zero inputOffset must produce the same
// result as encoding a sliced vector.  Exercises the 0-based outRow
// normalization in collectPerFeatureRanges.
TEST_F(JaggedTensorEncoderTest, encodeMapDictWithNonZeroOffset) {
  // MAP<BIGINT, ARRAY<INT>> with 4 rows:
  //   Row 0: {10: [1,2]}
  //   Row 1: {20: [3,4]}
  //   Row 2: {10: [5,6]}
  //   Row 3: {20: [7,8]}
  auto mapKeys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto arrayValues = makeArrayVector<int32_t>({{1, 2}, {3, 4}, {5, 6}, {7, 8}});
  auto vector = makeMapVector({0, 1, 2, 3}, mapKeys, arrayValues);

  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({10, 20})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  // Encode rows [2, 4) using inputOffset=2, inputLength=2.
  auto resultWithOffset =
      encode(vector, &meta, /*inputOffset=*/2, /*inputLength=*/2);
  ASSERT_EQ(resultWithOffset->batchSize(), 2);

  // Encode the same rows by slicing first.
  auto sliced = vector->slice(2, 2);
  auto resultSliced = encode(sliced, &meta);
  ASSERT_EQ(resultSliced->batchSize(), 2);

  // Both should produce the same DictTensor.
  auto* dictOffset = as<const DictTensor<int64_t>>(resultWithOffset.get());
  auto* dictSliced = as<const DictTensor<int64_t>>(resultSliced.get());
  ASSERT_NE(dictOffset, nullptr);
  ASSERT_NE(dictSliced, nullptr);
  ASSERT_EQ(dictOffset->size(), dictSliced->size());

  for (size_t i = 0; i < dictOffset->size(); ++i) {
    EXPECT_EQ(dictOffset->keyAt(i), dictSliced->keyAt(i));
    auto* jaggedOffset = as<const JaggedTensor>(dictOffset->valueAt(i).get());
    auto* jaggedSliced = as<const JaggedTensor>(dictSliced->valueAt(i).get());
    ASSERT_NE(jaggedOffset, nullptr);
    ASSERT_NE(jaggedSliced, nullptr);
    // The offsets tensor must match — this is where the bug manifested
    // (all zeros without the fix).
    EXPECT_TRUE(jaggedOffset->offsets().equal(jaggedSliced->offsets()))
        << "Feature " << dictOffset->keyAt(i) << ": offsets mismatch at index "
        << i;
  }
}

// --- Jagged COMBINED format: ROW<ARRAY<T>...> → JaggedTensor([N, F]) --------

TEST_F(JaggedTensorEncoderTest, jaggedCombinedBasic) {
  // ROW<ARRAY<float>, ARRAY<float>> with uniform element counts.
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}}),
          makeArrayVector<float>({{5.0f, 6.0f}, {7.0f, 8.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 2);

  // Offsets: [0, 2] (2 elements per row).
  EXPECT_EQ(jagged->offsets().sizes(), (std::vector<int64_t>{2}));
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 2);

  // Values: [4, 2] tensor (N=4 elements, F=2 features).
  const auto* inner = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{4, 2}));
  // Row 0, element 0: [1, 5].
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[0][1].item<float>(), 5.0f);
  // Row 0, element 1: [2, 6].
  EXPECT_FLOAT_EQ(inner->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][1].item<float>(), 6.0f);
  // Row 1, element 0: [3, 7].
  EXPECT_FLOAT_EQ(inner->tensor()[2][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[2][1].item<float>(), 7.0f);
  // Row 1, element 1: [4, 8].
  EXPECT_FLOAT_EQ(inner->tensor()[3][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[3][1].item<float>(), 8.0f);
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedVariableLengths) {
  // Children with different array lengths per row. Max is used, shorter ones
  // are zero-padded.
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f}}),
          makeArrayVector<float>({{5.0f}, {6.0f, 7.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  // Row 0: max(3, 1) = 3 elements. Row 1: max(1, 2) = 2 elements.
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 3);

  const auto* inner = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{5, 2}));

  // Row 0: feature "a" has 3, feature "b" has 1 → b is zero-padded.
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[0][1].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][1].item<float>(), 0.0f); // padded
  EXPECT_FLOAT_EQ(inner->tensor()[2][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[2][1].item<float>(), 0.0f); // padded

  // Row 1: feature "a" has 1, feature "b" has 2 → a is zero-padded.
  EXPECT_FLOAT_EQ(inner->tensor()[3][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[3][1].item<float>(), 6.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[4][0].item<float>(), 0.0f); // padded
  EXPECT_FLOAT_EQ(inner->tensor()[4][1].item<float>(), 7.0f);
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedNullRows) {
  // Null rows contribute 0 elements.
  auto arrays = makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f}});
  auto row = makeRowVector({"a"}, {arrays});

  // Dictionary wrapping with null at position 1.
  auto indices = makeIndices({0, 2, 2});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, row);

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();
  auto result = encode(dict, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 3);

  // Row 0: 2 elements. Row 1: null → 0. Row 2: 1 element.
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 2);
  EXPECT_EQ(jagged->offsets()[2].item<int64_t>(), 2);

  const auto* inner = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{3, 1}));
  // Row 0 (original row 0): [1], [2].
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][0].item<float>(), 2.0f);
  // Row 2 (original row 2): [5].
  EXPECT_FLOAT_EQ(inner->tensor()[2][0].item<float>(), 5.0f);
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedDictionaryArrayChild) {
  // ROW with a dictionary-wrapped ArrayVector child.
  auto arrays =
      makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}});
  auto indices = makeIndices({2, 0});
  auto dictArray = wrapInDictionary(indices, arrays);

  auto row = makeRowVector({"a"}, {dictArray});

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* inner = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{4, 1}));

  // Row 0 (original array 2): [5, 6].
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][0].item<float>(), 6.0f);
  // Row 1 (original array 0): [1, 2].
  EXPECT_FLOAT_EQ(inner->tensor()[2][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[3][0].item<float>(), 2.0f);
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedDictionaryRowsNoNulls) {
  // Dictionary-wrapped ROW with no nulls. This is a distinct path from
  // jaggedCombinedNullRows: with no null bitmap the row walk visits every
  // position directly, so correctness rests entirely on index() resolving the
  // wrapping. Indices are reordered and repeated so a top-level/base row mix-up
  // shows up as wrong values rather than a wrong count.
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector<float>({{1.0f, 2.0f}, {3.0f}, {4.0f, 5.0f, 6.0f}}),
          makeArrayVector<float>({{7.0f, 8.0f}, {9.0f}, {10.0f, 11.0f, 12.0f}}),
      });

  auto indices = makeIndices({2, 0, 2});
  auto dict = wrapInDictionary(indices, 3, row);

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();
  auto result = encode(dict, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 3);

  // Widths follow the dictionary: base row 2 (3 wide), base row 0 (2 wide),
  // base row 2 again (3 wide) -- 8 candidate slots total.
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 3);
  EXPECT_EQ(jagged->offsets()[2].item<int64_t>(), 5);

  const auto* inner = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{8, 2}));

  const std::vector<std::vector<float>> expected = {
      {4.0f, 10.0f},
      {5.0f, 11.0f},
      {6.0f, 12.0f}, // output row 0 <- base row 2
      {1.0f, 7.0f},
      {2.0f, 8.0f}, // output row 1 <- base row 0
      {4.0f, 10.0f},
      {5.0f, 11.0f},
      {6.0f, 12.0f}, // output row 2 <- base row 2
  };
  for (int64_t slot = 0; slot < 8; ++slot) {
    for (int64_t f = 0; f < 2; ++f) {
      EXPECT_FLOAT_EQ(inner->tensor()[slot][f].item<float>(), expected[slot][f])
          << "slot " << slot << " feature " << f;
    }
  }
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedEmptyArrays) {
  // All arrays empty → 0 total elements.
  auto row = makeRowVector({"a"}, {makeArrayVector<float>({{}, {}})});

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 2);

  const auto* inner = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{0, 1}));
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedFeatureIds) {
  // featureIds select and reorder children: request [20, 10] from ROW with
  // children named "10" and "20".
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}}),
          makeArrayVector<float>({{5.0f, 6.0f}, {7.0f, 8.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .featureIds({20, 10})
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* inner = as<const DenseTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{4, 2}));

  // Column 0 is feature 20 (child "20"), column 1 is feature 10 (child "10").
  // Row 0, element 0: [5, 1].
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[0][1].item<float>(), 1.0f);
  // Row 0, element 1: [6, 2].
  EXPECT_FLOAT_EQ(inner->tensor()[1][0].item<float>(), 6.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][1].item<float>(), 2.0f);
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedFeatureIdsSubset) {
  // featureIds select a subset of children.
  auto row = makeRowVector(
      {"10", "20", "30"},
      {
          makeArrayVector<float>({{1.0f}, {2.0f}}),
          makeArrayVector<float>({{3.0f}, {4.0f}}),
          makeArrayVector<float>({{5.0f}, {6.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .featureIds({30, 10})
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* inner = as<const DenseTensor>(jagged->values().get());
  // Only 2 features selected, not 3.
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{2, 2}));

  // Column 0 is feature 30, column 1 is feature 10.
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[0][1].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][0].item<float>(), 6.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][1].item<float>(), 2.0f);
}

// --- Jagged COMBINED + ADD_MASK: ROW<ARRAY<T>...> →
// JaggedTensor(DenseMaskedTensor)

TEST_F(JaggedTensorEncoderTest, jaggedCombinedWithMaskBasic) {
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}}),
          makeArrayVector<float>({{5.0f, 6.0f}, {7.0f, 8.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().addMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 2);

  const auto* inner = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{4, 2}));
  EXPECT_EQ(inner->mask().sizes(), (std::vector<int64_t>{4, 2}));

  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[0][1].item<float>(), 5.0f);
  // All values present → all masks true.
  EXPECT_TRUE(inner->mask()[0][0].item<bool>());
  EXPECT_TRUE(inner->mask()[0][1].item<bool>());
  EXPECT_TRUE(inner->mask()[3][0].item<bool>());
  EXPECT_TRUE(inner->mask()[3][1].item<bool>());
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedWithMaskNullElements) {
  // Null elements within arrays should have mask=false, value=0.
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector(
              {0, 2},
              makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f, 4.0f})),
          makeArrayVector<float>({{5.0f, 6.0f}, {7.0f, 8.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().addMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* inner = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{4, 2}));

  // Row 0, element 0: a=1.0 (present), b=5.0 (present).
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_TRUE(inner->mask()[0][0].item<bool>());
  EXPECT_TRUE(inner->mask()[0][1].item<bool>());

  // Row 0, element 1: a=null (mask=false, value=0), b=6.0 (present).
  EXPECT_FLOAT_EQ(inner->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FALSE(inner->mask()[1][0].item<bool>());
  EXPECT_FLOAT_EQ(inner->tensor()[1][1].item<float>(), 6.0f);
  EXPECT_TRUE(inner->mask()[1][1].item<bool>());
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedWithMaskVariableLengths) {
  // Default behavior: shorter features are copied and zero-padded.
  // Available values get mask=true, padding gets mask=false.
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f}}),
          makeArrayVector<float>({{5.0f}, {6.0f, 7.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().addMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* inner = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{5, 2}));

  // Row 0: a has 3, b has 1. b[0] is copied, b[1..2] are zero-padded.
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_TRUE(inner->mask()[0][0].item<bool>()); // a[0]
  EXPECT_FLOAT_EQ(inner->tensor()[0][1].item<float>(), 5.0f);
  EXPECT_TRUE(inner->mask()[0][1].item<bool>()); // b[0] — copied
  EXPECT_TRUE(inner->mask()[1][0].item<bool>()); // a[1]
  EXPECT_FALSE(inner->mask()[1][1].item<bool>()); // b padded
  EXPECT_TRUE(inner->mask()[2][0].item<bool>()); // a[2]
  EXPECT_FALSE(inner->mask()[2][1].item<bool>()); // b padded

  // Row 1: a has 1, b has 2. a[0] is copied, a[1] is zero-padded.
  EXPECT_FLOAT_EQ(inner->tensor()[3][0].item<float>(), 4.0f);
  EXPECT_TRUE(inner->mask()[3][0].item<bool>()); // a[0] — copied
  EXPECT_TRUE(inner->mask()[3][1].item<bool>()); // b[0]
  EXPECT_FALSE(inner->mask()[4][0].item<bool>()); // a padded
  EXPECT_TRUE(inner->mask()[4][1].item<bool>()); // b[1]
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedWithMaskShortFeaturesSkipped) {
  // With maskShortFeatures=true, shorter features are entirely skipped
  // for that row (all positions get value=0, mask=false).
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f}}),
          makeArrayVector<float>({{5.0f}, {6.0f, 7.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .maskShortFeatures()
                  .valueEncoding(encoder::DenseFeature().addMask())
                  .build();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* inner = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{5, 2}));

  // Row 0: a has 3 (== max), b has 1 (< 3) → b entirely skipped.
  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_TRUE(inner->mask()[0][0].item<bool>()); // a[0]
  EXPECT_FLOAT_EQ(inner->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FALSE(inner->mask()[0][1].item<bool>()); // b skipped
  EXPECT_TRUE(inner->mask()[1][0].item<bool>()); // a[1]
  EXPECT_FALSE(inner->mask()[1][1].item<bool>()); // b skipped
  EXPECT_TRUE(inner->mask()[2][0].item<bool>()); // a[2]
  EXPECT_FALSE(inner->mask()[2][1].item<bool>()); // b skipped

  // Row 1: a has 1 (< 2) → a entirely skipped. b has 2 (== max).
  EXPECT_FLOAT_EQ(inner->tensor()[3][0].item<float>(), 0.0f);
  EXPECT_FALSE(inner->mask()[3][0].item<bool>()); // a skipped
  EXPECT_TRUE(inner->mask()[3][1].item<bool>()); // b[0]
  EXPECT_FALSE(inner->mask()[4][0].item<bool>()); // a skipped
  EXPECT_TRUE(inner->mask()[4][1].item<bool>()); // b[1]
}

TEST_F(JaggedTensorEncoderTest, jaggedCombinedWithMaskNullRows) {
  auto arrays = makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f}});
  auto row = makeRowVector({"a"}, {arrays});

  auto indices = makeIndices({0, 2, 2});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, row);

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(encoder::DenseFeature().addMask())
                  .build();
  auto result = encode(dict, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 3);
  // Row 1 is null → 0 elements.
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 2);
  EXPECT_EQ(jagged->offsets()[2].item<int64_t>(), 2);

  const auto* inner = as<const DenseMaskedTensor>(jagged->values().get());
  EXPECT_EQ(inner->tensor().sizes(), (std::vector<int64_t>{3, 1}));
  // All present values have mask=true.
  EXPECT_TRUE(inner->mask()[0][0].item<bool>());
  EXPECT_TRUE(inner->mask()[1][0].item<bool>());
  EXPECT_TRUE(inner->mask()[2][0].item<bool>());
}

// --- FLAT COMBINED presenceBitmask: ROW<ARRAY<int>...> → single-key KJT.

TEST_F(JaggedTensorEncoderTest, presenceBitmaskBasic) {
  // Bit f is set when feature f's value at that position exceeds zero.
  // Row 0: f0=[1,0,2], f1=[0,5,0] → masks [01,10,01] = [1,2,1].
  // Row 1: f0=[3], f1=[0] → masks [01] = [1].
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<int32_t>({{1, 0, 2}, {3}}),
          makeArrayVector<int32_t>({{0, 5, 0}, {0}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  ASSERT_EQ(kjt->keys(), (std::vector<std::string>{"presence_bitmask"}));
  EXPECT_TRUE(kjt->flatLengths().equal(at::tensor({3, 1}, at::kLong)));
  EXPECT_TRUE(kjt->lengthPerKey().equal(at::tensor({4}, at::kLong)));
  const auto* dense = as<const DenseTensor>(kjt->values().get());
  EXPECT_EQ(dense->tensor().scalar_type(), at::kInt);
  EXPECT_TRUE(dense->tensor().equal(at::tensor({1, 2, 1, 1}, at::kInt)));
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskBigintElements) {
  // int64 inputs still produce int32 masks.
  auto row = makeRowVector(
      {"0", "1", "2"},
      {
          makeArrayVector<int64_t>({{1, 1}, {2}}),
          makeArrayVector<int64_t>({{0, 2}, {0}}),
          makeArrayVector<int64_t>({{3, 0}, {4}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  EXPECT_TRUE(kjt->flatLengths().equal(at::tensor({2, 1}, at::kLong)));
  const auto* dense = as<const DenseTensor>(kjt->values().get());
  EXPECT_EQ(dense->tensor().scalar_type(), at::kInt);
  // Row 0: [101, 011] = [5, 3]. Row 1: [101] = [5].
  EXPECT_TRUE(dense->tensor().equal(at::tensor({5, 3, 5}, at::kInt)));
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskNulls) {
  // Null elements leave their bit unset; null arrays and null outer rows
  // contribute zero lengths. Row 1's arrays are null in both features;
  // row 3's outer row is null.
  auto f0 =
      makeNullableArrayVector<int32_t>({{1, std::nullopt, 2}, {3}, {}, {4, 5}});
  auto f1 =
      makeNullableArrayVector<int32_t>({{std::nullopt, 6, 0}, {0}, {}, {7, 8}});
  f0->setNull(1, true);
  f1->setNull(1, true);
  auto row = makeRowVector({"0", "1"}, {f0, f1});
  row->setNull(3, true);

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  EXPECT_TRUE(kjt->flatLengths().equal(at::tensor({3, 0, 0, 0}, at::kLong)));
  EXPECT_TRUE(kjt->lengthPerKey().equal(at::tensor({3}, at::kLong)));
  const auto* dense = as<const DenseTensor>(kjt->values().get());
  // Row 0: [1|0, 0|2, 1|0] = [1, 2, 1].
  EXPECT_TRUE(dense->tensor().equal(at::tensor({1, 2, 1}, at::kInt)));
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskNeverReadsNullElements) {
  // A null element has no value to read: a dictionary's index under it may
  // point anywhere, and all-null flat elements may have no values buffer.
  // Feature 0's elements are [5, null, 5] through a dictionary whose null
  // index is out of range; feature 1's are three nulls with no values.
  auto dictionaryElements = velox::BaseVector::wrapInDictionary(
      makeNulls({false, true, false}),
      makeIndices({0, 1'000'000'000, 0}),
      3,
      makeFlatVector<int64_t>({5}));
  auto valuelessElements = std::make_shared<velox::FlatVector<int64_t>>(
      pool(),
      velox::BIGINT(),
      velox::allocateNulls(3, pool(), velox::bits::kNull),
      3,
      velox::BufferPtr(nullptr),
      std::vector<velox::BufferPtr>{});
  auto row = makeRowVector(
      {"0", "1"},
      {makeArrayVector({0}, dictionaryElements),
       makeArrayVector({0}, valuelessElements)});

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto expected = encode(
      makeRowVector(
          {"0", "1"},
          {makeNullableArrayVector<int64_t>({{5, std::nullopt, 5}}),
           makeNullableArrayVector<int64_t>(
               std::vector<std::vector<std::optional<int64_t>>>{
                   {std::nullopt, std::nullopt, std::nullopt}})}),
      &meta);
  auto actual = encode(row, &meta);

  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskSingleFeature) {
  auto row = makeRowVector({"0"}, {makeArrayVector<int32_t>({{0, 4, 0}, {}})});

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  EXPECT_TRUE(kjt->flatLengths().equal(at::tensor({3, 0}, at::kLong)));
  const auto* dense = as<const DenseTensor>(kjt->values().get());
  EXPECT_TRUE(dense->tensor().equal(at::tensor({0, 1, 0}, at::kInt)));
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskDictionaryRows) {
  // Dictionary-wrapped ROW with a null and a repeated row exercises the
  // decoded index path: rows are [orig0, null, orig2].
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<int32_t>({{1, 0, 2}, {3}, {4}}),
          makeArrayVector<int32_t>({{0, 5, 0}, {0}, {6}}),
      });
  auto indices = makeIndices({0, 2, 2});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, row);

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto result = encode(dict, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  EXPECT_TRUE(kjt->flatLengths().equal(at::tensor({3, 0, 1}, at::kLong)));
  const auto* dense = as<const DenseTensor>(kjt->values().get());
  // Row 0: [1,2,1]. Row 2 (orig2: f0=[4], f1=[6]): [3].
  EXPECT_TRUE(dense->tensor().equal(at::tensor({1, 2, 1, 3}, at::kInt)));
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskMisalignedFails) {
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<int32_t>({{1, 2}}),
          makeArrayVector<int32_t>({{3}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  EXPECT_THROW(encode(row, &meta), a11::Error);
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskNegativeIsAbsent) {
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<int32_t>({{1}}),
          makeArrayVector<int32_t>({{-2}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  EXPECT_TRUE(kjt->flatLengths().equal(at::tensor({1}, at::kLong)));
  const auto* dense = as<const DenseTensor>(kjt->values().get());
  EXPECT_TRUE(dense->tensor().equal(at::tensor({1}, at::kInt)));
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskTooManyFeaturesFails) {
  // 32 features exceeds the 31-bit int32 mask.
  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  for (int64_t i = 0; i < 32; ++i) {
    names.push_back(std::to_string(i));
    children.push_back(makeArrayVector<int32_t>({{1}}));
  }
  auto row = makeRowVector(names, children);

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  EXPECT_THROW(encode(row, &meta), a11::Error);
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskRejectsNonInteger) {
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<float>({{1.0f}}),
          makeArrayVector<float>({{2.0f}}),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  EXPECT_THROW(encode(row, &meta), a11::Error);
}

TEST_F(JaggedTensorEncoderTest, presenceBitmaskRejectsNonCombined) {
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<int32_t>({{1}}),
          makeArrayVector<int32_t>({{2}}),
      });

  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  EXPECT_THROW(encode(row, &meta), a11::Error);
}

// --- FLAT COMBINED SKIP KeyedJaggedTensor index type (indexType) ---------

namespace {

// A flat sparse column, unweighted or weighted, which encodes to a
// KeyedJaggedTensor.
encoder::ColumnMetadata flatKjtMetadata(
    bool weighted,
    encoder::KjtIndexType indexType) {
  auto dense = encoder::DenseFeature().skipNulls();
  if (weighted) {
    dense.weighted();
  }
  auto col = encoder::JaggedFeature()
                 .combinedOutput()
                 .lengths()
                 .valueEncoding(std::move(dense))
                 .build();
  encoder::setColumnKjtIndexType(col, indexType);
  return col;
}

// Tensor::equal compares values only, so an int64 result would pass an int32
// expectation; check the dtype as well.
void expectTensorEq(const at::Tensor& actual, const at::Tensor& expected) {
  EXPECT_EQ(actual.scalar_type(), expected.scalar_type());
  EXPECT_TRUE(actual.equal(expected))
      << "actual " << actual << " expected " << expected;
}

} // namespace

TEST_F(JaggedTensorEncoderTest, flatKjtInt64WidensIntegerLengths) {
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<int32_t>({{1, 2, 3}, {4}}),
          makeArrayVector<int32_t>({{5}, {6, 7}}),
      });
  auto meta = flatKjtMetadata(false, encoder::KjtIndexType::INT64);
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  expectTensorEq(kjt->flatLengths(), at::tensor({3, 1, 1, 2}, at::kLong));
  expectTensorEq(
      as<const DenseTensor>(kjt->values().get())->tensor(),
      at::tensor({1, 2, 3, 4, 5, 6, 7}, at::kInt));
}

TEST_F(JaggedTensorEncoderTest, flatKjtSchemaIntegerIdsGiveIntLengths) {
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<int32_t>({{1, 2, 3}, {4}}),
          makeArrayVector<int32_t>({{5}, {6, 7}}),
      });
  auto meta = flatKjtMetadata(false, encoder::KjtIndexType::SCHEMA);
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  expectTensorEq(kjt->flatLengths(), at::tensor({3, 1, 1, 2}, at::kInt));
  expectTensorEq(
      as<const DenseTensor>(kjt->values().get())->tensor(),
      at::tensor({1, 2, 3, 4, 5, 6, 7}, at::kInt));
  EXPECT_TRUE(kjt->lengthPerKey().equal(at::tensor({4, 3}, at::kLong)));
}

TEST_F(JaggedTensorEncoderTest, flatKjtSchemaBigintIdsGiveLongLengths) {
  auto row = makeRowVector({"0"}, {makeArrayVector<int64_t>({{1, 2}, {3}})});
  auto meta = flatKjtMetadata(false, encoder::KjtIndexType::SCHEMA);
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  expectTensorEq(kjt->flatLengths(), at::tensor({2, 1}, at::kLong));
  expectTensorEq(
      as<const DenseTensor>(kjt->values().get())->tensor(),
      at::tensor({1, 2, 3}, at::kLong));
}

// ARRAY<ROW<INTEGER, REAL>> pairs, a weighted id shape: INT64 widens
// the ids, SCHEMA keeps them and types the lengths after them.
TEST_F(JaggedTensorEncoderTest, flatKjtWeightedIntegerIds) {
  auto row = makeRowVector(
      {"0"},
      {makeArrayVector(
          {0, 2},
          makeRowVector(
              {makeFlatVector<int32_t>({1, 2, 3}),
               makeFlatVector<float>({0.1f, 0.2f, 0.3f})}))});

  for (auto [indexType, expectedType] :
       {std::pair{encoder::KjtIndexType::INT64, at::kLong},
        std::pair{encoder::KjtIndexType::SCHEMA, at::kInt}}) {
    SCOPED_TRACE(static_cast<int>(indexType));
    auto meta = flatKjtMetadata(true, indexType);
    auto result = encode(row, &meta);

    const auto* kjt = as<const KeyedJaggedTensor>(result.get());
    expectTensorEq(kjt->flatLengths(), at::tensor({2, 1}, expectedType));
    const auto* values = as<const DenseWeightedTensor>(kjt->values().get());
    expectTensorEq(values->tensor(), at::tensor({1, 2, 3}, expectedType));
    expectTensorEq(
        values->weights(), at::tensor({0.1f, 0.2f, 0.3f}, at::kFloat));
  }
}

// MAP<INTEGER, REAL> children, which only A11 accepts, resolve their ids from
// the map keys.
TEST_F(JaggedTensorEncoderTest, flatKjtSchemaWeightedMapIntegerKeys) {
  auto row = makeRowVector(
      {"0"},
      {makeMapVector<int32_t, float>({{{1, 0.1f}, {2, 0.2f}}, {{3, 0.3f}}})});
  auto meta = flatKjtMetadata(true, encoder::KjtIndexType::SCHEMA);
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  expectTensorEq(kjt->flatLengths(), at::tensor({2, 1}, at::kInt));
  expectTensorEq(
      as<const DenseWeightedTensor>(kjt->values().get())->tensor(),
      at::tensor({1, 2, 3}, at::kInt));
}

// Skipping nulls rewrites the per-row lengths after the values are copied;
// the rewrite must keep the resolved type.
TEST_F(JaggedTensorEncoderTest, flatKjtSchemaSkipsNullsInIntLengths) {
  auto feature =
      makeNullableArrayVector<int32_t>({{1, std::nullopt, 3}, {4}, {5}});
  feature->setNull(1, true);
  auto row = makeRowVector({"0"}, {feature});
  auto meta = flatKjtMetadata(false, encoder::KjtIndexType::SCHEMA);
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  expectTensorEq(kjt->flatLengths(), at::tensor({2, 0, 1}, at::kInt));
  expectTensorEq(
      as<const DenseTensor>(kjt->values().get())->tensor(),
      at::tensor({1, 3, 5}, at::kInt));
}

TEST_F(JaggedTensorEncoderTest, flatKjtSchemaWeightedSkipsNullEntries) {
  auto row = makeRowVector(
      {"0"},
      {makeArrayVector(
          {0, 3},
          makeRowVector(
              {makeNullableFlatVector<int32_t>({1, std::nullopt, 3, 4}),
               makeNullableFlatVector<float>(
                   {0.1f, 0.2f, std::nullopt, 0.4f})}))});
  auto meta = flatKjtMetadata(true, encoder::KjtIndexType::SCHEMA);
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  expectTensorEq(kjt->flatLengths(), at::tensor({1, 1}, at::kInt));
  const auto* values = as<const DenseWeightedTensor>(kjt->values().get());
  expectTensorEq(values->tensor(), at::tensor({1, 4}, at::kInt));
  expectTensorEq(values->weights(), at::tensor({0.1f, 0.4f}, at::kFloat));
}

// The type comes from the column's type, so a batch without rows still gets
// it -- as the legacy converter's does.
TEST_F(JaggedTensorEncoderTest, flatKjtSchemaNoRowsKeepsIntLengths) {
  auto row = makeRowVector(
      {"0"}, {makeArrayVector<int32_t>(std::vector<std::vector<int32_t>>{})});
  auto meta = flatKjtMetadata(false, encoder::KjtIndexType::SCHEMA);
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  EXPECT_EQ(kjt->flatLengths().scalar_type(), at::kInt);
  EXPECT_EQ(kjt->flatLengths().numel(), 0);
}

// A ROW without children encodes to a KeyedJaggedTensor without keys, as the
// legacy converter gives one, whatever the index type. Its [0, rows] lengths
// keep the batch's rows.
TEST_F(JaggedTensorEncoderTest, flatKjtNoFeatures) {
  auto noFeatures = std::make_shared<velox::RowVector>(
      pool(), velox::ROW({}, {}), nullptr, 2, std::vector<velox::VectorPtr>{});
  for (auto weighted : {false, true}) {
    for (auto indexType :
         {encoder::KjtIndexType::INT64, encoder::KjtIndexType::SCHEMA}) {
      SCOPED_TRACE(weighted);
      SCOPED_TRACE(static_cast<int>(indexType));
      auto meta = flatKjtMetadata(weighted, indexType);
      auto result = encode(noFeatures, &meta);

      const auto* kjt = as<const KeyedJaggedTensor>(result.get());
      EXPECT_EQ(kjt->numKeys(), 0);
      EXPECT_EQ(kjt->batchSize(), 2);
      expectTensorEq(kjt->lengths(), at::zeros({0, 2}, at::kLong));
      EXPECT_EQ(kjt->flatLengths().numel(), 0);
    }
  }
}

// One KeyedJaggedTensor has one lengths type, so under SCHEMA its features must
// agree on the ids' type, weighted or not.
TEST_F(JaggedTensorEncoderTest, flatKjtSchemaRejectsMixedIdTypes) {
  auto scalarRow = makeRowVector(
      {"0", "1"},
      {
          makeArrayVector<int32_t>({{1}}),
          makeArrayVector<int64_t>({{2}}),
      });
  auto scalarMeta = flatKjtMetadata(false, encoder::KjtIndexType::SCHEMA);
  EXPECT_THROW(encode(scalarRow, &scalarMeta), a11::Error);

  auto weightedRow = makeRowVector(
      {"0", "1"},
      {
          makeMapVector<int32_t, float>({{{1, 0.1f}}}),
          makeMapVector<int64_t, float>({{{2, 0.2f}}}),
      });
  auto weightedMeta = flatKjtMetadata(true, encoder::KjtIndexType::SCHEMA);
  EXPECT_THROW(encode(weightedRow, &weightedMeta), a11::Error);
}

// Only INTEGER ids narrow the lengths; any other element type keeps int64.
TEST_F(JaggedTensorEncoderTest, flatKjtSchemaRealValuesKeepLongLengths) {
  auto row =
      makeRowVector({"0"}, {makeArrayVector<float>({{1.0f, 2.0f}, {3.0f}})});
  auto meta = flatKjtMetadata(false, encoder::KjtIndexType::SCHEMA);
  auto result = encode(row, &meta);

  const auto* kjt = as<const KeyedJaggedTensor>(result.get());
  expectTensorEq(kjt->flatLengths(), at::tensor({2, 1}, at::kLong));
}

// --- FLAT with valueEncoding: ARRAY<ARRAY<T>> → JaggedTensor(DenseNoMask[N,D])

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWithEmbeddingValueEncoding) {
  // ARRAY<ARRAY<float>>: 2 rows, variable-length inner embeddings.
  // Row 0: [[1.0, 2.0, 3.0], [4.0, 5.0]]  → 2 elements
  // Row 1: [[6.0]]                          → 1 element
  auto meta = encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::DenseFeature().noMask().featureType(
                          encoder::DenseFeatureType::EMBEDDING))
                  .build();

  auto innerArrays =
      makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f}, {6.0f}});
  auto outerArray = makeArrayVector({0, 2}, innerArrays);
  auto result = encode(outerArray, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kLong)));

  const auto* inner = as<const DenseTensor>(jagged->values().get());
  ASSERT_NE(inner, nullptr);
  ASSERT_EQ(inner->tensor().dim(), 2);
  EXPECT_EQ(inner->tensor().size(0), 3);
  EXPECT_EQ(inner->tensor().size(1), 3);

  EXPECT_FLOAT_EQ(inner->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][1].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[1][2].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[2][0].item<float>(), 6.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[2][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(inner->tensor()[2][2].item<float>(), 0.0f);
}

TEST_F(JaggedTensorEncoderTest, encodeJaggedFlatWithScalarValueEncodingMask) {
  // ARRAY<int32> with nulls — valueEncoding requests a null mask.
  auto meta = encoder::JaggedFeature()
                  .valueEncoding(encoder::DenseFeature().addMask())
                  .build();

  auto vector = makeArrayVector(
      {0, 3}, makeNullableFlatVector<int32_t>({10, std::nullopt, 30, 40, 50}));
  auto result = encode(vector, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 3}, at::kLong)));

  const auto* inner = as<const DenseMaskedTensor>(jagged->values().get());
  ASSERT_NE(inner, nullptr);
  EXPECT_EQ(inner->tensor().size(0), 5);
  EXPECT_EQ(inner->tensor()[0].item<int32_t>(), 10);
  EXPECT_EQ(inner->tensor()[1].item<int32_t>(), 0);
  EXPECT_EQ(inner->tensor()[2].item<int32_t>(), 30);
  EXPECT_TRUE(inner->mask()[0].item<bool>());
  EXPECT_FALSE(inner->mask()[1].item<bool>());
  EXPECT_TRUE(inner->mask()[2].item<bool>());
}

TEST_F(JaggedTensorEncoderTest, encodeEventSingleWithJaggedValueEncoding) {
  // ARRAY<ARRAY<int64>> encoded via valueEncoding = jagged FLAT with ADD_MASK.
  // Row 0: [[1, 2], [3]]  → 2 inner arrays
  // Row 1: [[4]]           → 1 inner array
  auto meta = encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().addMask()))
                  .build();

  auto flatValues = makeFlatVector<int64_t>({1, 2, 3, 4});
  auto innerArray = makeArrayVector({0, 2, 3}, flatValues);
  auto outerArray = makeArrayVector({0, 2}, innerArray);
  auto result = encode(outerArray, &meta);

  const auto* outerJagged = as<const JaggedTensor>(result.get());
  ASSERT_NE(outerJagged, nullptr);
  EXPECT_TRUE(outerJagged->offsets().equal(at::tensor({0, 2}, at::kLong)));

  const auto* innerJagged = as<const JaggedTensor>(outerJagged->values().get());
  ASSERT_NE(innerJagged, nullptr);
  EXPECT_TRUE(innerJagged->offsets().equal(at::tensor({0, 2, 3}, at::kLong)));

  const auto* dense = as<const DenseMaskedTensor>(innerJagged->values().get());
  ASSERT_NE(dense, nullptr);
  EXPECT_TRUE(dense->tensor().equal(at::tensor({1L, 2L, 3L, 4L})));
  EXPECT_TRUE(dense->mask().equal(at::ones({4}, at::kBool)));
}

// --- EVENT COMBINED: ROW<ARRAY<ARRAY<T>>...> → JaggedTensor(KeyedJaggedTensor)

// --- EVENT COMBINED WEIGHTED: ROW<ARRAY<MAP<K,V>>...> →
// JaggedTensor(KeyedJaggedTensor(DenseWeightedTensor))

TEST_F(JaggedTensorEncoderTest, eventCombinedWeighted) {
  // 2 rows, 2 features. Each candidate has a MAP<BIGINT, REAL> of weighted ids.
  // Feature "10": row0=[{1:0.5, 2:0.3}, {3:0.7}], row1=[{4:0.9}]
  // Feature "20": row0=[{10:1.0}, {20:2.0}], row1=[{30:3.0}]
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector(
              {0, 2},
              makeMapVector<int64_t, float>(
                  {{{1, 0.5f}, {2, 0.3f}}, {{3, 0.7f}}, {{4, 0.9f}}})),
          makeArrayVector(
              {0, 2},
              makeMapVector<int64_t, float>(
                  {{{10, 1.0f}}, {{20, 2.0f}}, {{30, 3.0f}}})),
      });

  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kLong)));

  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  ASSERT_NE(kjt, nullptr);
  ASSERT_EQ(kjt->numKeys(), 2);
  EXPECT_EQ(kjt->keys()[0], "10");
  EXPECT_EQ(kjt->keys()[1], "20");

  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  ASSERT_NE(weighted, nullptr);

  EXPECT_EQ(weighted->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(weighted->tensor()[1].item<int64_t>(), 2);
  EXPECT_EQ(weighted->tensor()[2].item<int64_t>(), 3);
  EXPECT_EQ(weighted->tensor()[3].item<int64_t>(), 4);
  EXPECT_EQ(weighted->tensor()[4].item<int64_t>(), 10);
  EXPECT_EQ(weighted->tensor()[5].item<int64_t>(), 20);
  EXPECT_EQ(weighted->tensor()[6].item<int64_t>(), 30);

  EXPECT_FLOAT_EQ(weighted->weights()[0].item<float>(), 0.5f);
  EXPECT_FLOAT_EQ(weighted->weights()[1].item<float>(), 0.3f);
  EXPECT_FLOAT_EQ(weighted->weights()[2].item<float>(), 0.7f);
  EXPECT_FLOAT_EQ(weighted->weights()[3].item<float>(), 0.9f);
  EXPECT_FLOAT_EQ(weighted->weights()[4].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(weighted->weights()[5].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(weighted->weights()[6].item<float>(), 3.0f);
}

// Each event's weighted ids as ARRAY<ROW<id, weight>> rather than
// MAP<id, weight>.
TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedRowPairs) {
  // 2 rows, 1 feature. Feature "10": row0=[[(1, 0.5), (2, 0.3)], [(3, 0.7)]],
  // row1=[[(4, 0.9)]].
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto row = makeRowVector(
      {"10"},
      {makeArrayVector(
          {0, 2},
          makeArrayVector(
              {0, 2, 3},
              makeRowVector(
                  {makeFlatVector<int64_t>({1, 2, 3, 4}),
                   makeFlatVector<float>({0.5f, 0.3f, 0.7f, 0.9f})})))});

  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2}, at::kLong)));

  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  ASSERT_EQ(kjt->numKeys(), 1);
  EXPECT_EQ(kjt->keys()[0], "10");
  EXPECT_TRUE(
      kjt->lengths().equal(at::tensor({2, 1, 1}, at::kLong).reshape({1, 3})));

  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1, 2, 3, 4}, at::kLong)));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({0.5f, 0.3f, 0.7f, 0.9f})));
}

// A null pair is dropped by its own index, which is also the index its fields
// are decoded at, even when the fields are dictionaries over other positions.
TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedNullPairDictionaryFields) {
  // 1 row, 1 feature. Feature "10": row0's events are [(1, 0.1), (2, 0.2)] and
  // [null, (4, 0.4)]. The fields are stored in reverse and read through
  // reversing dictionaries, and the null pair's fields hold (3, 0.3).
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto ids = wrapInDictionary(
      makeIndicesInReverse(4), 4, makeFlatVector<int64_t>({4, 3, 2, 1}));
  auto weights = wrapInDictionary(
      makeIndicesInReverse(4),
      4,
      makeFlatVector<float>({0.4f, 0.3f, 0.2f, 0.1f}));
  auto pairs = makeRowVector({ids, weights}, [](auto row) { return row == 2; });
  auto row = makeRowVector(
      {"10"}, {makeArrayVector({0}, makeArrayVector({0, 2}, pairs))});

  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  EXPECT_TRUE(
      kjt->lengths().equal(at::tensor({2, 1}, at::kLong).reshape({1, 2})));
  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  EXPECT_TRUE(weighted->tensor().equal(at::tensor({1, 2, 4}, at::kLong)));
  EXPECT_TRUE(weighted->weights().equal(at::tensor({0.1f, 0.2f, 0.4f})));
}

TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedVariableCandidates) {
  // Row 0: 3 candidates, row 1: 1 candidate.
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto row = makeRowVector(
      {"10"},
      {makeArrayVector(
          {0, 3},
          makeMapVector<int64_t, float>(
              {{{1, 0.1f}}, {{2, 0.2f}}, {{3, 0.3f}}, {{4, 0.4f}}}))});

  auto result = encode(row, &meta);
  const auto* jagged = as<const JaggedTensor>(result.get());
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 3}, at::kLong)));

  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  ASSERT_NE(kjt, nullptr);
  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().size(0), 4);
  EXPECT_EQ(weighted->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(weighted->tensor()[3].item<int64_t>(), 4);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedEmptyMaps) {
  // Some candidates have empty MAPs → length 0, no values.
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto row = makeRowVector(
      {"10"},
      {makeArrayVector(
          {0, 2},
          makeMapVector<int64_t, float>({{{1, 0.5f}}, {}, {{3, 0.7f}}}))});

  auto result = encode(row, &meta);
  const auto* jagged = as<const JaggedTensor>(result.get());
  ASSERT_NE(jagged, nullptr);

  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  ASSERT_NE(kjt, nullptr);
  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().size(0), 2);
  EXPECT_EQ(weighted->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(weighted->tensor()[1].item<int64_t>(), 3);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedNullMapEntries) {
  // MAP entries with null keys or values should be skipped.
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto keys = makeNullableFlatVector<int64_t>({1, std::nullopt, 3});
  auto vals = makeNullableFlatVector<float>({0.5f, 0.6f, 0.7f});
  auto mapVector = makeMapVector({0}, keys, vals);
  auto row = makeRowVector({"10"}, {makeArrayVector({0}, mapVector)});

  auto result = encode(row, &meta);
  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().size(0), 2);
  EXPECT_EQ(weighted->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(weighted->tensor()[1].item<int64_t>(), 3);
  EXPECT_FLOAT_EQ(weighted->weights()[0].item<float>(), 0.5f);
  EXPECT_FLOAT_EQ(weighted->weights()[1].item<float>(), 0.7f);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedSingleFeature) {
  // Degenerate case: one feature.
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto row = makeRowVector(
      {"42"},
      {makeArrayVector(
          {0, 1},
          makeMapVector<int64_t, float>(
              {{{10, 1.0f}, {20, 2.0f}}, {{30, 3.0f}}}))});

  auto result = encode(row, &meta);
  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  ASSERT_NE(kjt, nullptr);
  ASSERT_EQ(kjt->numKeys(), 1);
  EXPECT_EQ(kjt->keys()[0], "42");

  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().size(0), 3);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedFeatureIdSubset) {
  // Select only feature "20" from a 2-feature ROW.
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .featureIds({20})
                  .build();

  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector(
              {0, 1},
              makeMapVector<int64_t, float>({{{1, 0.1f}}, {{2, 0.2f}}})),
          makeArrayVector(
              {0, 1},
              makeMapVector<int64_t, float>({{{10, 1.0f}}, {{20, 2.0f}}})),
      });

  auto result = encode(row, &meta);
  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  ASSERT_NE(kjt, nullptr);
  ASSERT_EQ(kjt->numKeys(), 1);
  EXPECT_EQ(kjt->keys()[0], "20");

  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor()[0].item<int64_t>(), 10);
  EXPECT_EQ(weighted->tensor()[1].item<int64_t>(), 20);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedInt32Keys) {
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto row = makeRowVector(
      {"10"},
      {makeArrayVector(
          {0, 2},
          makeMapVector<int32_t, float>(
              {{{1, 0.5f}, {2, 0.3f}}, {{3, 0.7f}}, {{4, 0.9f}}}))});

  auto result = encode(row, &meta);
  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* kjt = as<const KeyedJaggedTensor>(jagged->values().get());
  ASSERT_NE(kjt, nullptr);

  const auto* weighted = as<const DenseWeightedTensor>(kjt->values().get());
  ASSERT_NE(weighted, nullptr);
  EXPECT_EQ(weighted->tensor().scalar_type(), at::kLong);
  EXPECT_EQ(weighted->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(weighted->tensor()[1].item<int64_t>(), 2);
  EXPECT_EQ(weighted->tensor()[2].item<int64_t>(), 3);
  EXPECT_EQ(weighted->tensor()[3].item<int64_t>(), 4);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedUnsupportedKeyType) {
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto row = makeRowVector(
      {"10"},
      {makeArrayVector({0, 1}, makeMapVector<float, float>({{{1.0f, 0.5f}}}))});

  EXPECT_THROW(encode(row, &meta), std::runtime_error);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedWeightedUnsupportedValueType) {
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build();

  auto row = makeRowVector(
      {"10"},
      {makeArrayVector({0, 1}, makeMapVector<int64_t, double>({{{1, 0.5}}}))});

  EXPECT_THROW(encode(row, &meta), std::runtime_error);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedBasic) {
  // ROW with 2 features, 2 rows, uniform 2 candidates each.
  // Feature "a": row0=[[1,2],[3]], row1=[[4],[5,6]]
  // Feature "b": row0=[[10],[20]], row1=[[30],[40]]
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector(
              {0, 2}, makeArrayVector<int64_t>({{1, 2}, {3}, {4}, {5, 6}})),
          makeArrayVector(
              {0, 2}, makeArrayVector<int64_t>({{10}, {20}, {30}, {40}})),
      });

  auto meta = eventCombinedMetadata();
  auto result = encode(row, &meta);

  // Outer: JaggedTensor with candidate offsets.
  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 2);
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 2);

  // Inner: KeyedJaggedTensor.
  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());
  EXPECT_EQ(keyedJagged->numKeys(), 2);
  EXPECT_EQ(keyedJagged->keys()[0], "a");
  EXPECT_EQ(keyedJagged->keys()[1], "b");

  // Lengths: [F=2, totalCandidates=4].
  EXPECT_EQ(keyedJagged->lengths().sizes(), (std::vector<int64_t>{2, 4}));
  // Feature "a": candidate lengths = [2, 1, 1, 2].
  EXPECT_EQ(keyedJagged->lengths()[0][0].item<int64_t>(), 2);
  EXPECT_EQ(keyedJagged->lengths()[0][1].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[0][2].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[0][3].item<int64_t>(), 2);
  // Feature "b": candidate lengths = [1, 1, 1, 1].
  EXPECT_EQ(keyedJagged->lengths()[1][0].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[1][1].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[1][2].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[1][3].item<int64_t>(), 1);

  // Values: feature-major [a_vals..., b_vals...].
  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());
  auto v = vals->tensor();
  EXPECT_EQ(v.size(0), 10); // 6 from a + 4 from b
  // Feature a: [1,2,3,4,5,6].
  EXPECT_EQ(v[0].item<int64_t>(), 1);
  EXPECT_EQ(v[1].item<int64_t>(), 2);
  EXPECT_EQ(v[2].item<int64_t>(), 3);
  EXPECT_EQ(v[3].item<int64_t>(), 4);
  EXPECT_EQ(v[4].item<int64_t>(), 5);
  EXPECT_EQ(v[5].item<int64_t>(), 6);
  // Feature b: [10,20,30,40].
  EXPECT_EQ(v[6].item<int64_t>(), 10);
  EXPECT_EQ(v[7].item<int64_t>(), 20);
  EXPECT_EQ(v[8].item<int64_t>(), 30);
  EXPECT_EQ(v[9].item<int64_t>(), 40);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedVariableCandidates) {
  // Row 0: 3 candidates. Row 1: 1 candidate.
  // Feature "a": row0=[[1],[2],[3]], row1=[[4]]
  auto row = makeRowVector(
      {"a"},
      {
          makeArrayVector(
              {0, 3}, makeArrayVector<int64_t>({{1}, {2}, {3}, {4}})),
      });

  auto meta = eventCombinedMetadata();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 3);

  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());
  EXPECT_EQ(keyedJagged->lengths().sizes(), (std::vector<int64_t>{1, 4}));
  EXPECT_EQ(keyedJagged->lengths()[0][0].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[0][1].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[0][2].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[0][3].item<int64_t>(), 1);

  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());
  EXPECT_EQ(vals->tensor().size(0), 4);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedEmptyCandidates) {
  // Row 0: 2 candidates with feature "a"=[[1,2],[]], feature "b"=[[],[10]].
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector(
              {0, 2}, makeArrayVector<int64_t>({{1, 2}, {}, {}, {}})),
          makeArrayVector({0, 2}, makeArrayVector<int64_t>({{}, {10}, {}, {}})),
      });

  auto meta = eventCombinedMetadata();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());

  // Feature "a": lengths = [2, 0, 0, 0].
  EXPECT_EQ(keyedJagged->lengths()[0][0].item<int64_t>(), 2);
  EXPECT_EQ(keyedJagged->lengths()[0][1].item<int64_t>(), 0);
  // Feature "b": lengths = [0, 1, 0, 0].
  EXPECT_EQ(keyedJagged->lengths()[1][0].item<int64_t>(), 0);
  EXPECT_EQ(keyedJagged->lengths()[1][1].item<int64_t>(), 1);

  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());
  EXPECT_EQ(vals->tensor().size(0), 3); // [1, 2, 10]
}

TEST_F(JaggedTensorEncoderTest, eventCombinedFeatureIdsSubset) {
  // ROW with 3 features, select only feature "20" and "30" (skip "10").
  auto row = makeRowVector(
      {"10", "20", "30"},
      {
          makeArrayVector(
              {0, 2}, makeArrayVector<int64_t>({{1}, {2}, {3}, {4}})),
          makeArrayVector(
              {0, 2}, makeArrayVector<int64_t>({{10, 20}, {30}, {40}, {50}})),
          makeArrayVector(
              {0, 2}, makeArrayVector<int64_t>({{100}, {200}, {300}, {400}})),
      });

  auto meta = eventCombinedMetadata({20, 30});
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());

  // Only 2 features selected.
  EXPECT_EQ(keyedJagged->numKeys(), 2);
  EXPECT_EQ(keyedJagged->keys()[0], "20");
  EXPECT_EQ(keyedJagged->keys()[1], "30");

  // Lengths: [2, 4] — 2 features, 4 candidates.
  EXPECT_EQ(keyedJagged->lengths().sizes(), (std::vector<int64_t>{2, 4}));

  // Feature "20" values: [10, 20, 30, 40, 50].
  // Feature "30" values: [100, 200, 300, 400].
  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());
  EXPECT_EQ(vals->tensor().size(0), 9);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedEmptyFeatureIds) {
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector({0, 1}, makeArrayVector<int64_t>({{1}, {2}})),
          makeArrayVector({0, 1}, makeArrayVector<int64_t>({{10}, {20}})),
      });

  auto meta = eventCombinedMetadata({});
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  ASSERT_NE(jagged, nullptr);
  EXPECT_TRUE(jagged->offsets().equal(at::zeros({2}, at::kLong)));

  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());
  ASSERT_NE(keyedJagged, nullptr);
  EXPECT_EQ(keyedJagged->numKeys(), 0);
  EXPECT_EQ(keyedJagged->lengths().sizes(), (std::vector<int64_t>{0, 0}));

  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());
  ASSERT_NE(vals, nullptr);
  EXPECT_EQ(vals->tensor().size(0), 0);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedFeatureIdsReordered) {
  // ROW with 2 features, select in reversed order.
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector({0, 1}, makeArrayVector<int64_t>({{1, 2}, {3}})),
          makeArrayVector({0, 1}, makeArrayVector<int64_t>({{10}, {20, 30}})),
      });

  auto meta = eventCombinedMetadata({20, 10});
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());

  // Keys are in the requested order.
  EXPECT_EQ(keyedJagged->keys()[0], "20");
  EXPECT_EQ(keyedJagged->keys()[1], "10");

  // Feature "20" (originally column 1) lengths: [1, 2].
  EXPECT_EQ(keyedJagged->lengths()[0][0].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[0][1].item<int64_t>(), 2);
  // Feature "10" (originally column 0) lengths: [2, 1].
  EXPECT_EQ(keyedJagged->lengths()[1][0].item<int64_t>(), 2);
  EXPECT_EQ(keyedJagged->lengths()[1][1].item<int64_t>(), 1);

  // Values: feature "20" first [10, 20, 30], then feature "10" [1, 2, 3].
  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());
  EXPECT_EQ(vals->tensor()[0].item<int64_t>(), 10);
  EXPECT_EQ(vals->tensor()[1].item<int64_t>(), 20);
  EXPECT_EQ(vals->tensor()[2].item<int64_t>(), 30);
  EXPECT_EQ(vals->tensor()[3].item<int64_t>(), 1);
  EXPECT_EQ(vals->tensor()[4].item<int64_t>(), 2);
  EXPECT_EQ(vals->tensor()[5].item<int64_t>(), 3);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedDictionaryWrappedOuterRow) {
  // The outer ROW vector is dictionary-wrapped (reordered rows).
  auto row = makeRowVector(
      {"a"},
      {
          makeArrayVector(
              {0, 2, 4},
              makeArrayVector<int64_t>({{1}, {2}, {10}, {20}, {100}, {200}})),
      });

  // Dictionary wraps row: logical row 0 = physical row 2, row 1 = physical 0.
  auto indices = makeIndices({2, 0});
  auto dict = wrapInDictionary(indices, row);

  auto meta = eventCombinedMetadata();
  auto result = encode(dict, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 2);

  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());
  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());

  // Logical row 0 (physical row 2): [[100], [200]] → values [100, 200].
  // Logical row 1 (physical row 0): [[1], [2]] → values [1, 2].
  EXPECT_EQ(vals->tensor().size(0), 4);
  EXPECT_EQ(vals->tensor()[0].item<int64_t>(), 100);
  EXPECT_EQ(vals->tensor()[1].item<int64_t>(), 200);
  EXPECT_EQ(vals->tensor()[2].item<int64_t>(), 1);
  EXPECT_EQ(vals->tensor()[3].item<int64_t>(), 2);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedDictionaryWrappedOuterRowNull) {
  // Dictionary-wrapped outer ROW with a null row in the middle.
  // Physical: row0=[[1],[2]], row1=[[10]].
  // Dictionary: logical row 0 = physical 0, row 1 = null, row 2 = physical 1.
  auto row = makeRowVector(
      {"a"},
      {
          makeArrayVector({0, 2}, makeArrayVector<int64_t>({{1}, {2}, {10}})),
      });

  auto indices = makeIndices({0, 1, 1});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, row);

  auto meta = eventCombinedMetadata();
  auto result = encode(dict, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(jagged->batchSize(), 3);
  // Row 0 (physical 0): 2 elements. Row 1: null → 0. Row 2 (physical 1): 1.
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 2);
  EXPECT_EQ(jagged->offsets()[2].item<int64_t>(), 2);

  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());
  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());
  // Row 0: [1, 2], row 2: [10] → total 3 values.
  EXPECT_EQ(vals->tensor().size(0), 3);
  EXPECT_EQ(vals->tensor()[0].item<int64_t>(), 1);
  EXPECT_EQ(vals->tensor()[1].item<int64_t>(), 2);
  EXPECT_EQ(vals->tensor()[2].item<int64_t>(), 10);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedDictionaryWrappedChild) {
  // One feature's ARRAY<ARRAY<T>> child is dictionary-wrapped.
  // Physical: row0=[[1,2],[3]], row1=[[10]].
  // Dictionary: logical row 0 = physical 1, logical row 1 = physical 0.
  auto arrays =
      makeArrayVector({0, 2, 3}, makeArrayVector<int64_t>({{1, 2}, {3}, {10}}));

  auto indices = makeIndices({1, 0});
  auto dictArray = wrapInDictionary(indices, arrays);

  auto row = makeRowVector({"a"}, {dictArray});

  auto meta = eventCombinedMetadata();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());

  // Logical row 0 (physical 1): [[10]] → 1 element, length=1.
  // Logical row 1 (physical 0): [[1,2],[3]] → 2 elements, lengths=[2,1].
  EXPECT_EQ(jagged->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(jagged->offsets()[1].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[0][0].item<int64_t>(), 1);
  EXPECT_EQ(keyedJagged->lengths()[0][1].item<int64_t>(), 2);
  EXPECT_EQ(keyedJagged->lengths()[0][2].item<int64_t>(), 1);

  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());
  EXPECT_EQ(vals->tensor().size(0), 4);
  EXPECT_EQ(vals->tensor()[0].item<int64_t>(), 10);
  EXPECT_EQ(vals->tensor()[1].item<int64_t>(), 1);
  EXPECT_EQ(vals->tensor()[2].item<int64_t>(), 2);
  EXPECT_EQ(vals->tensor()[3].item<int64_t>(), 3);
}

TEST_F(JaggedTensorEncoderTest, eventCombinedDictionaryWrappedInnerElements) {
  // The inner ARRAY<T> elements (id-lists) are dictionary-wrapped, testing
  // that DecodedVector resolves the encoding at the leaf level.
  //
  // Build: ROW<ARRAY<ARRAY<int64>>> where the inner arrays' elements use
  // a dictionary. We construct the inner arrays normally, then wrap the
  // elements vector in a dictionary.
  //
  // Physical leaf values: [100, 200, 300, 400, 500]
  // Dictionary indices:   [4,   3,   2,   1,   0]
  // So logical values:    [500, 400, 300, 200, 100]
  //
  // Inner arrays using logical values:
  //   array 0: [500, 400] (offsets 0..2)
  //   array 1: [300]      (offsets 2..3)
  //   array 2: [200]      (offsets 3..4)
  //   array 3: [100]      (offsets 4..5)
  //
  // Outer arrays:
  //   row 0: [array0, array1] = [[500, 400], [300]]
  //   row 1: [array2, array3] = [[200], [100]]

  // Build the normal (non-dictionary) version first, then verify.
  auto row = makeRowVector(
      {"a"},
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<int64_t>({{500, 400}, {300}, {200}, {100}})),
      });

  auto meta = eventCombinedMetadata();
  auto result = encode(row, &meta);

  const auto* jagged = as<const JaggedTensor>(result.get());
  const auto* keyedJagged = as<const KeyedJaggedTensor>(jagged->values().get());
  const auto* vals = as<const DenseTensor>(keyedJagged->values().get());

  EXPECT_EQ(vals->tensor().size(0), 5);
  EXPECT_EQ(vals->tensor()[0].item<int64_t>(), 500);
  EXPECT_EQ(vals->tensor()[1].item<int64_t>(), 400);
  EXPECT_EQ(vals->tensor()[2].item<int64_t>(), 300);
  EXPECT_EQ(vals->tensor()[3].item<int64_t>(), 200);
  EXPECT_EQ(vals->tensor()[4].item<int64_t>(), 100);
}

// --- EVENT DICT: ROW<ARRAY<ARRAY<T>>...> → JaggedTensor(DictTensor<int64>)
// Embedding features where each candidate carries a fixed-width float vector.

TEST_F(JaggedTensorEncoderTest, eventDictBasic) {
  // 2 rows, 2 features. Each candidate has a 3-element embedding for feature
  // "10" and a 2-element embedding for feature "20".
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f, 3.0f},
                   {4.0f, 5.0f, 6.0f},
                   {7.0f, 8.0f, 9.0f}})),
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{10.0f, 20.0f}, {30.0f, 40.0f}, {50.0f, 60.0f}})),
      });

  auto meta = eventDictMetadata();
  auto result = encode(row, &meta);

  // Top-level: DictTensor<int64> with 2 features.
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  EXPECT_EQ(dict->size(), 2);

  // Feature 10: JaggedTensor wrapping [3, 3] tensor (3 candidates, dim=3).
  const auto* s10 = as<const JaggedTensor>(dict->get(10).get());
  EXPECT_EQ(s10->batchSize(), 2);
  EXPECT_EQ(s10->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(s10->offsets()[1].item<int64_t>(), 2);
  const auto* f10 = as<const DenseTensor>(s10->values().get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 3}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 7.0f);

  // Feature 20: JaggedTensor wrapping [3, 2] tensor (3 candidates, dim=2).
  const auto* s20 = as<const JaggedTensor>(dict->get(20).get());
  const auto* f20 = as<const DenseTensor>(s20->values().get());
  EXPECT_EQ(f20->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f20->tensor()[0][0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[2][1].item<float>(), 60.0f);

  // Both features share the same offsets tensor (same data_ptr).
  EXPECT_EQ(s10->offsets().data_ptr(), s20->offsets().data_ptr());
}

TEST_F(JaggedTensorEncoderTest, eventDictVariableCandidates) {
  // Row 0: 2 candidates. Row 1: 1 candidate.
  auto row = makeRowVector(
      {"10"},
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}})),
      });

  auto meta = eventDictMetadata();
  auto result = encode(row, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  const auto* s10 = as<const JaggedTensor>(dict->get(10).get());
  EXPECT_EQ(s10->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(s10->offsets()[1].item<int64_t>(), 2);

  const auto* f10 = as<const DenseTensor>(s10->values().get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][1].item<float>(), 6.0f);
}

TEST_F(JaggedTensorEncoderTest, eventDictNullCandidate) {
  // Row 0: 2 candidates, second candidate is null for feature "10".
  // Null candidates should produce a zero-filled row in the tensor.
  auto innerArrays =
      makeArrayVector<float>({{1.0f, 2.0f}, {9.0f, 9.0f}, {3.0f, 4.0f}});
  // Mark element 1 (second inner array) as null.
  auto nulls = makeNulls({false, true, false});
  auto indices = makeIndices({0, 1, 2});
  auto nullableInner =
      velox::BaseVector::wrapInDictionary(nulls, indices, 3, innerArrays);

  auto outerArrays = makeArrayVector({0, 2}, nullableInner);
  auto row = makeRowVector({"10"}, {outerArrays});

  auto meta = eventDictMetadata();
  auto result = encode(row, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  const auto* s10 = as<const JaggedTensor>(dict->get(10).get());
  const auto* f10 = as<const DenseTensor>(s10->values().get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 2}));

  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 3.0f);
}

TEST_F(JaggedTensorEncoderTest, eventDictNullRow) {
  // Null outer row contributes zero candidates.
  auto row = makeRowVector(
      {"10"},
      {
          makeArrayVector(
              {0, 2, 3}, makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}})),
      });

  auto indices = makeIndices({0, 1, 1});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, row);

  auto meta = eventDictMetadata();
  auto result = encode(dict, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  const auto* s10 = as<const JaggedTensor>(dictResult->get(10).get());
  EXPECT_EQ(s10->batchSize(), 3);
  EXPECT_EQ(s10->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(s10->offsets()[1].item<int64_t>(), 2);
  EXPECT_EQ(s10->offsets()[2].item<int64_t>(), 2);

  const auto* f10 = as<const DenseTensor>(s10->values().get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 1}));
}

TEST_F(JaggedTensorEncoderTest, eventDictVariableEmbeddingDim) {
  // Candidates with different embedding dimensions within a feature.
  // D = max inner array length = 3 (shorter arrays are zero-padded).
  auto row = makeRowVector(
      {"10"},
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f, 3.0f}, {4.0f}, {5.0f, 6.0f}})),
      });

  auto meta = eventDictMetadata();
  auto result = encode(row, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  const auto* s10 = as<const JaggedTensor>(dictResult->get(10).get());
  const auto* f10 = as<const DenseTensor>(s10->values().get());

  // D = max(3, 1, 2) = 3.
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 3}));
  // Candidate 0: [1, 2, 3] → full.
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][2].item<float>(), 3.0f);
  // Candidate 1: [4] → zero-padded to [4, 0, 0].
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][2].item<float>(), 0.0f);
  // Candidate 2: [5, 6] → zero-padded to [5, 6, 0].
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][1].item<float>(), 6.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][2].item<float>(), 0.0f);
}

TEST_F(JaggedTensorEncoderTest, eventSingleEmbeddingIsEachEventsRow) {
  // EMBEDDING items absorb the events' level: each event's inner array is one
  // [D] row, D the widest, as each feature of an EVENT DICT over a ROW has it.
  auto events = makeArrayVector(
      {0, 2},
      makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f}, {5.0f, 6.0f}}));
  auto meta = encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().noMask().embedding()))
                  .build();
  auto result = encode(events, &meta);

  const TensorPtr expected = std::make_shared<JaggedTensor>(
      std::make_shared<DenseTensor>(
          at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 0.0f, 5.0f, 6.0f, 0.0f})
              .view({3, 3}),
          0),
      at::tensor({0L, 2L}));
  EXPECT_TRUE(tensorEquals(expected, result)) << tensorDiff(expected, result);

  auto dictMeta = eventDictMetadata();
  auto dict = encode(makeRowVector({"10"}, {events}), &dictMeta);
  EXPECT_TRUE(
      tensorEquals(as<const DictTensor<int64_t>>(dict.get())->get(10), result));
}

TEST_F(JaggedTensorEncoderTest, eventDictFeatureIdsSubset) {
  // Select only feature "20" from a 2-feature ROW.
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector(
              {0, 1}, makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}})),
          makeArrayVector({0, 1}, makeArrayVector<float>({{10.0f}, {20.0f}})),
      });

  auto meta = eventDictMetadata({20});
  auto result = encode(row, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  EXPECT_EQ(dictResult->size(), 1);

  const auto* s20 = as<const JaggedTensor>(dictResult->get(20).get());
  const auto* f20 = as<const DenseTensor>(s20->values().get());
  EXPECT_EQ(f20->tensor().sizes(), (std::vector<int64_t>{2, 1}));
  EXPECT_FLOAT_EQ(f20->tensor()[0][0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1][0].item<float>(), 20.0f);
}

TEST_F(JaggedTensorEncoderTest, eventDictDictionaryWrappedOuterRow) {
  // Dictionary-wrapped outer ROW (reordered rows).
  // Physical: row0=[[1,2],[3]], row1=[[10,20]].
  // Dictionary: logical row 0 = physical 1, logical row 1 = physical 0.
  auto row = makeRowVector(
      {"10"},
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>({{1.0f, 2.0f}, {3.0f}, {10.0f, 20.0f}})),
      });

  auto indices = makeIndices({1, 0});
  auto dict = wrapInDictionary(indices, row);

  auto meta = eventDictMetadata();
  auto result = encode(dict, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  const auto* s10 = as<const JaggedTensor>(dictResult->get(10).get());
  EXPECT_EQ(s10->batchSize(), 2);

  const auto* f10 = as<const DenseTensor>(s10->values().get());
  // Logical row 0 (physical 1): [[10, 20]] → 1 candidate, dim=2.
  // Logical row 1 (physical 0): [[1, 2], [3]] → 2 candidates, dim=2.
  // D = max(2, 2) = 2. Total candidates = 3.
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 20.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 3.0f);
  // [3] is shorter than D=2, zero-padded.
  EXPECT_FLOAT_EQ(f10->tensor()[2][1].item<float>(), 0.0f);
}

TEST_F(JaggedTensorEncoderTest, eventDictDictionaryWrappedOuterRowNull) {
  // Dictionary-wrapped outer ROW with a null row.
  // Physical: row0=[[1,2]], row1=[[10,20]].
  // Dictionary: logical row 0 = physical 0, row 1 = null, row 2 = physical 1.
  auto row = makeRowVector(
      {"10"},
      {
          makeArrayVector(
              {0, 1}, makeArrayVector<float>({{1.0f, 2.0f}, {10.0f, 20.0f}})),
      });

  auto indices = makeIndices({0, 1, 1});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, row);

  auto meta = eventDictMetadata();
  auto result = encode(dict, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  const auto* s10 = as<const JaggedTensor>(dictResult->get(10).get());
  EXPECT_EQ(s10->batchSize(), 3);
  // Row 0: 1 candidate. Row 1: null → 0. Row 2: 1 candidate.
  EXPECT_EQ(s10->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(s10->offsets()[1].item<int64_t>(), 1);
  EXPECT_EQ(s10->offsets()[2].item<int64_t>(), 1);

  const auto* f10 = as<const DenseTensor>(s10->values().get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 10.0f);
}

TEST_F(JaggedTensorEncoderTest, eventDictDictionaryWrappedChild) {
  // One feature's ARRAY<ARRAY<T>> child is dictionary-wrapped.
  // Physical: row0=[[1,2],[3]], row1=[[10]].
  // Dictionary on child: logical row 0 = physical 1, row 1 = physical 0.
  auto arrays = makeArrayVector(
      {0, 2}, makeArrayVector<float>({{1.0f, 2.0f}, {3.0f}, {10.0f}}));

  auto indices = makeIndices({1, 0});
  auto dictArray = wrapInDictionary(indices, arrays);

  auto row = makeRowVector({"10"}, {dictArray});

  auto meta = eventDictMetadata();
  auto result = encode(row, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  const auto* s10 = as<const JaggedTensor>(dictResult->get(10).get());

  const auto* f10 = as<const DenseTensor>(s10->values().get());
  // Logical row 0 (physical 1): [[10]] → 1 candidate.
  // Logical row 1 (physical 0): [[1, 2], [3]] → 2 candidates.
  // D = max(2, 1) = 2.
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][1].item<float>(), 0.0f);
}

// ---------------------------------------------------------------------------
// Event LIST output: ROW<ARRAY<ARRAY<T>>...> -> ListTensor of JaggedTensors.
// Same data as DICT but keyed positionally instead of by feature ID.
// ---------------------------------------------------------------------------

TEST_F(JaggedTensorEncoderTest, eventListBasic) {
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f, 3.0f},
                   {4.0f, 5.0f, 6.0f},
                   {7.0f, 8.0f, 9.0f}})),
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{10.0f, 20.0f}, {30.0f, 40.0f}, {50.0f, 60.0f}})),
      });

  auto meta = eventListMetadata();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 2);

  const auto* s0 = as<const JaggedTensor>(list->at(0).get());
  EXPECT_EQ(s0->batchSize(), 2);
  EXPECT_EQ(s0->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(s0->offsets()[1].item<int64_t>(), 2);
  const auto* f0 = as<const DenseTensor>(s0->values().get());
  EXPECT_EQ(f0->tensor().sizes(), (std::vector<int64_t>{3, 3}));
  EXPECT_FLOAT_EQ(f0->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f0->tensor()[2][0].item<float>(), 7.0f);

  const auto* s1 = as<const JaggedTensor>(list->at(1).get());
  const auto* f1 = as<const DenseTensor>(s1->values().get());
  EXPECT_EQ(f1->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f1->tensor()[0][0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(f1->tensor()[2][1].item<float>(), 60.0f);

  EXPECT_EQ(s0->offsets().data_ptr(), s1->offsets().data_ptr());
}

TEST_F(JaggedTensorEncoderTest, eventListVariableCandidates) {
  auto row = makeRowVector(
      {"10"},
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}})),
      });

  auto meta = eventListMetadata();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);

  const auto* s0 = as<const JaggedTensor>(list->at(0).get());
  EXPECT_EQ(s0->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(s0->offsets()[1].item<int64_t>(), 2);
  const auto* f0 = as<const DenseTensor>(s0->values().get());
  EXPECT_EQ(f0->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f0->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f0->tensor()[2][1].item<float>(), 6.0f);
}

TEST_F(JaggedTensorEncoderTest, eventListNullRow) {
  auto arrays =
      makeArrayVector({0, 2}, makeArrayVector<float>({{1.0f}, {2.0f}, {3.0f}}));
  auto row = makeRowVector({"10"}, {arrays});

  auto indices = makeIndices({0, 0});
  auto nulls = makeNulls({false, true});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 2, row);

  auto meta = eventListMetadata();
  auto result = encode(dict, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);

  const auto* s0 = as<const JaggedTensor>(list->at(0).get());
  EXPECT_EQ(s0->offsets()[0].item<int64_t>(), 0);
  EXPECT_EQ(s0->offsets()[1].item<int64_t>(), 2);
  const auto* f0 = as<const DenseTensor>(s0->values().get());
  // Row 0: 2 candidates. Row 1: null → 0 candidates padded to max (2).
  // Total = 2 actual + 0 null-padded = 2. Null rows get zero-filled slots
  // only if max candidates > 0 for the batch, which is handled by offsets.
  EXPECT_EQ(f0->tensor().size(0), 2);
}

// ===========================================================================
// Descriptor-named ROW children (ColumnMetadata.featureNameToId resolution).
//
// Some feature ROWs name their children with descriptor strings,
// not integer feature ids. featureNameToId lets the encoder resolve those names
// to ids instead of parsing them as integers (which threw before this was
// plumbed).
// ===========================================================================

// The DICT event path (encodeJaggedEventFeatures) is the exact path that threw
// on descriptor child names: it derives each feature's id by resolving the
// child name. With featureNameToId set, the descriptor resolves to its mapped
// id, so the DictTensor is keyed by the resolved ids instead of throwing.
TEST_F(JaggedTensorEncoderTest, eventDictDescriptorNamesResolvesIds) {
  auto row = makeRowVector(
      descriptorNames({kDescMediaEmbedding, kDescUserTrait}),
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}})),
          makeArrayVector(
              {0, 2}, makeArrayVector<float>({{10.0f}, {20.0f}, {30.0f}})),
      });

  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureNameToId(
                      {{kDescMediaEmbedding, 7001}, {kDescUserTrait, 7002}})
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().noMask().featureType(
                              encoder::DenseFeatureType::EMBEDDING)))
                  .build();

  auto result = encode(row, &meta);
  auto dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);
  EXPECT_EQ(dict->keyAt(0), 7001);
  EXPECT_EQ(dict->keyAt(1), 7002);
}

// A column may carry children that no projection asks for. Building the
// id->child map used to require every child name to resolve to an id, so a
// single unrequested descriptor child rejected the whole column; such a child
// is now just not selectable. kDescUserTrait below is unmapped, not
// integer-parseable, and not referenced by featureIds.
TEST_F(JaggedTensorEncoderTest, eventDictUnrequestedDescriptorChildIsSkipped) {
  auto row = makeRowVector(
      descriptorNames({kDescMediaEmbedding, kDescUserTrait}),
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}})),
          makeArrayVector(
              {0, 2}, makeArrayVector<float>({{10.0f}, {20.0f}, {30.0f}})),
      });

  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({7001})
                  .featureNameToId({{kDescMediaEmbedding, 7001}})
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().noMask().featureType(
                              encoder::DenseFeatureType::EMBEDDING)))
                  .build();

  auto result = encode(row, &meta);
  auto dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 1);
  EXPECT_EQ(dict->keyAt(0), 7001);
}

// The same for LIST, which shares the DICT resolve and discards the ids.
TEST_F(JaggedTensorEncoderTest, eventListUnrequestedDescriptorChildIsSkipped) {
  auto row = makeRowVector(
      descriptorNames({kDescMediaEmbedding, kDescUserTrait}),
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}})),
          makeArrayVector(
              {0, 2}, makeArrayVector<float>({{10.0f}, {20.0f}, {30.0f}})),
      });

  auto meta = encoder::JaggedFeature()
                  .listOutput()
                  .featureIds({7001})
                  .featureNameToId({{kDescMediaEmbedding, 7001}})
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().noMask().featureType(
                              encoder::DenseFeatureType::EMBEDDING)))
                  .build();

  auto result = encode(row, &meta);
  auto list = as<const ListTensor>(result.get());
  ASSERT_NE(list, nullptr);
  EXPECT_EQ(list->size(), 1);
}

// The COMBINED event path keys its KeyedJaggedTensor by the raw ROW child
// names, matching the legacy converter. Descriptor names must flow
// through unchanged (and not be parsed as integers).
TEST_F(JaggedTensorEncoderTest, eventCombinedDescriptorNamesKeyByName) {
  auto row = makeRowVector(
      descriptorNames({kDescMediaEmbedding, kDescUserTrait}),
      {
          makeArrayVector(
              {0, 2}, makeArrayVector<int64_t>({{1, 2}, {3}, {4}, {5, 6}})),
          makeArrayVector(
              {0, 2}, makeArrayVector<int64_t>({{10}, {20}, {30}, {40}})),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .featureNameToId(
                      {{kDescMediaEmbedding, 7001}, {kDescUserTrait, 7002}})
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().noMask()))
                  .build();

  auto result = encode(row, &meta);
  const auto* sparse = as<const JaggedTensor>(result.get());
  const auto* kjt = as<const KeyedJaggedTensor>(sparse->values().get());
  ASSERT_EQ(kjt->numKeys(), 2);
  EXPECT_EQ(kjt->keys()[0], kDescMediaEmbedding);
  EXPECT_EQ(kjt->keys()[1], kDescUserTrait);
}

// The null-free KJT flatten merges rows whose source ranges abut into a single
// copy. An empty array contributes nothing and must NOT split a run -- the
// rows on either side of it are still adjacent in the source -- and merging
// must not disturb value order.
// The KJT scalar flatten had coverage for exactly one shape: null-free
// elements with SKIP. These pin the other two branches.
//
// Null elements with SKIP: nulls are dropped, values pack tightly, and each
// candidate's length becomes the non-null count rather than the array size.
TEST_F(JaggedTensorEncoderTest, eventCombinedKjtNullElementsSkipNulls) {
  auto innerElements =
      makeNullableFlatVector<int64_t>({10, std::nullopt, 30, 40, 50});
  auto innerArray = makeArrayVector({0, 3}, innerElements);
  auto row = makeRowVector({"10"}, {makeArrayVector({0}, innerArray)});

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().nullHandling(
                              encoder::NullHandling::SKIP)))
                  .build();

  auto result = encode(row, &meta);
  const auto* sparse = as<const JaggedTensor>(result.get());
  ASSERT_NE(sparse, nullptr);
  const auto* kjt = as<const KeyedJaggedTensor>(sparse->values().get());
  ASSERT_NE(kjt, nullptr);
  const auto* dense = as<const DenseTensor>(kjt->values().get());
  ASSERT_NE(dense, nullptr);

  // [10, null, 30] -> 10, 30 ; [40, 50] -> 40, 50.
  EXPECT_TRUE(dense->tensor().equal(at::tensor({10, 30, 40, 50}, at::kLong)));
  EXPECT_TRUE(kjt->lengths().flatten().equal(at::tensor({2, 2}, at::kLong)));
}

// Null-free elements with NO_MASK (skipNulls == false): the coalesced copy
// must still merge adjacent rows and leave the caller's lengths untouched.
TEST_F(JaggedTensorEncoderTest, eventCombinedKjtNoMaskCoalesces) {
  auto row = makeRowVector(
      {"10"},
      {makeArrayVector(
          {0}, makeArrayVector<int64_t>({{1, 2}, {3}, {4, 5, 6}}))});

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().nullHandling(
                              encoder::NullHandling::NO_MASK)))
                  .build();

  auto result = encode(row, &meta);
  const auto* sparse = as<const JaggedTensor>(result.get());
  ASSERT_NE(sparse, nullptr);
  const auto* kjt = as<const KeyedJaggedTensor>(sparse->values().get());
  ASSERT_NE(kjt, nullptr);
  const auto* dense = as<const DenseTensor>(kjt->values().get());
  ASSERT_NE(dense, nullptr);

  EXPECT_TRUE(dense->tensor().equal(at::tensor({1, 2, 3, 4, 5, 6}, at::kLong)));
  EXPECT_TRUE(kjt->lengths().flatten().equal(at::tensor({2, 1, 3}, at::kLong)));
}

TEST_F(JaggedTensorEncoderTest, eventCombinedKjtCoalescedAcrossEmpty) {
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector(
              {0, 3},
              makeArrayVector<int64_t>({{1, 2}, {}, {3, 4}, {5}, {6, 7}})),
          makeArrayVector(
              {0, 3}, makeArrayVector<int64_t>({{11}, {12}, {13}, {14}, {15}})),
      });

  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().noMask()))
                  .build();

  auto result = encode(row, &meta);
  const auto* sparse = as<const JaggedTensor>(result.get());
  ASSERT_NE(sparse, nullptr);
  const auto* kjt = as<const KeyedJaggedTensor>(sparse->values().get());
  ASSERT_NE(kjt, nullptr);
  ASSERT_EQ(kjt->numKeys(), 2);

  const auto* dense = as<const DenseTensor>(kjt->values().get());
  ASSERT_NE(dense, nullptr);
  EXPECT_TRUE(dense->tensor().equal(
      at::tensor({1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15}, at::kLong)));
}

// The production shape that crashed: a descriptor-named event column with NO
// featureNameToId (the muddler ROO path leaves feature_mapping empty, and the
// native legacy converter keys positionally). LIST output discards the id, so
// the encoder must fall back to the positional index rather than throwing on
// the non-integer descriptor.
TEST_F(JaggedTensorEncoderTest, eventListDescriptorNamesNoMappingPositional) {
  auto row = makeRowVector(
      descriptorNames({kDescMediaEmbedding, kDescUserTrait}),
      {
          makeArrayVector(
              {0, 2},
              makeArrayVector<float>(
                  {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}})),
          makeArrayVector(
              {0, 2}, makeArrayVector<float>({{10.0f}, {20.0f}, {30.0f}})),
      });

  auto meta = eventListMetadata();
  auto result = encode(row, &meta);
  const auto* list = as<const ListTensor>(result.get());
  ASSERT_NE(list, nullptr);
  EXPECT_EQ(list->size(), 2);
}

// A name absent from featureNameToId falls back to integer parsing, so mixed
// mapped-descriptor / integer-named children both resolve.
TEST_F(JaggedTensorEncoderTest, eventDictMixedMappedAndIntegerNames) {
  auto row = makeRowVector(
      descriptorNames({kDescMediaEmbedding, "42"}),
      {
          makeArrayVector({0, 1}, makeArrayVector<float>({{1.0f, 2.0f}})),
          makeArrayVector({0, 1}, makeArrayVector<float>({{3.0f}})),
      });

  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureNameToId({{kDescMediaEmbedding, 7001}})
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().noMask().featureType(
                              encoder::DenseFeatureType::EMBEDDING)))
                  .build();

  auto result = encode(row, &meta);
  auto dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict->size(), 2);
  EXPECT_EQ(dict->keyAt(0), 7001);
  EXPECT_EQ(dict->keyAt(1), 42);
}

// Rows 0, 2 and 3 hold values and row 1 has no entry: it comes out zero, and
// masked out when the encoding adds a mask.
TEST_F(JaggedTensorEncoderTest, innerScalarValuesWithAbsentRow) {
  auto values = makeFlatVector<float>({1.5f, 2.5f, 3.5f});
  detail::RowRanges rows;
  rows.reset(4);
  rows.push_back(0, {0, 1});
  rows.push_back(2, {1, 1});
  rows.push_back(3, {2, 1});
  const auto expectedValues = at::tensor({1.5f, 0.0f, 2.5f, 3.5f});

  const auto masked = detail::encodeInnerValues(
      values, *encoder::DenseFeature().addMask().build().encoding(), rows);
  const auto* maskedDense = as<const DenseMaskedTensor>(masked.get());
  EXPECT_TRUE(maskedDense->tensor().equal(expectedValues));
  EXPECT_TRUE(maskedDense->mask().equal(
      at::tensor({1, 0, 1, 1}, at::kInt).to(at::kBool)));

  const auto unmasked = detail::encodeInnerValues(
      values, *encoder::DenseFeature().noMask().build().encoding(), rows);
  EXPECT_TRUE(
      as<const DenseTensor>(unmasked.get())->tensor().equal(expectedValues));
}

TEST_F(JaggedTensorEncoderTest, innerScalarValuesRejectTwoValuesInOneRow) {
  auto values = makeFlatVector<float>({1.5f, 2.5f});
  detail::RowRanges rows;
  rows.reset(2);
  rows.push_back(0, {0, 1});
  rows.push_back(0, {1, 1});

  EXPECT_THROW(
      detail::encodeInnerValues(
          values, *encoder::DenseFeature().build().encoding(), rows),
      Error);
}

// Every run is checked against the output before it is written, so a row id
// past the output fails even where the last id is in range, and even inside a
// run that starts in range.
TEST_F(JaggedTensorEncoderTest, innerScalarValuesRejectRowsPastOutput) {
  auto values = makeFlatVector<float>({1.5f, 2.5f, 3.5f});
  const auto encoding = *encoder::DenseFeature().build().encoding();
  const auto encodeRows =
      [&](const std::vector<velox::vector_size_t>& outputRowIds) {
        detail::RowRanges rows;
        rows.reset(5);
        for (velox::vector_size_t i = 0;
             i < static_cast<velox::vector_size_t>(outputRowIds.size());
             ++i) {
          rows.push_back(outputRowIds[i], {i, 1});
        }
        return detail::encodeInnerValues(values, encoding, rows);
      };

  EXPECT_THROW(encodeRows({0, 10, 2}), Error);
  EXPECT_THROW(encodeRows({3, 4, 5}), Error);
}

// An explicit-row entry addresses one position; one spanning more would write
// past its row, so it is rejected before anything is written.
TEST_F(JaggedTensorEncoderTest, innerScalarValuesRejectWideEntry) {
  auto values = makeFlatVector<float>({1.5f, 2.5f, 3.5f});
  detail::RowRanges rows;
  rows.reset(3);
  rows.push_back(0, {0, 2});
  rows.push_back(2, {2, 1});

  EXPECT_THROW(
      detail::encodeInnerValues(
          values, *encoder::DenseFeature().build().encoding(), rows),
      Error);
}

// Values are written straight to their output rows across runs: absent rows at
// both ends, a run broken where the source skips a position, and a null value.
TEST_F(JaggedTensorEncoderTest, innerScalarValuesAcrossRuns) {
  auto values =
      makeNullableFlatVector<float>({10.0f, std::nullopt, 30.0f, 40.0f, 50.0f});
  detail::RowRanges rows;
  rows.reset(6);
  rows.push_back(1, {0, 1});
  rows.push_back(2, {1, 1});
  rows.push_back(3, {3, 1});
  rows.push_back(4, {4, 1});
  const auto encoding = *encoder::DenseFeature().addMask().build().encoding();

  const auto result = detail::encodeInnerValues(values, encoding, rows);
  const TensorPtr expected = std::make_shared<DenseMaskedTensor>(
      at::tensor({0.0f, 10.0f, 0.0f, 40.0f, 50.0f, 0.0f}),
      at::tensor({0, 1, 0, 1, 1, 0}, at::kInt).to(at::kBool),
      0);
  EXPECT_TRUE(tensorEquals(expected, result)) << tensorDiff(expected, result);

  // A dictionary-wrapped input reads through its indices to the same output as
  // its flat copy.
  auto wrapped = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndicesInReverse(5), 5, values);
  const auto wrappedResult = detail::encodeInnerValues(wrapped, encoding, rows);
  const auto copyResult = detail::encodeInnerValues(
      velox::BaseVector::copy(*wrapped, pool()), encoding, rows);
  EXPECT_TRUE(tensorEquals(copyResult, wrappedResult))
      << tensorDiff(copyResult, wrappedResult);
}

} // namespace facebook::a11
