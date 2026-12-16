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

#include <ATen/ATen.h>
#include <gtest/gtest.h>

#include <string_view>

#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/MetadataBuilder.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::detail {
namespace {

// validateFeatureFormat() answers "does this tensor have the format its
// encoding declared?", which is the question an OPAQUE payload's output has to
// be held to: the payload drives the sinks itself, so nothing else guarantees
// it.

TensorPtr plainValues() {
  return std::make_shared<DenseTensor>(at::zeros({3}, at::kLong), 0);
}

TensorPtr maskedValues() {
  return std::make_shared<DenseMaskedTensor>(
      at::zeros({3}, at::kLong), at::ones({3}, at::kBool), 0);
}

TensorPtr weightedValues() {
  return std::make_shared<DenseWeightedTensor>(
      at::zeros({3}, at::kLong), at::ones({3}, at::kFloat), 0);
}

TensorPtr jaggedOver(TensorPtr values) {
  return std::make_shared<JaggedTensor>(
      std::move(values), at::zeros({2}, at::kLong));
}

// A dense leaf encoding, wrapped in `levels` jagged levels. levels=0 is the
// bare dense encoding; each level adds a JaggedTensor the walk has to descend.
encoder::FeatureValueEncoding denseEncoding(
    encoder::DenseFeature dense,
    int levels = 0) {
  auto column = levels == 0 ? dense.build()
      : levels == 1
      ? encoder::JaggedFeature().valueEncoding(dense).build()
      : encoder::JaggedFeature()
            .valueEncoding(encoder::JaggedFeature().valueEncoding(dense))
            .build();
  return *column.encoding();
}

// EXPECT_THROW only proves that something threw. These cases are about which
// message comes out -- the failure they guard against is a confusing error,
// not a missing one -- so the message itself has to be asserted.
template <typename Fn>
void expectThrowsWith(Fn fn, std::string_view needle) {
  try {
    fn();
    ADD_FAILURE() << "expected a throw containing: " << needle;
  } catch (const Error& error) {
    EXPECT_NE(std::string(error.what()).find(needle), std::string::npos)
        << "message was: " << error.what();
  }
}

TEST(ValidateFeatureFormatTest, acceptsEachLeafKind) {
  EXPECT_NO_THROW(validateFeatureFormat(
      plainValues(), denseEncoding(encoder::DenseFeature().skipNulls())));
  EXPECT_NO_THROW(validateFeatureFormat(
      plainValues(), denseEncoding(encoder::DenseFeature().noMask())));
  EXPECT_NO_THROW(validateFeatureFormat(
      maskedValues(), denseEncoding(encoder::DenseFeature().addMask())));
  EXPECT_NO_THROW(validateFeatureFormat(
      weightedValues(),
      denseEncoding(encoder::DenseFeature().weighted().skipNulls())));
}

TEST(ValidateFeatureFormatTest, rejectsMissingWeightsAndMask) {
  // The two ways an encoder can ignore a flag it was given.
  EXPECT_THROW(
      validateFeatureFormat(
          plainValues(),
          denseEncoding(encoder::DenseFeature().weighted().skipNulls())),
      Error);
  EXPECT_THROW(
      validateFeatureFormat(
          plainValues(), denseEncoding(encoder::DenseFeature().addMask())),
      Error);
}

TEST(ValidateFeatureFormatTest, rejectsUnrequestedWeightsAndMask) {
  // And the two ways it can supply one that was never asked for.
  EXPECT_THROW(
      validateFeatureFormat(
          weightedValues(), denseEncoding(encoder::DenseFeature().skipNulls())),
      Error);
  EXPECT_THROW(
      validateFeatureFormat(
          maskedValues(), denseEncoding(encoder::DenseFeature().noMask())),
      Error);
}

TEST(ValidateFeatureFormatTest, weightedLeavesNoRoomForAMask) {
  // Weighted and masked values are sibling tensors, never combined, so
  // nullHandling cannot change what a WEIGHTED encoding demands. The encode
  // paths reject anything but SKIP here; the format rule holds either way.
  EXPECT_NO_THROW(validateFeatureFormat(
      weightedValues(),
      denseEncoding(encoder::DenseFeature().weighted().addMask())));
  EXPECT_THROW(
      validateFeatureFormat(
          maskedValues(),
          denseEncoding(encoder::DenseFeature().weighted().addMask())),
      Error);
}

TEST(ValidateFeatureFormatTest, acceptsEmbeddingWithMask) {
  // EMBEDDING leaves the mask free, so nullHandling still decides it.
  EXPECT_NO_THROW(validateFeatureFormat(
      maskedValues(),
      denseEncoding(encoder::DenseFeature().embedding().addMask())));
}

TEST(ValidateFeatureFormatTest, checksNestingDepth) {
  const auto oneLevel =
      denseEncoding(encoder::DenseFeature().skipNulls(), /*levels=*/1);

  EXPECT_NO_THROW(validateFeatureFormat(jaggedOver(plainValues()), oneLevel));
  // A leaf where a level was declared, and a level where a leaf was.
  EXPECT_THROW(validateFeatureFormat(plainValues(), oneLevel), Error);
  EXPECT_THROW(
      validateFeatureFormat(
          jaggedOver(plainValues()),
          denseEncoding(encoder::DenseFeature().skipNulls())),
      Error);
}

TEST(ValidateFeatureFormatTest, recursesPastTwoLevels) {
  // The depth is followed rather than assumed; an earlier hand-rolled version
  // of this check hardcoded "one level or two" and walked to the wrong node.
  const auto twoLevels =
      denseEncoding(encoder::DenseFeature().addMask(), /*levels=*/2);

  EXPECT_NO_THROW(
      validateFeatureFormat(jaggedOver(jaggedOver(maskedValues())), twoLevels));
  // Right depth, wrong leaf: the mask is missing three levels down.
  EXPECT_THROW(
      validateFeatureFormat(jaggedOver(jaggedOver(plainValues())), twoLevels),
      Error);
  // Right leaf, wrong depth.
  EXPECT_THROW(
      validateFeatureFormat(jaggedOver(maskedValues()), twoLevels), Error);
}

// A feature group's dict, an EMBEDDING leaf's absorbed level and a pass-through
// value are all part of a single feature's shape, so they belong here rather
// than with the column-level container the framework builds.

TensorPtr dictOf(std::vector<DictTensor<int64_t>::TEntry> entries) {
  return std::make_shared<DictTensor<int64_t>>(std::move(entries), 2);
}

TEST(ValidateFeatureFormatTest, embeddingAbsorbsAJaggedLevel) {
  // Measured against the real encoder: an EMBEDDING leaf turns the innermost
  // arrays into its second dimension, so two declared levels encode to one. A
  // plain depth count would reject the encoder's own output here.
  EXPECT_NO_THROW(validateFeatureFormat(
      jaggedOver(plainValues()),
      denseEncoding(
          encoder::DenseFeature().embedding().noMask(), /*levels=*/2)));
  // One declared level keeps its level -- the absorption has a floor.
  EXPECT_NO_THROW(validateFeatureFormat(
      jaggedOver(plainValues()),
      denseEncoding(
          encoder::DenseFeature().embedding().noMask(), /*levels=*/1)));
}

TEST(ValidateFeatureFormatTest, checksPassthroughValues) {
  const auto config = *encoder::PassthroughFeature().build().encoding();
  EXPECT_NO_THROW(validateFeatureFormat(
      std::make_shared<GenericNonTensor>(std::vector<c10::IValue>{}), config));
  EXPECT_THROW(validateFeatureFormat(plainValues(), config), Error);
}

TEST(ValidateFeatureFormatTest, checksBitmaskValues) {
  const auto config = *encoder::BitmaskFeature().build().encoding();
  EXPECT_NO_THROW(validateFeatureFormat(plainValues(), config));
  EXPECT_THROW(
      validateFeatureFormat(
          std::make_shared<GenericNonTensor>(std::vector<c10::IValue>{}),
          config),
      Error);
}

TEST(ValidateFeatureFormatTest, checksWeightedStringValues) {
  const auto keys = std::make_shared<GenericNonTensor>(
      std::vector<c10::IValue>{
          c10::IValue("a"), c10::IValue("b"), c10::IValue("c")},
      c10::StringType::get());
  const auto pairOf = [](std::vector<TensorPtr> elements) -> TensorPtr {
    return std::make_shared<ListTensor>(std::move(elements), 3);
  };
  const auto entries = pairOf({keys, plainValues()});
  const auto config = *encoder::WeightedStringFeature().build().encoding();

  EXPECT_NO_THROW(validateFeatureFormat(entries, config));
  // Keys before weights, exactly the two of them, in a ListTensor.
  EXPECT_THROW(
      validateFeatureFormat(pairOf({plainValues(), keys}), config), Error);
  EXPECT_THROW(validateFeatureFormat(pairOf({keys}), config), Error);
  EXPECT_THROW(
      validateFeatureFormat(
          pairOf({keys, plainValues(), plainValues()}), config),
      Error);
  // The message names the expected shape, braces and all.
  expectThrowsWith(
      [&] { validateFeatureFormat(plainValues(), config); },
      "(ListTensor({GenericNonTensor, DenseTensor})) but got");

  // Under the jagged level a column declares it in.
  const auto jaggedConfig =
      *encoder::JaggedFeature()
           .valueEncoding(encoder::WeightedStringFeature())
           .build()
           .encoding();
  EXPECT_NO_THROW(validateFeatureFormat(jaggedOver(entries), jaggedConfig));
  EXPECT_THROW(
      validateFeatureFormat(jaggedOver(plainValues()), jaggedConfig), Error);
}

TEST(ValidateFeatureFormatTest, featureGroupIsADictOfItsElementTypes) {
  // A feature group emits one entry per declared element type whatever
  // outputFormat says, each holding that element's own encoding.
  const auto config = *encoder::FeatureGroup()
                           .addFeature(
                               100,
                               encoder::JaggedFeature()
                                   .valueEncoding(
                                       encoder::JaggedFeature().valueEncoding(
                                           encoder::DenseFeature().addMask()))
                                   .build())
                           .build()
                           .encoding();
  auto element = jaggedOver(jaggedOver(maskedValues()));

  EXPECT_NO_THROW(validateFeatureFormat(dictOf({{100, element}}), config));
  // Right container, wrong element shape; and the container itself is checked.
  EXPECT_THROW(
      validateFeatureFormat(
          dictOf({{100, jaggedOver(maskedValues())}}), config),
      Error);
  EXPECT_THROW(validateFeatureFormat(element, config), Error);
}

TEST(ValidateFeatureFormatTest, reportsMissingFeatureGroupElement) {
  // DictTensor::get hands back a null for a key it does not hold, which used
  // to surface as is<>()'s generic "shared_ptr must not be null" three frames
  // later instead of naming the element type that was missing.
  const auto config =
      *encoder::FeatureGroup()
           .addFeature(
               100,
               encoder::JaggedFeature()
                   .valueEncoding(encoder::DenseFeature().addMask())
                   .build())
           .build()
           .encoding();
  expectThrowsWith(
      [&] {
        validateFeatureFormat(
            dictOf({{999, jaggedOver(maskedValues())}}), config);
      },
      "no such key");
}

TEST(ValidateFeatureFormatTest, rejectsNullAndUnsetEncoding) {
  // A null tensor reports as such rather than tripping is<>()'s own check.
  expectThrowsWith(
      [] {
        validateFeatureFormat(nullptr, denseEncoding(encoder::DenseFeature()));
      },
      "got nothing");
  // An encoding with no arm set is malformed metadata, not something to pass.
  expectThrowsWith(
      [] {
        validateFeatureFormat(plainValues(), encoder::FeatureValueEncoding{});
      },
      "no value type set");
}

// One entry per row: single positions, strictly ascending, inside the output.
TEST(RowRangesViewTest, checkOneEntryPerRow) {
  const std::vector<VectorRange> ranges{{0, 1}, {4, 1}, {5, 1}};
  const auto check = [&](std::vector<vector_size_t> outputRowIds,
                         std::vector<VectorRange> entries) {
    RowRangesView::explicitOutputRows(entries, outputRowIds, 4)
        .checkOneEntryPerRow();
  };

  EXPECT_NO_THROW(check({0, 1, 3}, ranges));
  EXPECT_NO_THROW(
      RowRangesView::implicitOutputRows(ranges).checkOneEntryPerRow());

  // A grouped row, unsorted ids, an id past the output, a wide entry.
  EXPECT_THROW(check({0, 2, 2}, ranges), Error);
  EXPECT_THROW(check({0, 2, 1}, ranges), Error);
  EXPECT_THROW(check({0, 1, 4}, ranges), Error);
  EXPECT_THROW(check({0, 1, 3}, {{0, 1}, {4, 2}, {6, 1}}), Error);
}

// A child is numbered by its mapped id, else its name as an integer, else its
// position.
TEST(FeatureSelectionTest, resolveChildIdOrPositionFallsBackToThePosition) {
  const auto column = encoder::DenseFeature()
                          .embedding()
                          .listOutput()
                          .featureNameToId({{"user_embedding", 7}})
                          .build();
  const auto selection = FeatureSelection::fromColumn(column);

  EXPECT_EQ(selection.resolveChildIdOrPosition("user_embedding", 3), 7);
  EXPECT_EQ(selection.resolveChildIdOrPosition("10", 3), 10);
  EXPECT_EQ(selection.resolveChildIdOrPosition("media_embedding", 3), 3);
}

class CollectOutputRowsTest : public ::testing::Test,
                              public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance({});
  }
};

// Rows are explicit only when the mapping needs them: a flat, null-free input
// is addressed by its ranges as they are.
TEST_F(CollectOutputRowsTest, explicitOnlyWhenNeeded) {
  const std::vector<VectorRange> ranges{{1, 3}};
  RowRanges storage;

  auto flat = makeFlatVector<int32_t>({0, 1, 2, 3, 4});
  velox::DecodedVector decodedFlat(*flat);
  const auto flatRows = collectOutputRows(storage, decodedFlat, ranges);
  EXPECT_FALSE(flatRows.outputRowIds.has_value());
  EXPECT_EQ(flatRows.numRows, 3);
  EXPECT_EQ(flatRows.ranges.data(), ranges.data());

  // A null row becomes a gap.
  auto withNull = makeNullableFlatVector<int32_t>({0, 1, std::nullopt, 3, 4});
  velox::DecodedVector decodedNull(*withNull);
  const auto nullRows = collectOutputRows(storage, decodedNull, ranges);
  ASSERT_TRUE(nullRows.outputRowIds.has_value());
  EXPECT_EQ(
      std::vector<vector_size_t>(
          nullRows.outputRowIds->begin(), nullRows.outputRowIds->end()),
      (std::vector<vector_size_t>{0, 2}));
  EXPECT_EQ(nullRows.numRows, 3);

  // A dictionary maps each row to its base position.
  auto wrapped = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndicesInReverse(5), 5, flat);
  velox::DecodedVector decodedWrapped(*wrapped);
  const auto wrappedRows = collectOutputRows(storage, decodedWrapped, ranges);
  ASSERT_TRUE(wrappedRows.outputRowIds.has_value());
  EXPECT_EQ(
      std::vector(wrappedRows.ranges.begin(), wrappedRows.ranges.end()),
      (std::vector<VectorRange>{{3, 1}, {2, 1}, {1, 1}}));
}

} // namespace
} // namespace facebook::a11::detail
