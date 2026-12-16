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

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/JaggedEmbeddingBuilder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/fuzzer/TensorEquals.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

// Tests for building a jagged EMBEDDING column slice by slice: each batch must
// match encode() of its rows.
class JaggedEmbeddingBuilderTest : public ::testing::Test,
                                   public velox::test::VectorTestBase {
 protected:
  using Embedding = std::optional<std::vector<std::optional<float>>>;
  using Lists = std::vector<std::optional<std::vector<Embedding>>>;

  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance(
        velox::memory::MemoryManager::Options{});
  }

  // A column of features 1 and 2, as a DICT or a LIST.
  static ColumnMetadata embeddingColumn(
      BoundaryRepr repr,
      bool addMask,
      FeatureOutputFormat outputFormat = FeatureOutputFormat::DICT,
      std::optional<TensorDtype> valueType = std::nullopt) {
    auto embedding =
        DenseFeature().featureType(encoder::DenseFeatureType::EMBEDDING);
    if (valueType.has_value()) {
      embedding.valueType(*valueType);
    }
    if (addMask) {
      embedding.addMask();
    } else {
      embedding.noMask();
    }
    auto column = JaggedFeature()
                      .boundaryRepr(repr)
                      .valueEncoding(JaggedFeature().valueEncoding(embedding))
                      .featureIds({1, 2});
    if (outputFormat == FeatureOutputFormat::LIST) {
      column.listOutput();
    } else {
      column.dictOutput();
    }
    return column.build();
  }

  // A ROW of features "1" and "2", with rows `nullRows` null.
  velox::RowVectorPtr makeColumn(
      const Lists& feature1,
      const Lists& feature2,
      const std::vector<velox::vector_size_t>& nullRows = {}) {
    auto column = makeRowVector(
        {"1", "2"},
        {makeNullableNestedArrayVector<float>(feature1),
         makeNullableNestedArrayVector<float>(feature2)});
    for (const auto row : nullRows) {
      column->setNull(row, true);
    }
    return column;
  }

  // A builder of the column's features, and the binding that reads them from
  // inputs of `type`.
  struct BoundBuilder {
    detail::RowFeatureBinding binding;
    detail::JaggedEmbeddingBuilder builder;
  };

  static BoundBuilder makeBuilder(
      const ColumnMetadata& column,
      const velox::TypePtr& type) {
    const auto rowType = velox::asRowType(type);
    const auto selection = FeatureSelection::fromColumn(column);
    auto binding = detail::bindEventEmbeddingFeatures(rowType, selection);
    auto features = detail::JaggedEmbeddingBuilder::rowFeatures(
        *rowType,
        selection,
        binding,
        detail::JaggedEmbeddingBuilder::valueType(*column.encoding()));
    return {
        std::move(binding),
        detail::JaggedEmbeddingBuilder(
            std::move(features),
            detail::boundaryRepr(column),
            detail::JaggedEmbeddingBuilder::addsMask(*column.encoding()))};
  }

  // Ends `builder`'s batch of `numRows` rows, in `column`'s DICT or LIST.
  static TensorPtr finishBatch(
      detail::JaggedEmbeddingBuilder& builder,
      const ColumnMetadata& column,
      int64_t numRows) {
    auto entries = builder.finishBatch();
    if (*column.outputFormat() == FeatureOutputFormat::DICT) {
      return std::make_shared<DictTensor<int64_t>>(std::move(entries), numRows);
    }
    std::vector<TensorPtr> features;
    for (auto& [id, feature] : entries) {
      features.push_back(std::move(feature));
    }
    return std::make_shared<ListTensor>(std::move(features), numRows);
  }

  // One batch of `bound`, built from `slices` of `inputs`, each a list of
  // ranges of that input, and sized for `numCandidates` candidates.
  static TensorPtr buildBatch(
      BoundBuilder& bound,
      const ColumnMetadata& column,
      const std::vector<velox::VectorPtr>& inputs,
      const std::vector<std::vector<detail::VectorRange>>& slices,
      int64_t numCandidates) {
    // The batch's rows.
    int64_t numRows = 0;
    for (const auto& ranges : slices) {
      for (const auto& range : ranges) {
        numRows += range.size;
      }
    }

    // Every slice of every input, into one batch.
    bound.builder.beginBatch(numRows, numCandidates);
    for (size_t i = 0; i < inputs.size(); ++i) {
      bound.binding.beginInput(*inputs[i]);
      for (const auto& range : slices[i]) {
        bound.builder.append(bound.binding, range);
      }
    }
    return finishBatch(bound.builder, column, numRows);
  }

  // The same, with a builder of its own over the first input's type.
  static TensorPtr buildBatch(
      const ColumnMetadata& column,
      const std::vector<velox::VectorPtr>& inputs,
      const std::vector<std::vector<detail::VectorRange>>& slices,
      int64_t numCandidates) {
    auto bound = makeBuilder(column, inputs[0]->type());
    return buildBatch(bound, column, inputs, slices, numCandidates);
  }
};

TEST_F(JaggedEmbeddingBuilderTest, slicesMatchEncode) {
  // Two features whose rows disagree on candidate counts, across two inputs:
  // a candidate past a feature's list, in a null list or in a null row is
  // padding, and the second input's embeddings are the widest, so the batch's
  // earlier candidates widen. The first input arrives in two slices.
  const Lists feature1 = {
      {{{{1.0f}}, {{2.0f, 3.0f}}}},
      std::nullopt,
      {{{{4.0f, std::nullopt}}}},
      {{}},
      {{{{5.0f}}, std::nullopt, {{6.0f}}}},
      {{{{7.0f, 8.0f, 9.0f, 10.0f}}}}};
  const Lists feature2 = {
      {{{{-1.0f}}}},
      {{{{-2.0f}}, {{-3.0f}}}},
      {{}},
      std::nullopt,
      {{{{-4.0f, -5.0f}}}},
      {{{{-6.0f}}, {{-7.0f}}}}};
  const auto first = makeColumn(
      Lists(feature1.begin(), feature1.begin() + 4),
      Lists(feature2.begin(), feature2.begin() + 4),
      {3});
  const auto second = makeColumn(
      Lists(feature1.begin() + 4, feature1.end()),
      Lists(feature2.begin() + 4, feature2.end()));
  const auto allRows = makeColumn(feature1, feature2, {3});

  // Each boundary representation, null handling and output format, with the
  // candidates sized for none, a few or more than the batch has.
  for (const auto repr : {BoundaryRepr::OFFSETS, BoundaryRepr::LENGTHS}) {
    for (const bool addMask : {false, true}) {
      for (const auto format :
           {FeatureOutputFormat::DICT, FeatureOutputFormat::LIST}) {
        for (const int64_t numCandidates : {0, 2, 100}) {
          SCOPED_TRACE(
              fmt::format(
                  "lengths={} addMask={} list={} numCandidates={}",
                  repr == BoundaryRepr::LENGTHS,
                  addMask,
                  format == FeatureOutputFormat::LIST,
                  numCandidates));
          const auto column = embeddingColumn(repr, addMask, format);
          const auto batch = buildBatch(
              column,
              {first, second},
              {{{0, 1}, {1, 3}}, {{0, 2}}},
              numCandidates);

          const auto expected = encode(allRows, &column);
          EXPECT_TRUE(tensorEquals(expected, batch))
              << tensorDiff(expected, batch);
        }
      }
    }
  }
}

TEST_F(JaggedEmbeddingBuilderTest, builderIsReusedAcrossBatches) {
  // One builder, three batches: a wide one, a narrower one, whose embeddings
  // must not keep the first batch's width, and an empty one. Each matches
  // encode() of its rows.
  const auto input = makeColumn(
      {{{{{1.0f, 2.0f, 3.0f}}}},
       {{{{4.0f}}, {{5.0f, 6.0f}}}},
       {{{{7.0f}}}},
       {{{{8.0f}}, {{9.0f}}}}},
      {{{{{-1.0f}}}}, {{}}, {{{{-2.0f}}}}, std::nullopt});
  for (const bool addMask : {false, true}) {
    SCOPED_TRACE(fmt::format("addMask={}", addMask));
    const auto column = embeddingColumn(BoundaryRepr::OFFSETS, addMask);
    auto bound = makeBuilder(column, input->type());

    for (const auto& [offset, numRows] :
         {std::pair<velox::vector_size_t, velox::vector_size_t>{0, 2},
          {2, 2},
          {4, 0}}) {
      SCOPED_TRACE(fmt::format("rows {} to {}", offset, offset + numRows));
      const auto batch =
          buildBatch(bound, column, {input}, {{{offset, numRows}}}, 1);

      const auto expected = encode(input, &column, offset, numRows);
      EXPECT_TRUE(tensorEquals(expected, batch)) << tensorDiff(expected, batch);
    }
  }
}

TEST_F(JaggedEmbeddingBuilderTest, wrappedInputsWithReorderedChildren) {
  // Children named out of the listed ids' order, read through a dictionary
  // that reverses the rows and with a null row, or a constant: each batch
  // matches encode().
  const auto children = makeRowVector(
      {"2", "1"},
      {makeNullableNestedArrayVector<float>(
           Lists{{{{{-1.0f}}, {{-2.0f}}}}, {{}}, {{{{-3.0f, -4.0f}}}}}),
       makeNullableNestedArrayVector<float>(
           Lists{{{{{1.0f, 2.0f}}}}, std::nullopt, {{{{3.0f}}}}})});
  const auto dictionary = velox::BaseVector::wrapInDictionary(
      makeNulls({false, true, false}), makeIndices({2, 1, 0}), 3, children);
  const auto constant = velox::BaseVector::wrapInConstant(3, 2, children);
  const auto column = embeddingColumn(BoundaryRepr::LENGTHS, true);

  for (const auto& input : {dictionary, constant}) {
    SCOPED_TRACE(velox::VectorEncoding::mapSimpleToName(input->encoding()));
    const auto batch = buildBatch(column, {input}, {{{0, 1}, {1, 2}}}, 0);

    const auto expected = encode(input, &column);
    EXPECT_TRUE(tensorEquals(expected, batch)) << tensorDiff(expected, batch);
  }
}

TEST_F(JaggedEmbeddingBuilderTest, emptyBatchHasNoCandidates) {
  // A batch without appends, first or after one with rows, has no rows and
  // every feature no candidates, as encode() of no rows has.
  const auto input =
      makeColumn({{{{{1.0f, 2.0f}}}}}, {{{{{-1.0f}}, {{-2.0f}}}}});
  const auto column = embeddingColumn(BoundaryRepr::OFFSETS, true);
  const auto expected = encode(input, &column, 0, 0);
  auto bound = makeBuilder(column, input->type());

  bound.builder.beginBatch(0, 0);
  auto batch = finishBatch(bound.builder, column, 0);
  EXPECT_TRUE(tensorEquals(expected, batch)) << tensorDiff(expected, batch);

  buildBatch(bound, column, {input}, {{{0, 1}}}, 0);
  bound.builder.beginBatch(5, 5);
  batch = finishBatch(bound.builder, column, 0);
  EXPECT_TRUE(tensorEquals(expected, batch)) << tensorDiff(expected, batch);
}

TEST_F(JaggedEmbeddingBuilderTest, batchSizedForThePreviousOneKeepsItsBytes) {
  // Row 0 has 64 one-wide candidates, row 1 one 16-wide candidate.
  constexpr int kNumCandidates = 64;
  constexpr int kWidth = 16;
  const auto input = makeColumn(
      {{std::vector<Embedding>(
           kNumCandidates, std::vector<std::optional<float>>{1.0f})},
       {{std::vector<std::optional<float>>(kWidth, 2.0f)}}},
      {std::nullopt, std::nullopt});
  const auto column = embeddingColumn(BoundaryRepr::OFFSETS, false);
  auto bound = makeBuilder(column, input->type());

  // Row 1's batch, sized for row 0's candidates, as streaming sizes it.
  buildBatch(bound, column, {input}, {{{0, 1}}}, 0);
  const auto batch =
      buildBatch(bound, column, {input}, {{{1, 1}}}, kNumCandidates);

  // It matches encode(), and feature 1 holds no more bytes than row 0's
  // batch did, not 64 candidates at the new width.
  const auto expected = encode(input, &column, 1, 1);
  EXPECT_TRUE(tensorEquals(expected, batch)) << tensorDiff(expected, batch);
  const auto& values =
      as<const DenseTensor>(
          as<const JaggedTensor>(as<const DictTensor<int64_t>>(batch)->get(1))
              ->values())
          ->tensor();
  EXPECT_LE(values.storage().nbytes(), kNumCandidates * sizeof(float));
}

TEST_F(JaggedEmbeddingBuilderTest, featureIdsFallBackToThePosition) {
  // A column listing no ids reads every child; a descriptor-named one takes its
  // position as its id, as encode() does.
  const auto column = JaggedFeature()
                          .valueEncoding(
                              JaggedFeature().valueEncoding(
                                  DenseFeature().noMask().featureType(
                                      encoder::DenseFeatureType::EMBEDDING)))
                          .dictOutput()
                          .build();
  const auto input = makeRowVector(
      {"media", "7"},
      {makeNullableNestedArrayVector<float>(Lists{{{{{1.0f}}}}}),
       makeNullableNestedArrayVector<float>(Lists{{{{{2.0f}}}}})});

  const auto batch = buildBatch(column, {input}, {{{0, 1}}}, 0);

  const auto expected = encode(input, &column);
  EXPECT_TRUE(tensorEquals(expected, batch)) << tensorDiff(expected, batch);
  const auto* dict = a11::as<const DictTensor<int64_t>>(batch.get());
  ASSERT_EQ(dict->numKeys(), 2);
  EXPECT_EQ(dict->keyAt(0), 0);
  EXPECT_EQ(dict->keyAt(1), 7);
}

TEST_F(JaggedEmbeddingBuilderTest, missingFeatureThrows) {
  // As in encode(), every requested feature needs a child.
  const auto column = embeddingColumn(BoundaryRepr::OFFSETS, false);
  const auto input = makeRowVector(
      {"1"}, {makeNullableNestedArrayVector<float>(Lists{{{{{1.0f}}}}})});

  EXPECT_THROW(makeBuilder(column, input->type()), std::exception);
}

TEST_F(JaggedEmbeddingBuilderTest, slicesWithValueTypeMatchEncode) {
  const Lists feature1 = {
      {{{{0.1f}}, {{0.2f, 0.3f}}}},
      std::nullopt,
      {{{{0.4f, std::nullopt}}}},
      {{}},
      {{{{0.5f, 0.6f, 0.7f, 0.8f}}}}};
  const Lists feature2 = {
      {{{{-0.1f}}}},
      {{{{-0.2f}}, {{-0.3f}}}},
      {{}},
      std::nullopt,
      {{{{-0.4f, -0.5f}}}}};
  const auto first = makeColumn(
      Lists(feature1.begin(), feature1.begin() + 3),
      Lists(feature2.begin(), feature2.begin() + 3));
  const auto second = makeColumn(
      Lists(feature1.begin() + 3, feature1.end()),
      Lists(feature2.begin() + 3, feature2.end()),
      {0});
  const auto allRows = makeColumn(feature1, feature2, {3});

  for (const auto repr : {BoundaryRepr::OFFSETS, BoundaryRepr::LENGTHS}) {
    for (const bool addMask : {false, true}) {
      for (const auto format :
           {FeatureOutputFormat::DICT, FeatureOutputFormat::LIST}) {
        SCOPED_TRACE(
            fmt::format(
                "lengths={} addMask={} list={}",
                repr == BoundaryRepr::LENGTHS,
                addMask,
                format == FeatureOutputFormat::LIST));
        auto column =
            embeddingColumn(repr, addMask, format, TensorDtype::FLOAT64);
        const auto batch = buildBatch(
            column, {first, second}, {{{0, 1}, {1, 2}}, {{0, 2}}}, 0);

        const auto expected = encode(allRows, &column);
        EXPECT_TRUE(tensorEquals(expected, batch))
            << tensorDiff(expected, batch);
      }
    }
  }
}

TEST_F(JaggedEmbeddingBuilderTest, rowFeaturesRejectsLossyValueType) {
  auto narrowing = embeddingColumn(
      BoundaryRepr::OFFSETS,
      false,
      FeatureOutputFormat::DICT,
      TensorDtype::FLOAT32);
  const auto doubles = velox::ROW(
      {"1", "2"},
      {velox::ARRAY(velox::ARRAY(velox::DOUBLE())),
       velox::ARRAY(velox::ARRAY(velox::DOUBLE()))});
  EXPECT_THROW(makeBuilder(narrowing, doubles), Error);

  auto widening = embeddingColumn(
      BoundaryRepr::OFFSETS,
      false,
      FeatureOutputFormat::DICT,
      TensorDtype::FLOAT64);
  const auto integers = velox::ROW(
      {"1", "2"},
      {velox::ARRAY(velox::ARRAY(velox::BIGINT())),
       velox::ARRAY(velox::ARRAY(velox::BIGINT()))});
  EXPECT_THROW(makeBuilder(widening, integers), Error);
}

} // namespace facebook::a11::encoder
