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

#include <array>
#include <functional>
#include <optional>
#include <string_view>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/BufferArenaPool.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/JaggedSinks.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/RebatchEncoder.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "a11/fuzzer/TensorEquals.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

using namespace velox; // NOLINT: Velox type factory helpers (ROW, INTEGER,
                       // etc.)

class RebatchEncoderTest : public ::testing::Test,
                           public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    // Poison fresh CPU allocations so a kernel that fails to write an
    // output position is caught here rather than reading a stale zero.
    test::installPoisoningAllocator();
    velox::memory::MemoryManager::testingSetInstance({});
  }

  // Builds TensorEncodingMetadata with a single dense column.
  TensorEncodingMetadata denseMetadata(
      const std::string& name,
      bool useAddMask = true) {
    return EncodingMetadata()
        .addColumn(
            name,
            DenseFeature()
                .combinedOutput()
                .nullHandling(
                    useAddMask ? NullHandling::ADD_MASK : NullHandling::NO_MASK)
                .build())
        .build();
  }

  static std::shared_ptr<const TensorEncodingMetadata> share(
      TensorEncodingMetadata metadata) {
    return std::make_shared<const TensorEncodingMetadata>(std::move(metadata));
  }

  // Encodes `inputs`, whose rows concatenated are `allRows`, in batch mode and
  // then streaming at each of `batchSizes`, and expects each batch of column
  // "col" to match encode() of the batch's rows.
  void expectBatchesMatchEncode(
      const TensorEncodingMetadata& metadata,
      const RowTypePtr& inputType,
      const std::vector<RowVectorPtr>& inputs,
      const RowVectorPtr& allRows,
      const std::vector<int64_t>& batchSizes) {
    const auto& column = metadata.columns()->at("col");
    std::vector<std::optional<int64_t>> modes = {std::nullopt};
    modes.insert(modes.end(), batchSizes.begin(), batchSizes.end());
    for (const auto& batchSize : modes) {
      SCOPED_TRACE(
          batchSize.has_value() ? fmt::format("streaming {}", *batchSize)
                                : "batch");

      // Encode every input and collect the batches.
      TensorEncoder encoder(
          share(metadata), inputType, {.batchSize = batchSize});
      std::vector<EncodedBatch> batches;
      for (const auto& input : inputs) {
        encoder.add(input);
        while (auto batch = encoder.next()) {
          batches.push_back(std::move(*batch));
        }
      }
      if (auto batch = encoder.flush()) {
        batches.push_back(std::move(*batch));
      }

      // Each batch must match encode() of its rows.
      vector_size_t offset = 0;
      for (const auto& batch : batches) {
        const auto rows =
            static_cast<vector_size_t>(batch.tensors[0]->batchSize());
        const auto expected =
            encode(allRows->childAt(0), &column, offset, rows);
        EXPECT_TRUE(tensorEquals(batch.tensors[0], expected))
            << "rows " << offset << "+" << rows << "\n"
            << tensorDiff(expected, batch.tensors[0]);
        offset += rows;
      }
      EXPECT_EQ(offset, allRows->size());
    }
  }

  // Builds TensorEncodingMetadata with two dense columns.
  TensorEncodingMetadata twoDenseMetadata(
      const std::string& name1,
      const std::string& name2) {
    return EncodingMetadata()
        .addColumn(name1, DenseFeature().combinedOutput().build())
        .addColumn(name2, DenseFeature().combinedOutput().build())
        .build();
  }

  // Builds TensorEncodingMetadata with a single jagged column.
  TensorEncodingMetadata jaggedMetadata(const std::string& name) {
    return EncodingMetadata()
        .addColumn(
            name,
            JaggedFeature()
                .dictOutput()
                .valueEncoding(DenseFeature().skipNulls())
                .build())
        .build();
  }

  // Same, but the column declares BoundaryRepr::LENGTHS -- the fused shape the
  // legacy event and candidate layouts use.
  TensorEncodingMetadata jaggedLengthsMetadata(const std::string& name) {
    return EncodingMetadata()
        .addColumn(
            name,
            JaggedFeature()
                .dictOutput()
                .lengths()
                .valueEncoding(DenseFeature().skipNulls())
                .build())
        .build();
  }

  // Builds TensorEncodingMetadata with one dense and one jagged column.
  TensorEncodingMetadata mixedMetadata(
      const std::string& denseName,
      const std::string& jaggedName) {
    return EncodingMetadata()
        .addColumn(denseName, DenseFeature().combinedOutput().build())
        .addColumn(
            jaggedName,
            JaggedFeature()
                .dictOutput()
                .valueEncoding(DenseFeature().skipNulls())
                .build())
        .build();
  }
};

// A nested EVENT column must come out of the FUSED encoder with lengths at
// EVERY level, not just the outer one.  The rebatch fuzzer cannot cover this:
// its reference arm and the encoder share the nested-column encode path, so a
// representation bug moves both sides together and the comparison stays green.
// Hence absolute expected values here, and an offsets-mode arm to pin that the
// default is unchanged.
TEST_F(RebatchEncoderTest, nestedEventBoundaryRepr) {
  using Inner = std::vector<std::optional<int64_t>>;
  using Outer = std::vector<std::optional<Inner>>;

  // The representation is a property of the column, so it is set on the
  // element's metadata rather than passed to the encoder.
  auto metadata = [](encoder::BoundaryRepr repr) {
    return EncodingMetadata()
        .addColumn(
            "col0",
            FeatureGroup()
                .addFeature(
                    7,
                    JaggedFeature()
                        .boundaryRepr(repr)
                        .valueEncoding(
                            JaggedFeature().valueEncoding(
                                DenseFeature().noMask()))
                        .build())
                .build())
        .build();
  };
  auto inputType = ROW({"col0"}, {ROW({"7"}, {ARRAY(ARRAY(BIGINT()))})});

  // Row 0: two events of 2 and 1 values.  Row 1: one event of 3 values.
  auto makeInput = [&] {
    auto events = makeNullableNestedArrayVector<int64_t>({
        Outer{Inner{int64_t{1}, int64_t{2}}, Inner{int64_t{3}}},
        Outer{Inner{int64_t{4}, int64_t{5}, int64_t{6}}},
    });
    return makeRowVector({"col0"}, {makeRowVector({"7"}, {events})});
  };

  auto encodeWith = [&](encoder::BoundaryRepr repr) {
    RebatchEncoder encoder(2, metadata(repr), inputType);
    EXPECT_EQ(encoder.add(makeInput()), 1);
    auto batch = encoder.takeNext();
    EXPECT_TRUE(batch.has_value());
    return batch;
  };

  {
    auto batch = encodeWith(encoder::BoundaryRepr::LENGTHS);
    ASSERT_TRUE(batch.has_value());
    const auto* dict =
        a11::as<const DictTensor<int64_t>>(batch->tensors[0].get());
    ASSERT_NE(dict, nullptr);
    const auto* outer = a11::as<const JaggedTensor>(dict->valueAt(0).get());
    ASSERT_NE(outer, nullptr);
    const auto* inner = a11::as<const JaggedTensor>(outer->values().get());
    ASSERT_NE(inner, nullptr);

    EXPECT_EQ(outer->repr(), JaggedRepr::Lengths);
    EXPECT_EQ(inner->repr(), JaggedRepr::Lengths);
    // Events per row, then values per event.
    EXPECT_TRUE(outer->boundaries().equal(at::tensor({2, 1}, at::kInt)));
    EXPECT_TRUE(inner->boundaries().equal(at::tensor({2, 1, 3}, at::kInt)));
    const auto* values = a11::as<const DenseTensor>(inner->values().get());
    ASSERT_NE(values, nullptr);
    EXPECT_TRUE(values->tensor().equal(at::tensor({1L, 2L, 3L, 4L, 5L, 6L})));
  }

  {
    auto batch = encodeWith(encoder::BoundaryRepr::OFFSETS);
    ASSERT_TRUE(batch.has_value());
    const auto* dict =
        a11::as<const DictTensor<int64_t>>(batch->tensors[0].get());
    ASSERT_NE(dict, nullptr);
    const auto* outer = a11::as<const JaggedTensor>(dict->valueAt(0).get());
    ASSERT_NE(outer, nullptr);
    const auto* inner = a11::as<const JaggedTensor>(outer->values().get());
    ASSERT_NE(inner, nullptr);

    EXPECT_EQ(outer->repr(), JaggedRepr::Offsets);
    EXPECT_EQ(inner->repr(), JaggedRepr::Offsets);
    EXPECT_TRUE(outer->offsets().equal(at::tensor({0, 2}, at::kInt)));
    EXPECT_TRUE(inner->offsets().equal(at::tensor({0, 2, 3}, at::kInt)));
  }
}

TEST_F(RebatchEncoderTest, singleExactBatch) {
  // Input size equals target batch size — produces exactly one batch.
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(3, std::move(metadata), inputType);

  auto input = makeRowVector({"col0"}, {makeFlatVector<int32_t>({10, 20, 30})});

  EXPECT_EQ(encoder.add(input), 1);
  EXPECT_EQ(encoder.bufferedRows(), 0);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 1);

  const auto* dense =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(dense->batchSize(), 3);
  EXPECT_EQ(dense->tensor()[0].item<int32_t>(), 10);
  EXPECT_EQ(dense->tensor()[1].item<int32_t>(), 20);
  EXPECT_EQ(dense->tensor()[2].item<int32_t>(), 30);
}

TEST_F(RebatchEncoderTest, accumulateMultipleSmallBatches) {
  // Two inputs smaller than target — accumulates, then emits on reaching
  // target.
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector({"col0"}, {makeFlatVector<int32_t>({1, 2})});
  EXPECT_EQ(encoder.add(input1), 0);
  EXPECT_EQ(encoder.bufferedRows(), 2);

  auto input2 = makeRowVector({"col0"}, {makeFlatVector<int32_t>({3, 4})});
  EXPECT_EQ(encoder.add(input2), 1);
  EXPECT_EQ(encoder.bufferedRows(), 0);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dense =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(dense->batchSize(), 4);
  EXPECT_EQ(dense->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(dense->tensor()[1].item<int32_t>(), 2);
  EXPECT_EQ(dense->tensor()[2].item<int32_t>(), 3);
  EXPECT_EQ(dense->tensor()[3].item<int32_t>(), 4);
}

TEST_F(RebatchEncoderTest, inputLargerThanTarget) {
  // Single input of 7 rows with target=3 produces 2 complete batches and
  // leaves 1 row buffered.
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(3, std::move(metadata), inputType);

  auto input =
      makeRowVector({"col0"}, {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6, 7})});
  EXPECT_EQ(encoder.add(input), 2);
  EXPECT_EQ(encoder.bufferedRows(), 1);

  // First batch: [1, 2, 3].
  auto batch1 = encoder.takeNext();
  ASSERT_TRUE(batch1.has_value());
  const auto* d1 = a11::as<const DenseMaskedTensor>((*batch1).tensors[0].get());
  EXPECT_EQ(d1->batchSize(), 3);
  EXPECT_EQ(d1->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(d1->tensor()[2].item<int32_t>(), 3);

  // Second batch: [4, 5, 6].
  auto batch2 = encoder.takeNext();
  ASSERT_TRUE(batch2.has_value());
  const auto* d2 = a11::as<const DenseMaskedTensor>((*batch2).tensors[0].get());
  EXPECT_EQ(d2->batchSize(), 3);
  EXPECT_EQ(d2->tensor()[0].item<int32_t>(), 4);
  EXPECT_EQ(d2->tensor()[2].item<int32_t>(), 6);

  // No more complete batches.
  EXPECT_FALSE(encoder.takeNext().has_value());

  // Flush partial: [7].
  auto partial = encoder.flush();
  ASSERT_TRUE(partial.has_value());
  const auto* d3 =
      a11::as<const DenseMaskedTensor>((*partial).tensors[0].get());
  EXPECT_EQ(d3->batchSize(), 1);
  EXPECT_EQ(d3->tensor()[0].item<int32_t>(), 7);
}

TEST_F(RebatchEncoderTest, flushPartialBatch) {
  // Flush with fewer rows than target.
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(10, std::move(metadata), inputType);

  auto input = makeRowVector({"col0"}, {makeFlatVector<int32_t>({1, 2, 3})});
  EXPECT_EQ(encoder.add(input), 0);
  EXPECT_EQ(encoder.bufferedRows(), 3);

  auto batch = encoder.flush();
  ASSERT_TRUE(batch.has_value());
  const auto* dense =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(dense->batchSize(), 3);
  EXPECT_EQ(dense->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(dense->tensor()[2].item<int32_t>(), 3);
  EXPECT_EQ(encoder.bufferedRows(), 0);
}

TEST_F(RebatchEncoderTest, flushEmpty) {
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(10, std::move(metadata), inputType);

  EXPECT_FALSE(encoder.flush().has_value());
}

TEST_F(RebatchEncoderTest, takeNextEmpty) {
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(10, std::move(metadata), inputType);

  EXPECT_FALSE(encoder.takeNext().has_value());
}

TEST_F(RebatchEncoderTest, denseNoMask) {
  // ROW encoding with nullHandling=NO_MASK produces DenseTensor.
  auto metadata =
      EncodingMetadata()
          .addColumn("col0", DenseFeature().combinedOutput().noMask().build())
          .build();
  auto inputType = ROW({"col0"}, {ROW({"a", "b"}, {REAL(), REAL()})});
  RebatchEncoder encoder(2, std::move(metadata), inputType);

  auto input = makeRowVector(
      {"col0"},
      {makeRowVector(
          {"a", "b"},
          {
              makeFlatVector<float>({1.5f, 3.5f}),
              makeFlatVector<float>({2.5f, 4.5f}),
          })});
  encoder.add(input);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* noMask = a11::as<const DenseTensor>((*batch).tensors[0].get());
  EXPECT_EQ(noMask->batchSize(), 2);
  EXPECT_FLOAT_EQ(noMask->tensor()[0][0].item<float>(), 1.5f);
  EXPECT_FLOAT_EQ(noMask->tensor()[1][0].item<float>(), 3.5f);
}

// A LENGTHS column streamed across MORE THAN ONE slice.
//
// The sink rebases each slice's offsets by the batch's running value count, so
// only the first slice sees base == 0.  The in-place lengths conversion closes
// the last row against totalElements(), which is NOT rebased -- so if the
// conversion forgets to add `base` back, every slice after the first gets a
// last-row length short by exactly that base, and negative once the base
// exceeds the row's true length.  A single-slice test cannot see this.
TEST_F(RebatchEncoderTest, lengthsColumnAcrossMultipleSlices) {
  auto metadata = jaggedLengthsMetadata("col0");
  auto inputType = ROW({"col0"}, {ARRAY(BIGINT())});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  // Slice 1: rows of 2 and 1 values -> base 0.
  EXPECT_EQ(
      encoder.add(makeRowVector(
          {"col0"}, {makeArrayVector<int64_t>({{10, 11}, {12}})})),
      0);
  // Slice 2: rows of 3 and 1 values -> base 3, the running value count.
  EXPECT_EQ(
      encoder.add(makeRowVector(
          {"col0"}, {makeArrayVector<int64_t>({{20, 21, 22}, {23}})})),
      1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* jagged = a11::as<const JaggedTensor>((*batch).tensors[0].get());
  ASSERT_NE(jagged, nullptr);

  EXPECT_EQ(jagged->repr(), JaggedRepr::Lengths);
  // Per-row counts across both slices; the 4th entry is the one the missing
  // rebase corrupts.
  EXPECT_TRUE(jagged->offsets_to_lengths().equal(
      at::tensor({2, 1, 3, 1}, jagged->boundaries().options())));
  EXPECT_TRUE(
      a11::as<const DenseTensor>(jagged->values().get())
          ->tensor()
          .equal(at::tensor({10, 11, 12, 20, 21, 22, 23}, at::kLong)));
}

TEST_F(RebatchEncoderTest, multipleColumns) {
  // Two dense columns in the same RowVector.
  auto metadata = twoDenseMetadata("a", "b");
  auto inputType = ROW({"a", "b"}, {INTEGER(), REAL()});
  RebatchEncoder encoder(2, std::move(metadata), inputType);

  auto input = makeRowVector(
      {"a", "b"},
      {
          makeFlatVector<int32_t>({10, 20}),
          makeFlatVector<float>({1.1f, 2.2f}),
      });
  EXPECT_EQ(encoder.add(input), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 2);

  // Both columns should have correct values.  Order matches metadata iteration
  // order.
  bool foundInt = false;
  bool foundFloat = false;
  for (const auto& tensor : batch->tensors) {
    const auto* dense = a11::as<const DenseMaskedTensor>(tensor.get());
    if (dense->tensor().dtype() == at::kInt) {
      EXPECT_EQ(dense->tensor()[0].item<int32_t>(), 10);
      EXPECT_EQ(dense->tensor()[1].item<int32_t>(), 20);
      foundInt = true;
    } else if (dense->tensor().dtype() == at::kFloat) {
      EXPECT_FLOAT_EQ(dense->tensor()[0].item<float>(), 1.1f);
      EXPECT_FLOAT_EQ(dense->tensor()[1].item<float>(), 2.2f);
      foundFloat = true;
    }
  }
  EXPECT_TRUE(foundInt);
  EXPECT_TRUE(foundFloat);
}

TEST_F(RebatchEncoderTest, jaggedColumn) {
  // Jagged column uses cat-based accumulation.
  auto metadata = jaggedMetadata("ids");
  auto inputType = ROW({"ids"}, {ARRAY(BIGINT())});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 =
      makeRowVector({"ids"}, {makeArrayVector<int64_t>({{1, 2}, {3}})});
  EXPECT_EQ(encoder.add(input1), 0);

  auto input2 =
      makeRowVector({"ids"}, {makeArrayVector<int64_t>({{4, 5, 6}, {7}})});
  EXPECT_EQ(encoder.add(input2), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 1);

  const auto* jagged = a11::as<const JaggedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(jagged->batchSize(), 4);

  // Offsets should reflect all 4 rows.
  auto offsets = jagged->offsets();
  EXPECT_EQ(offsets.size(0), 4);
  EXPECT_EQ(offsets[0].item<int64_t>(), 0);
  EXPECT_EQ(offsets[1].item<int64_t>(), 2);
  EXPECT_EQ(offsets[2].item<int64_t>(), 3);
  EXPECT_EQ(offsets[3].item<int64_t>(), 6);
}

TEST_F(RebatchEncoderTest, jaggedArrayReadsEachInputsOwnArrays) {
  // A single ARRAY column decodes each input once for its slices: the batch
  // spans two inputs, the second dictionary-wrapped with a null row and null
  // elements, and each is read through its own decode.
  auto metadata = jaggedMetadata("ids");
  const auto column = metadata.columns()->at("ids");
  auto first =
      makeRowVector({"ids"}, {makeArrayVector<int64_t>({{1, 2}, {3}})});
  auto secondBase = makeNullableArrayVector<int64_t>(
      {{{4, std::nullopt}}, std::nullopt, {{5, 6}}});
  auto second = makeRowVector(
      {"ids"},
      {BaseVector::wrapInDictionary(
          nullptr, makeIndices({2, 1, 0}), 3, secondBase)});
  RebatchEncoder encoder(5, std::move(metadata), asRowType(first->type()));

  EXPECT_EQ(encoder.add(first), 0);
  EXPECT_EQ(encoder.add(second), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto expected = encode(
      makeNullableArrayVector<int64_t>(
          {{{1, 2}}, {{3}}, {{5, 6}}, std::nullopt, {{4, std::nullopt}}}),
      &column);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]));
}

TEST_F(RebatchEncoderTest, jaggedWeightedSingleMapReadsEachInputsOwnMaps) {
  // A FLAT_WEIGHTED SINGLE MAP<K, V> is one feature's keys and weights, read
  // as arrays with weights: the batch spans two inputs, the second
  // dictionary-wrapped with a null row, and each is read through its own
  // decode.
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "col",
              JaggedFeature()
                  .valueEncoding(DenseFeature().weighted().skipNulls())
                  .build())
          .build();
  const auto column = metadata.columns()->at("col");
  const auto maps = [&](const std::vector<vector_size_t>& offsets,
                        const std::vector<int64_t>& keys,
                        const std::vector<float>& weights,
                        const std::vector<vector_size_t>& nullRows) {
    return makeMapVector(
        offsets,
        makeFlatVector<int64_t>(keys),
        makeFlatVector<float>(weights),
        nullRows);
  };
  auto first =
      makeRowVector({"col"}, {maps({0, 2}, {1, 2, 3}, {0.1f, 0.2f, 0.3f}, {})});
  auto second = makeRowVector(
      {"col"},
      {BaseVector::wrapInDictionary(
          nullptr, makeIndices({1, 0}), 2, maps({0, 1}, {4}, {0.4f}, {1}))});
  RebatchEncoder encoder(4, std::move(metadata), asRowType(first->type()));

  EXPECT_EQ(encoder.add(first), 0);
  EXPECT_EQ(encoder.add(second), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto expected = encode(
      maps({0, 2, 3, 3}, {1, 2, 3, 4}, {0.1f, 0.2f, 0.3f, 0.4f}, {2}), &column);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(RebatchEncoderTest, jaggedRowResolvesFeaturesAgainstEachInputsType) {
  // A FLAT ROW's features resolve against its type, so an input listing the
  // children in another order is resolved afresh rather than read by the
  // previous input's child indices.
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "col",
                          JaggedFeature()
                              .dictOutput()
                              .featureIds({0, 1})
                              .valueEncoding(DenseFeature().noMask())
                              .build())
                      .build();
  const auto column = metadata.columns()->at("col");
  auto first = makeRowVector(
      {"col"},
      {makeRowVector(
          {"0", "1"},
          {makeArrayVector<int64_t>({{1}, {2}}),
           makeArrayVector<int64_t>({{10}, {20}})})});
  auto second = makeRowVector(
      {"col"},
      {makeRowVector(
          {"1", "0"},
          {makeArrayVector<int64_t>({{30, 40}}),
           makeArrayVector<int64_t>({{3}})})});
  RebatchEncoder encoder(3, std::move(metadata), asRowType(first->type()));

  EXPECT_EQ(encoder.add(first), 0);
  EXPECT_EQ(encoder.add(second), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto expected = encode(
      makeRowVector(
          {"0", "1"},
          {makeArrayVector<int64_t>({{1}, {2}, {3}}),
           makeArrayVector<int64_t>({{10}, {20}, {30, 40}})}),
      &column);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]));
}

TEST_F(RebatchEncoderTest, jaggedMapStreamsEachInputsEntries) {
  // A FLAT MAP batch from two inputs, the first keying 10 twice in one map:
  // each entry of the repeated key is read, as encode() of the same rows in
  // one vector reads them.
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "col",
                          JaggedFeature()
                              .dictOutput()
                              .featureIds({10, 20})
                              .valueEncoding(DenseFeature().noMask())
                              .build())
                      .build();
  const auto mapOf = [&](const std::vector<vector_size_t>& offsets,
                         const std::vector<int64_t>& keys,
                         const std::vector<std::vector<int64_t>>& values) {
    return makeMapVector(
        offsets,
        makeFlatVector<int64_t>(keys),
        makeArrayVector<int64_t>(values));
  };
  auto first =
      makeRowVector({"col"}, {mapOf({0}, {10, 10, 20}, {{1}, {2, 3}, {4}})});
  auto second = makeRowVector({"col"}, {mapOf({0}, {20}, {{5}})});
  auto both = makeRowVector(
      {"col"}, {mapOf({0, 3}, {10, 10, 20, 20}, {{1}, {2, 3}, {4}, {5}})});
  const auto column = metadata.columns()->at("col");
  RebatchEncoder encoder(2, std::move(metadata), asRowType(first->type()));

  // The batch fills on the second input.
  EXPECT_EQ(encoder.add(first), 0);
  EXPECT_EQ(encoder.add(second), 1);
  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());

  // It matches encode() of both rows at once.
  EXPECT_TRUE(
      tensorEquals(batch->tensors[0], encode(both->childAt(0), &column)));
}

TEST_F(RebatchEncoderTest, jaggedWeightedMapStreamsEachInputsEntries) {
  // A FLAT_WEIGHTED MAP batch from two inputs: each feature's keys and weights
  // come from the inner maps its entries hold, as encode() of the same rows in
  // one vector reads them. A weight in the second input, which streams, is
  // null, so its pair is skipped and the next one kept.
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "col",
              JaggedFeature()
                  .dictOutput()
                  .featureIds({10, 20})
                  .valueEncoding(DenseFeature().weighted().skipNulls())
                  .build())
          .build();
  const auto weightedMapOf =
      [&](const std::vector<vector_size_t>& offsets,
          const std::vector<int32_t>& ids,
          const std::vector<vector_size_t>& innerOffsets,
          const std::vector<int64_t>& keys,
          const std::vector<std::optional<float>>& weights) {
        return makeMapVector(
            offsets,
            makeFlatVector<int32_t>(ids),
            makeMapVector(
                innerOffsets,
                makeFlatVector<int64_t>(keys),
                makeNullableFlatVector<float>(weights)));
      };
  auto first = makeRowVector(
      {"col"},
      {weightedMapOf({0}, {10, 20}, {0, 2}, {1, 2, 3}, {0.1f, 0.2f, 0.3f})});
  auto second = makeRowVector(
      {"col"}, {weightedMapOf({0}, {20}, {0}, {4, 5}, {std::nullopt, 0.5f})});
  auto both = makeRowVector(
      {"col"},
      {weightedMapOf(
          {0, 2},
          {10, 20, 20},
          {0, 2, 3},
          {1, 2, 3, 4, 5},
          {0.1f, 0.2f, 0.3f, std::nullopt, 0.5f})});
  const auto column = metadata.columns()->at("col");
  RebatchEncoder encoder(2, std::move(metadata), asRowType(first->type()));

  // The batch fills on the second input.
  EXPECT_EQ(encoder.add(first), 0);
  EXPECT_EQ(encoder.add(second), 1);
  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());

  // It matches encode() of both rows at once.
  EXPECT_TRUE(
      tensorEquals(batch->tensors[0], encode(both->childAt(0), &column)));
}

TEST_F(RebatchEncoderTest, jaggedRowFeatureMissingFromALaterInput) {
  // Feature 1 has values in the first input and is missing from the second, so
  // its empty rows there must stand after the values already in the batch.
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "col",
                          JaggedFeature()
                              .dictOutput()
                              .featureIds({0, 1})
                              .valueEncoding(DenseFeature().noMask())
                              .build())
                      .build();
  const auto column = metadata.columns()->at("col");
  auto first = makeRowVector(
      {"col"},
      {makeRowVector(
          {"0", "1"},
          {makeArrayVector<int64_t>({{1}, {2}}),
           makeArrayVector<int64_t>({{10}, {20}})})});
  auto second = makeRowVector(
      {"col"}, {makeRowVector({"0"}, {makeArrayVector<int64_t>({{3}})})});
  RebatchEncoder encoder(3, std::move(metadata), asRowType(first->type()));

  EXPECT_EQ(encoder.add(first), 0);
  EXPECT_EQ(encoder.add(second), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto expected = encode(
      makeRowVector(
          {"0", "1"},
          {makeArrayVector<int64_t>({{1}, {2}, {3}}),
           makeArrayVector<int64_t>({{10}, {20}, {}})}),
      &column);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]));
}

TEST_F(RebatchEncoderTest, jaggedWeightedRowFeatureMissingFromALaterInput) {
  // Weighted feature 1 has maps in the first input and is missing from the
  // second, so its empty rows there must stand after the keys and weights
  // already in the batch.
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "col",
              JaggedFeature()
                  .dictOutput()
                  .featureIds({0, 1})
                  .valueEncoding(DenseFeature().weighted().skipNulls())
                  .build())
          .build();
  const auto column = metadata.columns()->at("col");
  const auto maps = [&](const std::vector<vector_size_t>& offsets,
                        const std::vector<int64_t>& keys,
                        const std::vector<float>& weights) {
    return makeMapVector(
        offsets, makeFlatVector<int64_t>(keys), makeFlatVector<float>(weights));
  };
  auto first = makeRowVector(
      {"col"},
      {makeRowVector(
          {"0", "1"},
          {maps({0, 1}, {1, 2}, {0.1f, 0.2f}),
           maps({0, 1}, {10, 20}, {1.0f, 2.0f})})});
  auto second =
      makeRowVector({"col"}, {makeRowVector({"0"}, {maps({0}, {3}, {0.3f})})});
  RebatchEncoder encoder(3, std::move(metadata), asRowType(first->type()));

  EXPECT_EQ(encoder.add(first), 0);
  EXPECT_EQ(encoder.add(second), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto expected = encode(
      makeRowVector(
          {"0", "1"},
          {maps({0, 1, 2}, {1, 2, 3}, {0.1f, 0.2f, 0.3f}),
           maps({0, 1, 2}, {10, 20}, {1.0f, 2.0f})}),
      &column);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(RebatchEncoderTest, mixedDenseAndJagged) {
  // One dense and one jagged column in the same batch.
  auto metadata = mixedMetadata("dense_col", "jagged_col");
  auto inputType =
      ROW({"dense_col", "jagged_col"}, {INTEGER(), ARRAY(BIGINT())});
  RebatchEncoder encoder(2, std::move(metadata), inputType);

  auto input = makeRowVector(
      {"dense_col", "jagged_col"},
      {
          makeFlatVector<int32_t>({100, 200}),
          makeArrayVector<int64_t>({{1, 2}, {3}}),
      });
  EXPECT_EQ(encoder.add(input), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 2);

  // Verify we got both a dense and a jagged tensor.
  bool foundDense = false;
  bool foundJagged = false;
  for (const auto& tensor : batch->tensors) {
    if (dynamic_cast<const DenseMaskedTensor*>(tensor.get())) {
      foundDense = true;
    } else if (dynamic_cast<const JaggedTensor*>(tensor.get())) {
      foundJagged = true;
    }
  }
  EXPECT_TRUE(foundDense);
  EXPECT_TRUE(foundJagged);
}

TEST_F(RebatchEncoderTest, multipleBatchesThenFlush) {
  // Feed 5 rows with target=2: expect 2 complete batches + 1 partial.
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(2, std::move(metadata), inputType);

  auto input =
      makeRowVector({"col0"}, {makeFlatVector<int32_t>({1, 2, 3, 4, 5})});
  EXPECT_EQ(encoder.add(input), 2);
  EXPECT_EQ(encoder.bufferedRows(), 1);

  auto batch1 = encoder.takeNext();
  ASSERT_TRUE(batch1.has_value());
  const auto* d1 = a11::as<const DenseMaskedTensor>((*batch1).tensors[0].get());
  EXPECT_EQ(d1->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(d1->tensor()[1].item<int32_t>(), 2);

  auto batch2 = encoder.takeNext();
  ASSERT_TRUE(batch2.has_value());
  const auto* d2 = a11::as<const DenseMaskedTensor>((*batch2).tensors[0].get());
  EXPECT_EQ(d2->tensor()[0].item<int32_t>(), 3);
  EXPECT_EQ(d2->tensor()[1].item<int32_t>(), 4);

  EXPECT_FALSE(encoder.takeNext().has_value());

  auto partial = encoder.flush();
  ASSERT_TRUE(partial.has_value());
  const auto* d3 =
      a11::as<const DenseMaskedTensor>((*partial).tensors[0].get());
  EXPECT_EQ(d3->batchSize(), 1);
  EXPECT_EQ(d3->tensor()[0].item<int32_t>(), 5);
}

TEST_F(RebatchEncoderTest, consecutiveBatches) {
  // After emitting a batch, the encoder can continue accumulating for the next
  // one with correct pre-allocated tensor reset.
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(2, std::move(metadata), inputType);

  // First batch.
  auto input1 = makeRowVector({"col0"}, {makeFlatVector<int32_t>({10, 20})});
  encoder.add(input1);
  auto batch1 = encoder.takeNext();
  ASSERT_TRUE(batch1.has_value());
  const auto* d1 = a11::as<const DenseMaskedTensor>((*batch1).tensors[0].get());
  EXPECT_EQ(d1->tensor()[0].item<int32_t>(), 10);
  EXPECT_EQ(d1->tensor()[1].item<int32_t>(), 20);

  // Second batch — values should not bleed from the first.
  auto input2 = makeRowVector({"col0"}, {makeFlatVector<int32_t>({30, 40})});
  encoder.add(input2);
  auto batch2 = encoder.takeNext();
  ASSERT_TRUE(batch2.has_value());
  const auto* d2 = a11::as<const DenseMaskedTensor>((*batch2).tensors[0].get());
  EXPECT_EQ(d2->tensor()[0].item<int32_t>(), 30);
  EXPECT_EQ(d2->tensor()[1].item<int32_t>(), 40);
}

TEST_F(RebatchEncoderTest, denseWithNulls) {
  // Verify null handling in accumulated dense batches.
  auto metadata = denseMetadata("col0");
  auto inputType = ROW({"col0"}, {INTEGER()});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"col0"}, {makeNullableFlatVector<int32_t>({1, std::nullopt})});
  encoder.add(input1);

  auto input2 = makeRowVector(
      {"col0"}, {makeNullableFlatVector<int32_t>({std::nullopt, 4})});
  encoder.add(input2);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dense =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(dense->batchSize(), 4);

  // Data: [1, 0(null), 0(null), 4].
  EXPECT_EQ(dense->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(dense->tensor()[1].item<int32_t>(), 0);
  EXPECT_EQ(dense->tensor()[2].item<int32_t>(), 0);
  EXPECT_EQ(dense->tensor()[3].item<int32_t>(), 4);

  // Mask: [true, false, false, true].
  EXPECT_TRUE(dense->mask()[0].item<bool>());
  EXPECT_FALSE(dense->mask()[1].item<bool>());
  EXPECT_FALSE(dense->mask()[2].item<bool>());
  EXPECT_TRUE(dense->mask()[3].item<bool>());
}

// ---------------------------------------------------------------------------
// encodeDenseInto coverage: ROW vectors
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderTest, denseRowAccumulated) {
  // ROW vector accumulated across two fragments into a single batch.
  auto metadata =
      EncodingMetadata()
          .addColumn("row_col", DenseFeature().combinedOutput().build())
          .build();
  auto inputType = ROW({"row_col"}, {ROW({"a", "b"}, {REAL(), REAL()})});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"row_col"},
      {makeRowVector(
          {"a", "b"},
          {
              makeFlatVector<float>({1.0f, 2.0f}),
              makeFlatVector<float>({10.0f, 20.0f}),
          })});
  EXPECT_EQ(encoder.add(input1), 0);

  auto input2 = makeRowVector(
      {"row_col"},
      {makeRowVector(
          {"a", "b"},
          {
              makeFlatVector<float>({3.0f, 4.0f}),
              makeFlatVector<float>({30.0f, 40.0f}),
          })});
  EXPECT_EQ(encoder.add(input2), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dense =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(dense->batchSize(), 4);
  // Shape: [4, 2].
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Row 0: [1.0, 10.0], Row 1: [2.0, 20.0], Row 2: [3.0, 30.0], ...
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 20.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2][1].item<float>(), 30.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[3][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[3][1].item<float>(), 40.0f);
}

// A ROW without children encodes to a KeyedJaggedTensor without keys, whose
// rows add up across inputs as any other column's do.
TEST_F(RebatchEncoderTest, keyedJaggedWithoutFeaturesAccumulated) {
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "row_col",
                          JaggedFeature()
                              .combinedOutput()
                              .lengths()
                              .valueEncoding(DenseFeature().skipNulls())
                              .build())
                      .build();
  auto inputType = ROW({"row_col"}, {ROW({}, {})});
  RebatchEncoder encoder(4, std::move(metadata), inputType);
  auto input = [&](vector_size_t size) {
    return makeRowVector(
        {"row_col"},
        {std::make_shared<RowVector>(
            pool(), ROW({}, {}), nullptr, size, std::vector<VectorPtr>{})});
  };

  EXPECT_EQ(encoder.add(input(3)), 0);
  EXPECT_EQ(encoder.add(input(2)), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* kjt = a11::as<const KeyedJaggedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(kjt->numKeys(), 0);
  EXPECT_EQ(kjt->batchSize(), 4);
}

TEST_F(RebatchEncoderTest, denseRowWithFeatureIds) {
  // ROW vector with featureIds selects and reorders children.
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "row_col",
              DenseFeature().combinedOutput().featureIds({20, 10}).build())
          .build();
  auto inputType =
      ROW({"row_col"}, {ROW({"10", "20", "30"}, {REAL(), REAL(), REAL()})});
  RebatchEncoder encoder(2, std::move(metadata), inputType);

  auto input = makeRowVector(
      {"row_col"},
      {makeRowVector(
          {"10", "20", "30"},
          {
              makeFlatVector<float>({1.0f, 2.0f}),
              makeFlatVector<float>({3.0f, 4.0f}),
              makeFlatVector<float>({5.0f, 6.0f}),
          })});
  encoder.add(input);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* result =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  // Shape: [2, 2] — only features 20 and 10, in that order.
  EXPECT_EQ(result->tensor().size(0), 2);
  EXPECT_EQ(result->tensor().size(1), 2);
  // Column 0 = feature 20 (child "20"): [3.0, 4.0].
  EXPECT_FLOAT_EQ(result->tensor()[0][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(result->tensor()[1][0].item<float>(), 4.0f);
  // Column 1 = feature 10 (child "10"): [1.0, 2.0].
  EXPECT_FLOAT_EQ(result->tensor()[0][1].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(result->tensor()[1][1].item<float>(), 2.0f);
}

TEST_F(RebatchEncoderTest, denseRowFeatureMissingFromALaterInput) {
  // One batch of two inputs: the first has features 10 and 20, the second only
  // 10, so its row of feature 20 comes out zero and masked off, in both
  // layouts.
  for (const bool columnMajor : {false, true}) {
    SCOPED_TRACE(columnMajor ? "column-major" : "row-major");
    auto feature = DenseFeature().combinedOutput().featureIds({10, 20});
    if (columnMajor) {
      feature.columnMajor();
    }
    auto metadata =
        EncodingMetadata().addColumn("col", feature.build()).build();
    auto first = makeRowVector(
        {"col"},
        {makeRowVector(
            {"10", "20"},
            {makeFlatVector<float>({1.0f}), makeFlatVector<float>({2.0f})})});
    auto second = makeRowVector(
        {"col"}, {makeRowVector({"10"}, {makeFlatVector<float>({3.0f})})});
    RebatchEncoder encoder(2, std::move(metadata), asRowType(first->type()));

    // The batch fills on the second input.
    EXPECT_EQ(encoder.add(first), 0);
    EXPECT_EQ(encoder.add(second), 1);
    auto batch = encoder.takeNext();
    ASSERT_TRUE(batch.has_value());

    // Row 1 has feature 10 and lacks feature 20.
    const auto* dense = as<const DenseMaskedTensor>(batch->tensors[0].get());
    const auto at = [&](int64_t row, int64_t feature) {
      return columnMajor ? std::pair(feature, row) : std::pair(row, feature);
    };
    const auto [r0f20a, r0f20b] = at(0, 1);
    EXPECT_FLOAT_EQ(dense->tensor()[r0f20a][r0f20b].item<float>(), 2.0f);
    const auto [r1f10a, r1f10b] = at(1, 0);
    EXPECT_FLOAT_EQ(dense->tensor()[r1f10a][r1f10b].item<float>(), 3.0f);
    EXPECT_TRUE(dense->mask()[r1f10a][r1f10b].item<bool>());
    const auto [r1f20a, r1f20b] = at(1, 1);
    EXPECT_FLOAT_EQ(dense->tensor()[r1f20a][r1f20b].item<float>(), 0.0f);
    EXPECT_FALSE(dense->mask()[r1f20a][r1f20b].item<bool>());
  }
}

TEST_F(RebatchEncoderTest, rowFeaturesResolveAgainstEachInputsType) {
  // The second input lists the ROW's children the other way round. Dense ROW
  // and EMBEDDING both read each feature from its own child in it, rather
  // than from the first input's child index.
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "dense",
                          DenseFeature()
                              .combinedOutput()
                              .noMask()
                              .featureIds({10, 20})
                              .build())
                      .addColumn(
                          "embedding",
                          DenseFeature()
                              .embedding()
                              .listOutput()
                              .noMask()
                              .featureIds({10})
                              .build())
                      .build();
  const auto rowOf = [&](const std::vector<std::string>& names,
                         const std::vector<float>& dense10,
                         const std::vector<float>& dense20,
                         const std::vector<std::vector<float>>& embedding10) {
    const bool tenFirst = names[0] == "10";
    auto dense = tenFirst
        ? makeRowVector(
              names,
              {makeFlatVector<float>(dense10), makeFlatVector<float>(dense20)})
        : makeRowVector(
              names,
              {makeFlatVector<float>(dense20), makeFlatVector<float>(dense10)});
    std::vector<std::vector<float>> other(embedding10.size(), {0.0f});
    auto embedding = tenFirst ? makeRowVector(
                                    names,
                                    {makeArrayVector<float>(embedding10),
                                     makeArrayVector<float>(other)})
                              : makeRowVector(
                                    names,
                                    {makeArrayVector<float>(other),
                                     makeArrayVector<float>(embedding10)});
    return makeRowVector({"dense", "embedding"}, {dense, embedding});
  };
  auto first = rowOf({"10", "20"}, {1.0f}, {2.0f}, {{5.0f}});
  auto second = rowOf({"20", "10"}, {3.0f}, {4.0f}, {{6.0f}});
  RebatchEncoder encoder(2, std::move(metadata), asRowType(first->type()));

  EXPECT_EQ(encoder.add(first), 0);
  EXPECT_EQ(encoder.add(second), 1);
  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());

  // Dense: column 0 is feature 10, column 1 feature 20, in both rows.
  const auto& dense = as<const DenseTensor>(batch->tensors[0].get())->tensor();
  EXPECT_FLOAT_EQ(dense[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense[1][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense[1][1].item<float>(), 4.0f);

  // EMBEDDING: feature 10's arrays from each input's child "10".
  const auto* list = as<const ListTensor>(batch->tensors[1].get());
  const auto& embedding = as<const DenseTensor>(list->at(0).get())->tensor();
  EXPECT_FLOAT_EQ(embedding[0][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(embedding[1][0].item<float>(), 6.0f);
}

TEST_F(RebatchEncoderTest, denseRowColumnMajor) {
  // ROW vector with column-major layout accumulated across fragments.
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "row_col", DenseFeature().combinedOutput().columnMajor().build())
          .build();
  auto inputType = ROW({"row_col"}, {ROW({"a", "b"}, {REAL(), REAL()})});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"row_col"},
      {makeRowVector(
          {"a", "b"},
          {
              makeFlatVector<float>({1.0f, 2.0f}),
              makeFlatVector<float>({10.0f, 20.0f}),
          })});
  encoder.add(input1);

  auto input2 = makeRowVector(
      {"row_col"},
      {makeRowVector(
          {"a", "b"},
          {
              makeFlatVector<float>({3.0f, 4.0f}),
              makeFlatVector<float>({30.0f, 40.0f}),
          })});
  encoder.add(input2);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* result =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  // Shape: [2 features, 4 rows].
  EXPECT_EQ(result->tensor().size(0), 2);
  EXPECT_EQ(result->tensor().size(1), 4);
  auto denseShape = a11::as<const DenseMaskedShape>(result->shape().get());
  EXPECT_EQ(denseShape->batchDimension(), 1);
  // Feature "a": [1, 2, 3, 4].
  EXPECT_FLOAT_EQ(result->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(result->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(result->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(result->tensor()[0][3].item<float>(), 4.0f);
  // Feature "b": [10, 20, 30, 40].
  EXPECT_FLOAT_EQ(result->tensor()[1][0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(result->tensor()[1][1].item<float>(), 20.0f);
  EXPECT_FLOAT_EQ(result->tensor()[1][2].item<float>(), 30.0f);
  EXPECT_FLOAT_EQ(result->tensor()[1][3].item<float>(), 40.0f);
}

TEST_F(RebatchEncoderTest, denseRowWithNullsAccumulated) {
  // ROW vector with nulls accumulated across fragments.
  auto metadata =
      EncodingMetadata()
          .addColumn("row_col", DenseFeature().combinedOutput().build())
          .build();
  auto inputType = ROW({"row_col"}, {ROW({"a", "b"}, {INTEGER(), INTEGER()})});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"row_col"},
      {makeRowVector(
          {"a", "b"},
          {
              makeNullableFlatVector<int32_t>({1, std::nullopt}),
              makeNullableFlatVector<int32_t>({std::nullopt, 5}),
          })});
  encoder.add(input1);

  auto input2 = makeRowVector(
      {"row_col"},
      {makeRowVector(
          {"a", "b"},
          {
              makeFlatVector<int32_t>({7, 8}),
              makeFlatVector<int32_t>({9, 10}),
          })});
  encoder.add(input2);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* result =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(result->batchSize(), 4);
  // Row 0: [1, 0(null)], Row 1: [0(null), 5], Row 2: [7, 9], Row 3: [8, 10].
  EXPECT_EQ(result->tensor()[0][0].item<int32_t>(), 1);
  EXPECT_EQ(result->tensor()[0][1].item<int32_t>(), 0);
  EXPECT_EQ(result->tensor()[1][0].item<int32_t>(), 0);
  EXPECT_EQ(result->tensor()[1][1].item<int32_t>(), 5);
  EXPECT_EQ(result->tensor()[2][0].item<int32_t>(), 7);
  EXPECT_EQ(result->tensor()[2][1].item<int32_t>(), 9);
  // Mask.
  EXPECT_TRUE(result->mask()[0][0].item<bool>());
  EXPECT_FALSE(result->mask()[0][1].item<bool>());
  EXPECT_FALSE(result->mask()[1][0].item<bool>());
  EXPECT_TRUE(result->mask()[1][1].item<bool>());
  EXPECT_TRUE(result->mask()[2][0].item<bool>());
  EXPECT_TRUE(result->mask()[2][1].item<bool>());
}

// ---------------------------------------------------------------------------
// encodeDenseInto coverage: MAP vectors
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderTest, denseMapAccumulated) {
  // Dense MAP vector accumulated across two fragments.
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "map_col",
              DenseFeature().combinedOutput().featureIds({10, 20}).build())
          .build();
  auto inputType = ROW({"map_col"}, {MAP(BIGINT(), REAL())});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"map_col"},
      {makeMapVector<int64_t, float>({
          {{10, 1.0f}, {20, 2.0f}},
          {{10, 3.0f}},
      })});
  EXPECT_EQ(encoder.add(input1), 0);

  auto input2 = makeRowVector(
      {"map_col"},
      {makeMapVector<int64_t, float>({
          {{20, 4.0f}},
          {{10, 5.0f}, {20, 6.0f}},
      })});
  EXPECT_EQ(encoder.add(input2), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* result =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(result->batchSize(), 4);
  EXPECT_EQ(result->tensor().size(1), 2);
  // Row 0: [1.0, 2.0].
  EXPECT_FLOAT_EQ(result->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(result->tensor()[0][1].item<float>(), 2.0f);
  // Row 1: [3.0, 0.0(missing)].
  EXPECT_FLOAT_EQ(result->tensor()[1][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(result->tensor()[1][1].item<float>(), 0.0f);
  // Row 2: [0.0(missing), 4.0].
  EXPECT_FLOAT_EQ(result->tensor()[2][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(result->tensor()[2][1].item<float>(), 4.0f);
  // Row 3: [5.0, 6.0].
  EXPECT_FLOAT_EQ(result->tensor()[3][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(result->tensor()[3][1].item<float>(), 6.0f);
  // Mask: false where feature is missing.
  EXPECT_TRUE(result->mask()[0][0].item<bool>());
  EXPECT_TRUE(result->mask()[0][1].item<bool>());
  EXPECT_TRUE(result->mask()[1][0].item<bool>());
  EXPECT_FALSE(result->mask()[1][1].item<bool>());
  EXPECT_FALSE(result->mask()[2][0].item<bool>());
  EXPECT_TRUE(result->mask()[2][1].item<bool>());
  EXPECT_TRUE(result->mask()[3][0].item<bool>());
  EXPECT_TRUE(result->mask()[3][1].item<bool>());
}

TEST_F(RebatchEncoderTest, denseMapFlushPartial) {
  // Dense MAP vector with a partial batch flushed.
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "map_col",
              DenseFeature().combinedOutput().featureIds({1, 2}).build())
          .build();
  auto inputType = ROW({"map_col"}, {MAP(INTEGER(), DOUBLE())});
  RebatchEncoder encoder(10, std::move(metadata), inputType);

  auto input = makeRowVector(
      {"map_col"},
      {makeMapVector<int32_t, double>({
          {{1, 10.0}, {2, 20.0}},
          {{1, 30.0}},
      })});
  encoder.add(input);
  EXPECT_EQ(encoder.bufferedRows(), 2);

  auto batch = encoder.flush();
  ASSERT_TRUE(batch.has_value());
  const auto* result =
      a11::as<const DenseMaskedTensor>((*batch).tensors[0].get());
  EXPECT_EQ(result->batchSize(), 2);
  EXPECT_DOUBLE_EQ(result->tensor()[0][0].item<double>(), 10.0);
  EXPECT_DOUBLE_EQ(result->tensor()[0][1].item<double>(), 20.0);
  EXPECT_DOUBLE_EQ(result->tensor()[1][0].item<double>(), 30.0);
  EXPECT_DOUBLE_EQ(result->tensor()[1][1].item<double>(), 0.0);
}

TEST_F(RebatchEncoderTest, passthroughContractsCatFragmentsPerRow) {
  auto metadata = EncodingMetadata()
                      .addColumn("fme", PassthroughFeature().build())
                      .addColumn("multi_labels", PassthroughFeature().build())
                      .addColumn("row_labels", PassthroughFeature().build())
                      .build();
  auto inputType =
      ROW({"fme", "multi_labels", "row_labels"},
          {
              MAP(INTEGER(), MAP(INTEGER(), REAL())),
              MAP(INTEGER(), DOUBLE()),
              ROW({"10", "20"}, {DOUBLE(), DOUBLE()}),
          });
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto makeInput = [&](int32_t keyBase) {
    auto innerMaps = makeMapVector(
        {0, 1},
        makeFlatVector<int32_t>({keyBase + 100, keyBase + 200}),
        makeFlatVector<float>({1.0f, 2.0f}));
    auto fme = makeMapVector(
        {0, 1}, makeFlatVector<int32_t>({keyBase + 1, keyBase + 2}), innerMaps);
    auto labels = makeMapVector<int32_t, double>({
        {{keyBase + 3, 3.0}},
        {{keyBase + 4, 4.0}},
    });
    auto rowLabels = makeRowVector(
        {"10", "20"},
        {
            makeFlatVector<double>({5.0, 6.0}),
            makeFlatVector<double>({7.0, 8.0}),
        });
    return makeRowVector(
        {"fme", "multi_labels", "row_labels"}, {fme, labels, rowLabels});
  };

  EXPECT_EQ(encoder.add(makeInput(0)), 0);
  EXPECT_EQ(encoder.add(makeInput(1000)), 1);
  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 3);

  const auto* fme = as<const GenericNonTensor>((*batch).tensors[0].get());
  const auto* labels = as<const GenericNonTensor>((*batch).tensors[1].get());
  const auto* rowLabels = as<const GenericNonTensor>((*batch).tensors[2].get());
  ASSERT_EQ(fme->batchSize(), 4);
  ASSERT_EQ(labels->batchSize(), 4);
  ASSERT_EQ(rowLabels->batchSize(), 4);
  EXPECT_TRUE(fme->values()[2].toGenericDict().contains(c10::IValue(1001)));
  EXPECT_TRUE(labels->values()[2].toGenericDict().contains(c10::IValue(1003)));
  EXPECT_DOUBLE_EQ(
      rowLabels->values()[2].toGenericDict().at(c10::IValue(10)).toDouble(),
      5.0);
}

// ---------------------------------------------------------------------------
// Dense DICT encoding: ROW -> DictTensor of per-feature [N] tensors
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderTest, denseDictRow) {
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "col", DenseFeature().dictOutput().featureIds({10, 20}).build())
          .build();
  auto inputType = ROW({"col"}, {ROW({"10", "20"}, {REAL(), REAL()})});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"col"},
      {makeRowVector(
          {"10", "20"},
          {makeFlatVector<float>({1.0f, 2.0f}),
           makeFlatVector<float>({10.0f, 20.0f})})});
  encoder.add(input1);

  auto input2 = makeRowVector(
      {"col"},
      {makeRowVector(
          {"10", "20"},
          {makeFlatVector<float>({3.0f, 4.0f}),
           makeFlatVector<float>({30.0f, 40.0f})})});
  encoder.add(input2);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict =
      a11::as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  ASSERT_EQ(dict->size(), 2);
  EXPECT_EQ(dict->keyAt(0), 10);
  EXPECT_EQ(dict->keyAt(1), 20);

  const auto* feat10 = a11::as<const DenseMaskedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(feat10->batchSize(), 4);
  EXPECT_FLOAT_EQ(feat10->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(feat10->tensor()[3].item<float>(), 4.0f);

  const auto* feat20 = a11::as<const DenseMaskedTensor>(dict->valueAt(1).get());
  EXPECT_FLOAT_EQ(feat20->tensor()[0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(feat20->tensor()[3].item<float>(), 40.0f);
}

TEST_F(RebatchEncoderTest, denseDictMap) {
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "col", DenseFeature().dictOutput().featureIds({10, 20}).build())
          .build();
  auto inputType = ROW({"col"}, {MAP(BIGINT(), REAL())});
  RebatchEncoder encoder(3, std::move(metadata), inputType);

  auto input = makeRowVector(
      {"col"},
      {makeMapVector<int64_t, float>(
          {{{10, 1.0f}, {20, 10.0f}},
           {{10, 2.0f}, {20, 20.0f}},
           {{10, 3.0f}, {20, 30.0f}}})});
  encoder.add(input);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict =
      a11::as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  ASSERT_EQ(dict->size(), 2);
  EXPECT_EQ(dict->keyAt(0), 10);
  EXPECT_EQ(dict->keyAt(1), 20);

  const auto* feat10 = a11::as<const DenseMaskedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(feat10->batchSize(), 3);
  EXPECT_FLOAT_EQ(feat10->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(feat10->tensor()[1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(feat10->tensor()[2].item<float>(), 3.0f);

  const auto* feat20 = a11::as<const DenseMaskedTensor>(dict->valueAt(1).get());
  EXPECT_FLOAT_EQ(feat20->tensor()[0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(feat20->tensor()[2].item<float>(), 30.0f);
}

TEST_F(RebatchEncoderTest, denseDictRowFlushPartialBatch) {
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "col", DenseFeature().dictOutput().featureIds({1, 2}).build())
          .build();
  auto inputType = ROW({"col"}, {ROW({"1", "2"}, {REAL(), REAL()})});
  RebatchEncoder encoder(8, std::move(metadata), inputType);

  auto input = makeRowVector(
      {"col"},
      {makeRowVector(
          {"1", "2"},
          {makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
           makeFlatVector<float>({10.0f, 20.0f, 30.0f})})});
  encoder.add(input);

  // Target batch is 8 but only 3 rows accumulated; flush returns a partial.
  EXPECT_EQ(encoder.batchesReady(), 0);
  auto partial = encoder.flush();
  ASSERT_TRUE(partial.has_value());
  const auto* dict =
      a11::as<const DictTensor<int64_t>>((*partial).tensors[0].get());
  ASSERT_EQ(dict->size(), 2);

  const auto* feat1 = a11::as<const DenseMaskedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(feat1->batchSize(), 3);
  EXPECT_FLOAT_EQ(feat1->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(feat1->tensor()[2].item<float>(), 3.0f);

  const auto* feat2 = a11::as<const DenseMaskedTensor>(dict->valueAt(1).get());
  EXPECT_FLOAT_EQ(feat2->tensor()[0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(feat2->tensor()[2].item<float>(), 30.0f);
}

TEST_F(RebatchEncoderTest, denseDictRowNoMask) {
  // nullHandling=NO_MASK routes through the DenseTensor branch in
  // DictColumnAccumulator::emit().
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "col",
              DenseFeature().dictOutput().noMask().featureIds({10, 20}).build())
          .build();
  auto inputType = ROW({"col"}, {ROW({"10", "20"}, {REAL(), REAL()})});
  RebatchEncoder encoder(2, std::move(metadata), inputType);

  auto input = makeRowVector(
      {"col"},
      {makeRowVector(
          {"10", "20"},
          {makeFlatVector<float>({1.0f, 2.0f}),
           makeFlatVector<float>({10.0f, 20.0f})})});
  encoder.add(input);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict =
      a11::as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  ASSERT_EQ(dict->size(), 2);
  EXPECT_EQ(dict->keyAt(0), 10);
  EXPECT_EQ(dict->keyAt(1), 20);

  const auto* feat10 = a11::as<const DenseTensor>(dict->valueAt(0).get());
  EXPECT_EQ(feat10->batchSize(), 2);
  EXPECT_FLOAT_EQ(feat10->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(feat10->tensor()[1].item<float>(), 2.0f);

  const auto* feat20 = a11::as<const DenseTensor>(dict->valueAt(1).get());
  EXPECT_FLOAT_EQ(feat20->tensor()[0].item<float>(), 10.0f);
  EXPECT_FLOAT_EQ(feat20->tensor()[1].item<float>(), 20.0f);
}

TEST_F(RebatchEncoderTest, genericDictMapAccumulatesScalarTextFragments) {
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "text",
              GenericFeature().dictOutput().featureIds({20, 10}).build())
          .build();
  auto inputType = ROW({"text"}, {MAP(BIGINT(), VARCHAR())});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"text"},
      {makeMapVector(
          {0, 0},
          makeFlatVector<int64_t>({}),
          makeFlatVector<velox::StringView>({}),
          {0})});
  EXPECT_EQ(encoder.add(input1), 0);

  auto input2 = makeRowVector(
      {"text"},
      {makeMapVector(
          {0},
          makeFlatVector<int64_t>({10}),
          makeFlatVector<velox::StringView>({velox::StringView("a")}))});
  EXPECT_EQ(encoder.add(input2), 0);

  // The first row completes the full batch. The remaining two rows start a
  // partial batch, exercising a non-zero input offset in the third fragment.
  auto input3 = makeRowVector(
      {"text"},
      {makeMapVector(
          {0, 1, 2},
          makeFlatVector<int64_t>({20, 10}),
          makeFlatVector<velox::StringView>(
              {velox::StringView("b"), velox::StringView("")}))});
  EXPECT_EQ(encoder.add(input3), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict = as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  ASSERT_EQ(dict->batchSize(), 4);
  ASSERT_EQ(dict->size(), 2);
  EXPECT_EQ(dict->keyAt(0), 20);
  EXPECT_EQ(dict->keyAt(1), 10);

  const auto* feature20 = as<const GenericNonTensor>(dict->get(20).get());
  const auto* feature10 = as<const GenericNonTensor>(dict->get(10).get());
  EXPECT_EQ(feature20->batchSize(), 4);
  EXPECT_EQ(feature10->batchSize(), 4);
  EXPECT_TRUE(feature20->values()[0].isNone());
  EXPECT_TRUE(feature20->values()[1].isNone());
  EXPECT_TRUE(feature20->values()[2].isNone());
  EXPECT_EQ(feature20->values()[3].toStringRef(), "b");
  EXPECT_TRUE(feature10->values()[0].isNone());
  EXPECT_TRUE(feature10->values()[1].isNone());
  EXPECT_EQ(feature10->values()[2].toStringRef(), "a");
  EXPECT_TRUE(feature10->values()[3].isNone());

  auto partial = encoder.flush();
  ASSERT_TRUE(partial.has_value());
  const auto* partialDict =
      as<const DictTensor<int64_t>>((*partial).tensors[0].get());
  ASSERT_EQ(partialDict->batchSize(), 2);
  const auto* partial20 =
      as<const GenericNonTensor>(partialDict->get(20).get());
  const auto* partial10 =
      as<const GenericNonTensor>(partialDict->get(10).get());
  EXPECT_EQ(partial20->batchSize(), 2);
  EXPECT_EQ(partial10->batchSize(), 2);
  EXPECT_TRUE(partial20->values()[0].isNone());
  EXPECT_TRUE(partial20->values()[1].isNone());
  ASSERT_TRUE(partial10->values()[0].isString());
  EXPECT_EQ(partial10->values()[0].toStringRef(), "");
  EXPECT_TRUE(partial10->values()[1].isNone());
}

TEST_F(RebatchEncoderTest, genericDictRowAccumulatesAndFlushesFragments) {
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "text",
              GenericFeature().dictOutput().featureIds({20, 10}).build())
          .build();
  auto inputType = ROW({"text"}, {ROW({"10", "20"}, {VARCHAR(), VARCHAR()})});
  RebatchEncoder encoder(3, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"text"},
      {makeRowVector(
          {"10", "20"},
          {makeFlatVector<velox::StringView>({velox::StringView("ignored")}),
           makeFlatVector<velox::StringView>({velox::StringView("ignored")})},
          [](velox::vector_size_t) { return true; })});
  EXPECT_EQ(encoder.add(input1), 0);

  auto input2 = makeRowVector(
      {"text"},
      {makeRowVector(
          {"10", "20"},
          {makeFlatVector<velox::StringView>({velox::StringView("a")}),
           makeNullableFlatVector<velox::StringView>({std::nullopt})})});
  EXPECT_EQ(encoder.add(input2), 0);

  auto input3 = makeRowVector(
      {"text"},
      {makeRowVector(
          {"10", "20"},
          {makeNullableFlatVector<velox::StringView>(
               {std::nullopt, velox::StringView(""), std::nullopt}),
           makeNullableFlatVector<velox::StringView>(
               {velox::StringView("b"), std::nullopt, std::nullopt})},
          [](velox::vector_size_t row) { return row == 2; })});
  EXPECT_EQ(encoder.add(input3), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict = as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  ASSERT_EQ(dict->batchSize(), 3);
  EXPECT_EQ(dict->keyAt(0), 20);
  EXPECT_EQ(dict->keyAt(1), 10);
  const auto* feature20 = as<const GenericNonTensor>(dict->get(20).get());
  const auto* feature10 = as<const GenericNonTensor>(dict->get(10).get());
  EXPECT_EQ(feature20->batchSize(), 3);
  EXPECT_EQ(feature10->batchSize(), 3);
  EXPECT_TRUE(feature20->values()[0].isNone());
  EXPECT_TRUE(feature20->values()[1].isNone());
  EXPECT_EQ(feature20->values()[2].toStringRef(), "b");
  EXPECT_TRUE(feature10->values()[0].isNone());
  EXPECT_EQ(feature10->values()[1].toStringRef(), "a");
  EXPECT_TRUE(feature10->values()[2].isNone());

  auto partial = encoder.flush();
  ASSERT_TRUE(partial.has_value());
  const auto* partialDict =
      as<const DictTensor<int64_t>>((*partial).tensors[0].get());
  ASSERT_EQ(partialDict->batchSize(), 2);
  const auto* partial20 =
      as<const GenericNonTensor>(partialDict->get(20).get());
  const auto* partial10 =
      as<const GenericNonTensor>(partialDict->get(10).get());
  EXPECT_EQ(partial20->batchSize(), 2);
  EXPECT_EQ(partial10->batchSize(), 2);
  EXPECT_TRUE(partial20->values()[0].isNone());
  EXPECT_TRUE(partial20->values()[1].isNone());
  ASSERT_TRUE(partial10->values()[0].isString());
  EXPECT_EQ(partial10->values()[0].toStringRef(), "");
  EXPECT_TRUE(partial10->values()[1].isNone());
}

TEST_F(RebatchEncoderTest, genericDictEmptySchemaKeepsAccumulatedBatch) {
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "text", GenericFeature().dictOutput().featureIds({}).build())
          .build();
  auto inputType = ROW({"text"}, {MAP(BIGINT(), VARCHAR())});
  RebatchEncoder encoder(3, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"text"},
      {makeMapVector(
          {0},
          makeFlatVector<int64_t>({10}),
          makeFlatVector<velox::StringView>({velox::StringView("a")}))});
  auto input2 = makeRowVector(
      {"text"},
      {makeMapVector(
          {0, 0},
          makeFlatVector<int64_t>({}),
          makeFlatVector<velox::StringView>({}))});
  EXPECT_EQ(encoder.add(input1), 0);
  EXPECT_EQ(encoder.add(input2), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict = as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  EXPECT_EQ(dict->batchSize(), 3);
  EXPECT_EQ(dict->size(), 0);
}

// ---------------------------------------------------------------------------
// Dense EMBEDDING encoding: ROW<ARRAY<T>> -> DictTensor of [N, D] tensors
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderTest, denseEmbedding) {
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "col",
                          DenseFeature()
                              .embedding()
                              .listOutput()
                              .noMask()
                              .featureIds({1, 2})
                              .build())
                      .build();
  auto inputType =
      ROW({"col"}, {ROW({"1", "2"}, {ARRAY(REAL()), ARRAY(REAL())})});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto input1 = makeRowVector(
      {"col"},
      {makeRowVector(
          {"1", "2"},
          {makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}}),
           makeArrayVector<float>({{10.0f, 20.0f}, {30.0f, 40.0f}})})});
  encoder.add(input1);

  auto input2 = makeRowVector(
      {"col"},
      {makeRowVector(
          {"1", "2"},
          {makeArrayVector<float>({{5.0f, 6.0f}, {7.0f, 8.0f}}),
           makeArrayVector<float>({{50.0f, 60.0f}, {70.0f, 80.0f}})})});
  encoder.add(input2);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* list = a11::as<const ListTensor>((*batch).tensors[0].get());
  ASSERT_EQ(list->size(), 2);

  const auto* feat1 = a11::as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(feat1->batchSize(), 4);
  EXPECT_EQ(feat1->tensor().dim(), 2);
  EXPECT_FLOAT_EQ(feat1->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(feat1->tensor()[3][0].item<float>(), 7.0f);
}

TEST_F(RebatchEncoderTest, denseEmbeddingSlicesMatchEncode) {
  // Each batch must match encode() of its rows, whose width is the widest
  // array among them, in both modes. Streaming cuts the rows into batches of
  // 3 across inputs, so a batch can take a wider input after narrower ones.
  const auto check = [&](const TensorEncodingMetadata& metadata,
                         const RowTypePtr& inputType,
                         const std::vector<RowVectorPtr>& inputs,
                         const RowVectorPtr& allRows) {
    expectBatchesMatchEncode(metadata, inputType, inputs, allRows, {3});
  };
  const auto inputType =
      ROW({"col"}, {ROW({"1", "2"}, {ARRAY(REAL()), ARRAY(REAL())})});
  const auto wrap = [&](const VectorPtr& feature1, const VectorPtr& feature2) {
    return makeRowVector(
        {"col"}, {makeRowVector({"1", "2"}, {feature1, feature2})});
  };

  {
    SCOPED_TRACE("fixed width");
    const auto metadata = EncodingMetadata()
                              .addColumn(
                                  "col",
                                  DenseFeature()
                                      .embedding()
                                      .listOutput()
                                      .noMask()
                                      .featureIds({1, 2})
                                      .build())
                              .build();
    std::vector<RowVectorPtr> inputs;
    std::vector<std::vector<float>> feature1;
    std::vector<std::vector<float>> feature2;
    for (int i = 0; i < 3; ++i) {
      std::vector<std::vector<float>> input1;
      std::vector<std::vector<float>> input2;
      for (int row = 0; row < 2; ++row) {
        const float base = static_cast<float>(10 * (2 * i + row));
        input1.push_back({base, base + 1});
        input2.push_back({-base, -base - 1});
      }
      inputs.push_back(
          wrap(makeArrayVector<float>(input1), makeArrayVector<float>(input2)));
      feature1.insert(feature1.end(), input1.begin(), input1.end());
      feature2.insert(feature2.end(), input2.begin(), input2.end());
    }
    check(
        metadata,
        inputType,
        inputs,
        wrap(
            makeArrayVector<float>(feature1),
            makeArrayVector<float>(feature2)));
  }

  {
    SCOPED_TRACE("widening");
    const auto metadata = EncodingMetadata()
                              .addColumn(
                                  "col",
                                  DenseFeature()
                                      .embedding()
                                      .dictOutput()
                                      .featureIds({1, 2})
                                      .build())
                              .build();
    using Arrays =
        std::vector<std::optional<std::vector<std::optional<float>>>>;
    const Arrays feature1 = {
        {{1.0f}},
        {{2.0f, 3.0f}},
        {{4.0f, 5.0f, std::nullopt, 7.0f}},
        {{}},
        std::nullopt};
    const Arrays feature2 = {
        {{10.0f}}, std::nullopt, {{20.0f, 30.0f, 40.0f}}, {{50.0f}}, {{60.0f}}};
    const auto rows = [](const Arrays& arrays, size_t begin, size_t end) {
      return Arrays(arrays.begin() + begin, arrays.begin() + end);
    };
    std::vector<RowVectorPtr> inputs;
    for (const auto& [begin, end] :
         std::vector<std::pair<size_t, size_t>>{{0, 2}, {2, 4}, {4, 5}}) {
      inputs.push_back(wrap(
          makeNullableArrayVector<float>(rows(feature1, begin, end)),
          makeNullableArrayVector<float>(rows(feature2, begin, end))));
    }
    check(
        metadata,
        inputType,
        inputs,
        wrap(
            makeNullableArrayVector<float>(feature1),
            makeNullableArrayVector<float>(feature2)));
  }

  {
    SCOPED_TRACE("array");
    // The middle input is dictionary-wrapped and reverses its rows.
    const auto metadata =
        EncodingMetadata()
            .addColumn("col", DenseFeature().embedding().build())
            .build();
    using Arrays =
        std::vector<std::optional<std::vector<std::optional<int64_t>>>>;
    const Arrays arrays = {
        {{1}},
        {{2, 3}},
        {{4, 5, std::nullopt, 7}},
        {{}},
        std::nullopt,
        {{8, 9}}};
    const auto column = [&](size_t begin, size_t end) {
      return makeNullableArrayVector<int64_t>(
          Arrays(arrays.begin() + begin, arrays.begin() + end));
    };
    Arrays allArrays = arrays;
    std::reverse(allArrays.begin() + 2, allArrays.begin() + 5);
    check(
        metadata,
        ROW({"col"}, {ARRAY(BIGINT())}),
        {makeRowVector({"col"}, {column(0, 2)}),
         makeRowVector(
             {"col"},
             {BaseVector::wrapInDictionary(
                 nullptr, makeIndices({2, 1, 0}), 3, column(2, 5))}),
         makeRowVector({"col"}, {column(5, 6)})},
        makeRowVector({"col"}, {makeNullableArrayVector<int64_t>(allArrays)}));
  }
}

// ---------------------------------------------------------------------------
// EVENT LIST with EMBEDDING leaf:
// ROW<ARRAY<ARRAY<REAL>>> -> ListTensor of JaggedTensor(Dense[N, D]).  D is
// the slice-local max inner-array width, so two slices can legitimately carry
// different D for the same feature.   The fused encoder must pad to the batch
// max, matching encode() over the concatenated rows.   No nulls or absent
// rows are involved, so this fails with or without the candidate
// row-placement fix ("src non-batch dims must match the buffer").
// ---------------------------------------------------------------------------
TEST_F(RebatchEncoderTest, denseEmbeddingEmptyInputMatchesEncode) {
  // An input with no rows is one empty batch in batch mode, as encode() gives
  // it, for both input shapes.
  const auto metadata =
      EncodingMetadata()
          .addColumn(
              "row",
              DenseFeature().embedding().listOutput().featureIds({10}).build())
          .addColumn(
              "map",
              DenseFeature().embedding().dictOutput().featureIds({10}).build())
          .build();
  const auto inputType =
      ROW({"row", "map"},
          {ROW({"10"}, {ARRAY(REAL())}), MAP(BIGINT(), ARRAY(REAL()))});
  // Built with BaseVector::create: the vector makers copy their offsets from
  // an empty list's null data() pointer, which UBSan reports.
  const auto input = makeRowVector(
      {"row", "map"},
      {makeRowVector({"10"}, {BaseVector::create(ARRAY(REAL()), 0, pool())}),
       BaseVector::create(MAP(BIGINT(), ARRAY(REAL())), 0, pool())});

  TensorEncoder encoder(share(metadata), inputType);
  ASSERT_EQ(encoder.add(input), 1);
  auto batch = encoder.next();
  ASSERT_TRUE(batch.has_value());
  for (uint32_t i = 0; i < inputType->size(); ++i) {
    SCOPED_TRACE(inputType->nameOf(i));
    EXPECT_EQ(batch->tensors[i]->batchSize(), 0);
    EXPECT_TRUE(tensorEquals(
        batch->tensors[i],
        encode(
            input->childAt(i), &metadata.columns()->at(inputType->nameOf(i)))));
  }
}

TEST_F(RebatchEncoderTest, denseEmbeddingArrayRequiresSingleOutput) {
  const auto metadata =
      EncodingMetadata()
          .addColumn(
              "col",
              DenseFeature().embedding().listOutput().featureIds({10}).build())
          .build();
  const auto inputType = ROW({"col"}, {ARRAY(REAL())});
  const auto input = makeRowVector({"col"}, {makeArrayVector<float>({{1.0f}})});
  EXPECT_THROW(
      {
        TensorEncoder encoder(share(metadata), inputType);
        encoder.add(input);
      },
      std::exception);
}

TEST_F(RebatchEncoderTest, denseEmbeddingMapRepeatedKeyThrows) {
  // A key repeated within a map is an error in both modes, as in encode().
  const auto metadata =
      EncodingMetadata()
          .addColumn(
              "col",
              DenseFeature().embedding().listOutput().featureIds({10}).build())
          .build();
  const auto inputType = ROW({"col"}, {MAP(BIGINT(), ARRAY(REAL()))});
  const auto input = makeRowVector(
      {"col"},
      {makeMapVector(
          {0},
          makeFlatVector<int64_t>({10, 10}),
          makeArrayVector<float>({{1.0f}, {2.0f}}))});

  for (const std::optional<int64_t> batchSize :
       {std::optional<int64_t>{}, std::optional<int64_t>{2}}) {
    SCOPED_TRACE(batchSize.has_value() ? "streaming" : "batch");
    TensorEncoder encoder(share(metadata), inputType, {.batchSize = batchSize});
    EXPECT_THROW(encoder.add(input), std::exception);
  }
}

TEST_F(RebatchEncoderTest, eventListEmbeddingVaryingWidthAcrossSlices) {
  auto colMeta = JaggedFeature()
                     .listOutput()
                     .valueEncoding(
                         JaggedFeature().valueEncoding(
                             DenseFeature().noMask().featureType(
                                 encoder::DenseFeatureType::EMBEDDING)))
                     .build();
  auto metadata = EncodingMetadata().addColumn("col", colMeta).build();
  auto inputType = ROW({"col"}, {ROW({"10"}, {ARRAY(ARRAY(REAL()))})});

  // Slice 1: 2 rows, 1 candidate each, embedding width 2.
  auto input1 = makeRowVector(
      {"col"},
      {makeRowVector(
          {"10"},
          {makeArrayVector(
              {0, 1}, makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}}))})});
  // Slice 2: 2 rows, 1 candidate each, embedding width 4.
  auto input2 = makeRowVector(
      {"col"},
      {makeRowVector(
          {"10"},
          {makeArrayVector(
              {0, 1},
              makeArrayVector<float>(
                  {{10.0f, 20.0f, 30.0f, 40.0f},
                   {50.0f, 60.0f, 70.0f, 80.0f}}))})});

  RebatchEncoder encoder(4, std::move(metadata), inputType);
  EXPECT_EQ(encoder.add(input1), 0);
  EXPECT_EQ(encoder.add(input2), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 1u);

  // Reference: the non-fused encoder over all 4 rows (D = max = 4, the
  // width-2 rows zero-padded).
  auto full = makeRowVector(
      {"col"},
      {makeRowVector(
          {"10"},
          {makeArrayVector(
              {0, 1, 2, 3},
              makeArrayVector<float>(
                  {{1.0f, 2.0f},
                   {3.0f, 4.0f},
                   {10.0f, 20.0f, 30.0f, 40.0f},
                   {50.0f, 60.0f, 70.0f, 80.0f}}))})});
  auto expected = encode(full->childAt(0), &colMeta, 0, 4);
  EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
      << tensorDiff(expected, batch->tensors[0]);

  const auto* list = a11::as<const ListTensor>(batch->tensors[0].get());
  ASSERT_NE(list, nullptr);
  ASSERT_EQ(list->size(), 1u);
  const auto* jagged = a11::as<const JaggedTensor>(list->at(0).get());
  ASSERT_NE(jagged, nullptr);
  EXPECT_EQ(jagged->batchSize(), 4);
  const auto* values = a11::as<const DenseTensor>(jagged->values().get());
  ASSERT_NE(values, nullptr);
  EXPECT_EQ(values->tensor().sizes(), (std::vector<int64_t>{4, 4}));
}

TEST_F(RebatchEncoderTest, eventEmbeddingSlicesMatchEncode) {
  // Two features whose rows disagree on candidate counts, across three inputs:
  // a candidate past a feature's list, in a null list or in a null row is
  // padding, and the last input's embeddings are the widest, so streaming
  // widens the batch's earlier candidates. Each batch must match encode() of
  // its rows in every mode, output format, boundary representation and null
  // handling.
  using Embedding = std::optional<std::vector<std::optional<float>>>;
  using Lists = std::vector<std::optional<std::vector<Embedding>>>;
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
  const std::vector<vector_size_t> nullRows = {3};
  const std::vector<std::pair<size_t, size_t>> inputRanges = {
      {0, 2}, {2, 5}, {5, 6}};

  // The column of rows [begin, end), with the null rows among them.
  const auto makeColumn = [&](size_t begin, size_t end) {
    auto column = makeRowVector(
        {"1", "2"},
        {makeNullableNestedArrayVector<float>(
             Lists(feature1.begin() + begin, feature1.begin() + end)),
         makeNullableNestedArrayVector<float>(
             Lists(feature2.begin() + begin, feature2.begin() + end))});
    for (const auto row : nullRows) {
      if (row >= begin && row < end) {
        column->setNull(row - begin, true);
      }
    }
    return makeRowVector({"col"}, {column});
  };
  std::vector<RowVectorPtr> inputs;
  for (const auto& [begin, end] : inputRanges) {
    inputs.push_back(makeColumn(begin, end));
  }
  const auto allRows = makeColumn(0, feature1.size());
  const auto inputType = asRowType(allRows->type());

  for (const bool dict : {false, true}) {
    for (const auto repr : {BoundaryRepr::OFFSETS, BoundaryRepr::LENGTHS}) {
      for (const bool addMask : {false, true}) {
        SCOPED_TRACE(
            fmt::format(
                "dict={} lengths={} addMask={}",
                dict,
                repr == BoundaryRepr::LENGTHS,
                addMask));
        auto embedding =
            DenseFeature().featureType(encoder::DenseFeatureType::EMBEDDING);
        if (addMask) {
          embedding.addMask();
        } else {
          embedding.noMask();
        }
        auto column = JaggedFeature().boundaryRepr(repr).valueEncoding(
            JaggedFeature().valueEncoding(embedding));
        if (dict) {
          column.dictOutput().featureIds({1, 2});
        } else {
          column.listOutput();
        }
        expectBatchesMatchEncode(
            EncodingMetadata().addColumn("col", column.build()).build(),
            inputType,
            inputs,
            allRows,
            {1, 2, 4, 6});
      }
    }
  }
}

// The same shape with float64 declared over REAL input: the fused encoder pads
// the widened values across slices as it does the plain ones, and matches
// encode() over the concatenated rows.
TEST_F(RebatchEncoderTest, eventListEmbeddingValueTypeAcrossSlices) {
  auto colMeta =
      JaggedFeature()
          .listOutput()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding(TensorDtype::FLOAT64)))
          .build();
  auto metadata = EncodingMetadata().addColumn("col", colMeta).build();
  auto inputType = ROW({"col"}, {ROW({"10"}, {ARRAY(ARRAY(REAL()))})});
  // One candidate per row.
  const auto rows = [&](const std::vector<std::vector<float>>& embeddings) {
    std::vector<vector_size_t> offsets;
    offsets.reserve(embeddings.size());
    for (vector_size_t i = 0; i < static_cast<vector_size_t>(embeddings.size());
         ++i) {
      offsets.push_back(i);
    }
    return makeRowVector(
        {"col"},
        {makeRowVector(
            {"10"},
            {makeArrayVector(offsets, makeArrayVector<float>(embeddings))})});
  };

  RebatchEncoder encoder(4, std::move(metadata), inputType);
  EXPECT_EQ(encoder.add(rows({{0.1f, 0.2f}, {0.3f, 0.4f}})), 0);
  EXPECT_EQ(
      encoder.add(rows({{0.5f, 0.6f, 0.7f, 0.8f}, {0.9f, 1.1f, 1.2f, 1.3f}})),
      1);
  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 1u);

  auto full = rows(
      {{0.1f, 0.2f},
       {0.3f, 0.4f},
       {0.5f, 0.6f, 0.7f, 0.8f},
       {0.9f, 1.1f, 1.2f, 1.3f}});
  auto expected = encode(full->childAt(0), &colMeta, 0, 4);
  EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
      << tensorDiff(expected, batch->tensors[0]);

  const auto* list = a11::as<const ListTensor>(batch->tensors[0].get());
  ASSERT_EQ(list->size(), 1u);
  const auto* jagged = a11::as<const JaggedTensor>(list->at(0).get());
  const auto& values =
      a11::as<const DenseTensor>(jagged->values().get())->tensor();
  const auto widened = at::tensor(
                           {0.1f,
                            0.2f,
                            0.0f,
                            0.0f,
                            0.3f,
                            0.4f,
                            0.0f,
                            0.0f,
                            0.5f,
                            0.6f,
                            0.7f,
                            0.8f,
                            0.9f,
                            1.1f,
                            1.2f,
                            1.3f},
                           at::kFloat)
                           .to(at::kDouble)
                           .view({4, 4});
  EXPECT_TRUE(values.equal(widened)) << values;
}

// A declared type the input cannot widen to exactly is refused, here DOUBLE
// embeddings declared FLOAT32.
TEST_F(RebatchEncoderTest, eventListEmbeddingValueTypeRefusesNarrowing) {
  auto colMeta =
      JaggedFeature()
          .listOutput()
          .valueEncoding(
              JaggedFeature().valueEncoding(
                  DenseFeature().noMask().embedding(TensorDtype::FLOAT32)))
          .build();
  const auto metadata = EncodingMetadata().addColumn("col", colMeta).build();
  const auto inputType = ROW({"col"}, {ROW({"10"}, {ARRAY(ARRAY(DOUBLE()))})});
  auto input = makeRowVector(
      {"col"},
      {makeRowVector(
          {"10"},
          {makeArrayVector({0}, makeArrayVector<double>({{0.1, 0.2}}))})});

  EXPECT_THROW(encode(input->childAt(0), &colMeta), Error);
  EXPECT_THROW(RebatchEncoder(4, metadata, inputType), Error);
  EXPECT_THROW(TensorEncoder(share(metadata), inputType), Error);
}

// Dense EMBEDDING of a MAP's features and of a bare ARRAY, each read through
// its own binding, also honor valueType: RebatchEncoder matches encode()'s
// widened tensors.
TEST_F(RebatchEncoderTest, denseEmbeddingMapAndArrayHonorValueType) {
  const auto rebatched = [&](const ColumnMetadata& column,
                             const RowVectorPtr& input) {
    RebatchEncoder encoder(
        2,
        EncodingMetadata().addColumn("col", column).build(),
        velox::asRowType(input->type()));
    EXPECT_EQ(encoder.add(input), 1);
    return encoder.takeNext().value().tensors.at(0);
  };

  const auto mapCol = DenseFeature()
                          .noMask()
                          .embedding(TensorDtype::FLOAT64)
                          .listOutput()
                          .featureIds({10})
                          .build();
  const auto mapInput = makeRowVector(
      {"col"},
      {makeMapVector(
          {0, 1},
          makeFlatVector<int64_t>({10, 10}),
          makeArrayVector<float>({{0.1f, 0.2f}, {0.3f}}))});
  const auto mapExpected = encode(mapInput->childAt(0), &mapCol, 0, 2);
  const auto* mapList = a11::as<const ListTensor>(mapExpected.get());
  EXPECT_EQ(
      a11::as<const DenseTensor>(mapList->at(0).get())->tensor().scalar_type(),
      at::kDouble);
  const auto mapBatch = rebatched(mapCol, mapInput);
  EXPECT_TRUE(tensorEquals(mapExpected, mapBatch))
      << tensorDiff(mapExpected, mapBatch);

  const auto arrayCol = DenseFeature()
                            .noMask()
                            .embedding(TensorDtype::FLOAT64)
                            .singleOutput()
                            .build();
  const auto arrayInput =
      makeRowVector({"col"}, {makeArrayVector<float>({{0.1f, 0.2f}, {0.3f}})});
  const auto arrayExpected = encode(arrayInput->childAt(0), &arrayCol, 0, 2);
  EXPECT_EQ(
      a11::as<const DenseTensor>(arrayExpected.get())->tensor().scalar_type(),
      at::kDouble);
  const auto arrayBatch = rebatched(arrayCol, arrayInput);
  EXPECT_TRUE(tensorEquals(arrayExpected, arrayBatch))
      << tensorDiff(arrayExpected, arrayBatch);
}

// Top-level dense EMBEDDING and flat jagged EMBEDDING also honor valueType
// across encode() and RebatchEncoder.
TEST_F(RebatchEncoderTest, denseAndFlatJaggedEmbeddingHonorValueType) {
  const auto denseCol = DenseFeature()
                            .noMask()
                            .embedding(TensorDtype::FLOAT64)
                            .listOutput()
                            .featureIds({10})
                            .build();
  const auto denseInput = makeRowVector(
      {"col"},
      {makeRowVector(
          {"10"}, {makeArrayVector<float>({{0.1f, 0.2f}, {0.3f}})})});
  const auto denseExpected = encode(denseInput->childAt(0), &denseCol, 0, 2);
  const auto* denseList = a11::as<const ListTensor>(denseExpected.get());
  EXPECT_EQ(
      a11::as<const DenseTensor>(denseList->at(0).get())
          ->tensor()
          .scalar_type(),
      at::kDouble);

  RebatchEncoder denseRebatch(
      2,
      EncodingMetadata().addColumn("col", denseCol).build(),
      velox::asRowType(denseInput->type()));
  EXPECT_EQ(denseRebatch.add(denseInput), 1);
  auto denseBatch = denseRebatch.takeNext();
  ASSERT_TRUE(denseBatch.has_value());
  EXPECT_TRUE(tensorEquals(denseExpected, denseBatch->tensors[0]))
      << tensorDiff(denseExpected, denseBatch->tensors[0]);

  const auto flatCol =
      JaggedFeature()
          .singleOutput()
          .valueEncoding(
              DenseFeature().noMask().embedding(TensorDtype::FLOAT64))
          .build();
  const auto flatInput = makeRowVector(
      {"col"},
      {makeArrayVector(
          {0, 1}, makeArrayVector<float>({{0.1f, 0.2f}, {0.3f}}))});
  const auto flatExpected = encode(flatInput->childAt(0), &flatCol, 0, 2);
  const auto* flatJagged = a11::as<const JaggedTensor>(flatExpected.get());
  EXPECT_EQ(
      a11::as<const DenseTensor>(flatJagged->values().get())
          ->tensor()
          .scalar_type(),
      at::kDouble);

  RebatchEncoder flatRebatch(
      2,
      EncodingMetadata().addColumn("col", flatCol).build(),
      velox::asRowType(flatInput->type()));
  EXPECT_EQ(flatRebatch.add(flatInput), 1);
  auto flatBatch = flatRebatch.takeNext();
  ASSERT_TRUE(flatBatch.has_value());
  EXPECT_TRUE(tensorEquals(flatExpected, flatBatch->tensors[0]))
      << tensorDiff(flatExpected, flatBatch->tensors[0]);
}

namespace {

// `dense`, declaring `valueType` when it is set.
DenseFeature declaring(
    DenseFeature dense,
    std::optional<TensorDtype> valueType) {
  if (valueType.has_value()) {
    dense.valueType(*valueType);
  }
  return dense;
}

// An EVENT element of a feature group, of SCALAR items declaring `valueType`
// when it is set.
ColumnMetadata eventElement(std::optional<TensorDtype> valueType) {
  return JaggedFeature()
      .valueEncoding(
          JaggedFeature().valueEncoding(
              declaring(DenseFeature().skipNulls(), valueType)))
      .build();
}

// Expects `fn` to throw an Error that names the declared FLOAT64 valueType.
void expectValueTypeRefused(const std::function<void()>& fn) {
  try {
    fn();
    ADD_FAILURE() << "expected the declared valueType to be refused";
  } catch (const Error& error) {
    EXPECT_NE(
        std::string_view(error.what()).find("valueType=FLOAT64"),
        std::string_view::npos)
        << "message was: " << error.what();
  }
}

// A column's metadata, declaring the given valueType on its leaf when it is
// set.
using DeclaringMetadata =
    std::function<ColumnMetadata(std::optional<TensorDtype>)>;

} // namespace

// Only an EMBEDDING leaf converts its values, so every other leaf refuses a
// declared valueType rather than ignoring it: the column has no schema, and
// encode(), batch-mode TensorEncoder and RebatchEncoder throw, naming the
// valueType. Each column encodes everywhere without the declaration, so the
// declaration is what is refused.
TEST_F(RebatchEncoderTest, nonConvertingLeavesRefuseValueType) {
  const auto scalars = makeFlatVector<float>({1, 2});
  const auto arrays = makeArrayVector<float>({{1, 2}, {3}});
  const auto events =
      makeNestedArrayVectorFromJson<float>({"[[1, 2], [3]]", "[[4]]"});
  const auto eventMaps = makeArrayVector(
      {0, 1}, makeMapVector<int32_t, float>({{{1, 1.0f}}, {{2, 2.0f}}}));
  const auto weights =
      makeMapVector<int64_t, float>({{{1, 0.5f}}, {{2, 0.25f}}});

  // A MAP holding `values` as feature `id` of each row.
  const auto feature = [&](int64_t id, const VectorPtr& values) {
    return makeMapVector({0, 1}, makeFlatVector<int64_t>({id, id}), values);
  };

  const std::vector<std::tuple<std::string_view, DeclaringMetadata, VectorPtr>>
      cases{
          {"dense SCALAR",
           [](auto valueType) {
             return declaring(DenseFeature().noMask(), valueType).build();
           },
           scalars},
          {"dense SCALAR, COMBINED over a ROW",
           [](auto valueType) {
             return declaring(DenseFeature().noMask(), valueType)
                 .combinedOutput()
                 .build();
           },
           makeRowVector({"10"}, {scalars})},
          {"dense SCALAR, DICT over a MAP",
           [](auto valueType) {
             return declaring(DenseFeature().noMask(), valueType)
                 .dictOutput()
                 .featureIds({10})
                 .build();
           },
           feature(10, scalars)},
          {"jagged SCALAR, SINGLE over an ARRAY",
           [](auto valueType) {
             return JaggedFeature()
                 .singleOutput()
                 .valueEncoding(declaring(DenseFeature().noMask(), valueType))
                 .build();
           },
           arrays},
          {"jagged SCALAR, LIST over a ROW",
           [](auto valueType) {
             return JaggedFeature()
                 .listOutput()
                 .valueEncoding(declaring(DenseFeature().noMask(), valueType))
                 .build();
           },
           makeRowVector({"10"}, {arrays})},
          {"jagged SCALAR, DICT over a MAP",
           [](auto valueType) {
             return JaggedFeature()
                 .dictOutput()
                 .featureIds({10})
                 .valueEncoding(declaring(DenseFeature().noMask(), valueType))
                 .build();
           },
           feature(10, arrays)},
          {"jagged WEIGHTED, DICT over a ROW",
           [](auto valueType) {
             return JaggedFeature()
                 .dictOutput()
                 .featureIds({10})
                 .valueEncoding(declaring(
                     DenseFeature().weighted().skipNulls(), valueType))
                 .build();
           },
           makeRowVector({"10"}, {weights})},
          {"jagged SCALAR, COMBINED over a ROW",
           [](auto valueType) {
             return JaggedFeature()
                 .combinedOutput()
                 .lengths()
                 .valueEncoding(
                     declaring(DenseFeature().skipNulls(), valueType))
                 .build();
           },
           makeRowVector({"10"}, {arrays})},
          {"EVENT SCALAR, SINGLE over an ARRAY",
           [](auto valueType) {
             return JaggedFeature()
                 .singleOutput()
                 .valueEncoding(
                     JaggedFeature().valueEncoding(
                         declaring(DenseFeature().noMask(), valueType)))
                 .build();
           },
           events},
          {"EVENT SCALAR, COMBINED over a ROW",
           [](auto valueType) {
             return JaggedFeature()
                 .combinedOutput()
                 .lengths()
                 .valueEncoding(
                     JaggedFeature().valueEncoding(
                         declaring(DenseFeature().skipNulls(), valueType)))
                 .build();
           },
           makeRowVector({"10"}, {events})},
          {"group of a dense SCALAR element",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(
                     10, declaring(DenseFeature().noMask(), valueType).build())
                 .build();
           },
           makeRowVector({"10"}, {scalars})},
          {"group of a jagged SCALAR element",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(
                     10,
                     JaggedFeature()
                         .valueEncoding(
                             declaring(DenseFeature().noMask(), valueType))
                         .build())
                 .build();
           },
           makeRowVector({"10"}, {arrays})},
          {"group of an EVENT element",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(10, eventElement(valueType))
                 .build();
           },
           makeRowVector({"10"}, {events})},
          {"group of an EVENT element after a dense one",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(20, DenseFeature().noMask().build())
                 .addFeature(10, eventElement(valueType))
                 .build();
           },
           makeRowVector({"20", "10"}, {scalars, events})},
          {"group of EVENT elements, one missing",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(10, eventElement(std::nullopt))
                 .addFeature(99, eventElement(valueType))
                 .build();
           },
           makeRowVector({"10"}, {events})},
          {"group of a missing jagged SCALAR element",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(20, DenseFeature().noMask().build())
                 .addFeature(
                     99,
                     JaggedFeature()
                         .valueEncoding(
                             declaring(DenseFeature().noMask(), valueType))
                         .build())
                 .build();
           },
           makeRowVector({"20"}, {scalars})},
          {"group of a missing EVENT element",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(20, DenseFeature().noMask().build())
                 .addFeature(99, eventElement(valueType))
                 .build();
           },
           makeRowVector({"20"}, {scalars})},
          {"group of dense values per event",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(
                     10,
                     JaggedFeature()
                         .featureIds({1, 2})
                         .combinedOutput()
                         .valueEncoding(
                             declaring(DenseFeature().noMask(), valueType))
                         .build())
                 .build();
           },
           makeRowVector({"10"}, {eventMaps})},
          {"group over a MAP of an EVENT element",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(8, eventElement(valueType))
                 .build();
           },
           feature(8, events)},
          {"group over a MAP of dense values per event",
           [](auto valueType) {
             return FeatureGroup()
                 .addFeature(
                     8,
                     JaggedFeature()
                         .featureIds({1, 2})
                         .combinedOutput()
                         .valueEncoding(
                             declaring(DenseFeature().noMask(), valueType))
                         .build())
                 .build();
           },
           feature(8, eventMaps)},
      };

  for (const auto& [shape, metadataOf, column] : cases) {
    SCOPED_TRACE(shape);
    const auto input = makeRowVector({"col"}, {column});
    const auto inputType = asRowType(input->type());

    // Without the declaration, every entry point encodes the column.
    const auto plain = metadataOf(std::nullopt);
    const auto plainEncoding =
        share(EncodingMetadata().addColumn("col", plain).build());
    EXPECT_NE(detail::tryResolveTensorSchema(plain, column->type()), nullptr);
    EXPECT_NE(encode(column, &plain), nullptr);
    {
      TensorEncoder batchEncoder(plainEncoding, inputType);
      EXPECT_EQ(batchEncoder.add(input), 1);
    }
    {
      RebatchEncoder rebatcher(4, plainEncoding, inputType);
      rebatcher.add(input);
      EXPECT_TRUE(rebatcher.flush().has_value());
    }

    // With it, every entry point refuses the column.
    const auto declared = metadataOf(TensorDtype::FLOAT64);
    const auto declaredEncoding =
        share(EncodingMetadata().addColumn("col", declared).build());
    EXPECT_EQ(
        detail::tryResolveTensorSchema(declared, column->type()), nullptr);
    expectValueTypeRefused(
        [&] { detail::resolveTensorSchema(declared, column->type()); });
    expectValueTypeRefused([&] { encode(column, &declared); });
    expectValueTypeRefused([&] {
      TensorEncoder batchEncoder(declaredEncoding, inputType);
      batchEncoder.add(input);
    });
    expectValueTypeRefused([&] {
      RebatchEncoder rebatcher(4, declaredEncoding, inputType);
      rebatcher.add(input);
      rebatcher.flush();
    });
  }
}

// encodeJaggedInto(), which a caller can drive without resolving a schema,
// refuses a declared valueType on each flat leaf it streams.
TEST_F(RebatchEncoderTest, encodeJaggedIntoRefusesValueType) {
  const auto arrays = makeArrayVector<float>({{1, 2}, {3}});
  const auto weights =
      makeMapVector<int64_t, float>({{{1, 0.5f}}, {{2, 0.25f}}});
  const std::vector<std::tuple<std::string_view, DeclaringMetadata, VectorPtr>>
      cases{
          {"SINGLE over an ARRAY",
           [](auto valueType) {
             return JaggedFeature()
                 .singleOutput()
                 .valueEncoding(declaring(DenseFeature().noMask(), valueType))
                 .build();
           },
           arrays},
          {"LIST over a ROW",
           [](auto valueType) {
             return JaggedFeature()
                 .listOutput()
                 .valueEncoding(declaring(DenseFeature().noMask(), valueType))
                 .build();
           },
           makeRowVector({"10"}, {arrays})},
          {"DICT over a MAP",
           [](auto valueType) {
             return JaggedFeature()
                 .dictOutput()
                 .featureIds({10})
                 .valueEncoding(declaring(DenseFeature().noMask(), valueType))
                 .build();
           },
           makeMapVector({0, 1}, makeFlatVector<int64_t>({10, 10}), arrays)},
          {"WEIGHTED, DICT over a ROW",
           [](auto valueType) {
             return JaggedFeature()
                 .dictOutput()
                 .featureIds({10})
                 .valueEncoding(declaring(
                     DenseFeature().weighted().skipNulls(), valueType))
                 .build();
           },
           makeRowVector({"10"}, {weights})},
          {"WEIGHTED, SINGLE over a MAP",
           [](auto valueType) {
             return JaggedFeature()
                 .valueEncoding(declaring(
                     DenseFeature().weighted().skipNulls(), valueType))
                 .build();
           },
           weights},
      };

  for (const auto& [shape, metadataOf, column] : cases) {
    SCOPED_TRACE(shape);
    const auto stream = [&](const ColumnMetadata& metadata) {
      detail::TensorSink sink(JaggedRepr::Offsets);
      std::array<JaggedFeatureSink*, 1> sinks{&sink};
      detail::JaggedEncodeScratch scratch;
      return encodeJaggedInto(
          column, &metadata, 0, column->size(), sinks, scratch);
    };
    EXPECT_TRUE(stream(metadataOf(std::nullopt)));
    expectValueTypeRefused([&] { stream(metadataOf(TensorDtype::FLOAT64)); });
  }
}

// ---------------------------------------------------------------------------
// Feature group encoding: ROW<ARRAY<ARRAY<T>>> -> DictTensor
// ---------------------------------------------------------------------------

TEST_F(RebatchEncoderTest, featureGroupEvent) {
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "col",
              FeatureGroup()
                  .addFeature(
                      10,
                      encoder::JaggedFeature()
                          .valueEncoding(
                              encoder::JaggedFeature().valueEncoding(
                                  encoder::DenseFeature().skipNulls()))
                          .build())
                  .build())
          .build();
  auto inputType = ROW({"col"}, {ROW({"10"}, {ARRAY(ARRAY(BIGINT()))})});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto innerArray1 = makeArrayVector<int64_t>({{1, 2}, {3}});
  auto outerArray1 = makeArrayVector({0, 1}, innerArray1);
  auto input1 = makeRowVector({"col"}, {makeRowVector({"10"}, {outerArray1})});
  encoder.add(input1);

  auto innerArray2 = makeArrayVector<int64_t>({{4, 5}, {6}, {7, 8}, {9}});
  auto outerArray2 = makeArrayVector({0, 2}, innerArray2);
  auto input2 = makeRowVector({"col"}, {makeRowVector({"10"}, {outerArray2})});
  encoder.add(input2);

  // Flush partial (only 4 rows accumulated, but 2+2=4 = targetBatchSize).
  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict =
      a11::as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  ASSERT_NE(dict, nullptr);
  EXPECT_EQ(dict->size(), 1);
  EXPECT_EQ(dict->keyAt(0), 10);

  const auto* outerJagged = a11::as<const JaggedTensor>(dict->valueAt(0).get());
  EXPECT_EQ(outerJagged->batchSize(), 4);
}

TEST_F(RebatchEncoderTest, featureGroupRebatchesDictionaryWrappedInput) {
  // One input cut into three batches: the first slice classifies the column,
  // and the other two stream through the binding made once for the input,
  // which must address each slice's rows through the ROW's dictionary and
  // nulls. Feature 99 is missing from the ROW: it streams as no events, of
  // feature 20's inner element type.
  const auto event =
      JaggedFeature()
          .valueEncoding(JaggedFeature().valueEncoding(DenseFeature().noMask()))
          .build();
  auto colMeta = FeatureGroup()
                     .addFeature(20, event)
                     .addFeature(99, event)
                     .addFeature(10, event)
                     .build();
  auto inputType =
      ROW({"col"},
          {ROW({"10", "20"}, {ARRAY(ARRAY(BIGINT())), ARRAY(ARRAY(REAL()))})});
  RebatchEncoder rebatcher(
      2, EncodingMetadata().addColumn("col", colMeta).build(), inputType);

  // Six rows read in reverse, every third null.
  auto ids = makeArrayVector(
      {0, 1, 3, 3, 4, 6},
      makeArrayVector<int64_t>({{1, 2}, {3}, {4}, {}, {5, 6}, {7}, {8}}));
  auto weights = makeArrayVector(
      {0, 2, 2, 3, 5, 5},
      makeArrayVector<float>({{1.0f}, {2.0f, 3.0f}, {4.0f}, {5.0f}, {6.0f}}));
  auto column = BaseVector::wrapInDictionary(
      makeNulls(6, [](auto row) { return row % 3 == 1; }),
      makeIndicesInReverse(6),
      6,
      makeRowVector({"10", "20"}, {ids, weights}));
  EXPECT_EQ(rebatcher.add(makeRowVector({"col"}, {column})), 3);

  // Each batch matches encode() of its two rows.
  for (velox::vector_size_t offset = 0; offset < 6; offset += 2) {
    auto batch = rebatcher.takeNext();
    ASSERT_TRUE(batch.has_value());
    auto expected = encode(column, &colMeta, offset, 2);
    EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
        << "rows " << offset << ": "
        << tensorDiff(expected, (*batch).tensors[0]);
  }
}

// A dense element over a scalar child doesn't stream, so the column falls back
// to concatenating encode() slices, which must match one encode() of the batch.
TEST_F(RebatchEncoderTest, featureGroupEventAndScalarElements) {
  auto colMeta =
      FeatureGroup()
          .addFeature(
              10,
              JaggedFeature()
                  .valueEncoding(
                      JaggedFeature().valueEncoding(DenseFeature().noMask()))
                  .build())
          .addFeature(20, DenseFeature().build())
          .build();
  auto metadata = EncodingMetadata().addColumn("col", colMeta).build();
  auto inputType =
      ROW({"col"}, {ROW({"10", "20"}, {ARRAY(ARRAY(BIGINT())), REAL()})});
  RebatchEncoder encoder(4, std::move(metadata), inputType);

  auto makeInput = [&](const std::vector<std::vector<int64_t>>& events,
                       const std::vector<vector_size_t>& eventOffsets,
                       const std::vector<std::optional<float>>& scalars) {
    return makeRowVector(
        {"col"},
        {makeRowVector(
            {"10", "20"},
            {makeArrayVector(eventOffsets, makeArrayVector<int64_t>(events)),
             makeNullableFlatVector<float>(scalars)})});
  };
  encoder.add(makeInput({{1, 2}, {3}}, {0, 1}, {1.0f, std::nullopt}));
  encoder.add(makeInput({{4}, {5, 6}, {7}}, {0, 2}, {3.0f, 4.0f}));

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto full = makeInput(
      {{1, 2}, {3}, {4}, {5, 6}, {7}},
      {0, 1, 2, 4},
      {1.0f, std::nullopt, 3.0f, 4.0f});
  auto expected = encode(full->childAt(0), &colMeta, 0, 4);
  EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
      << tensorDiff(expected, batch->tensors[0]);
}

// A jagged feature group does not stream yet, so its slices are encoded and
// concatenated, which must match one encode() of the batch.
TEST_F(RebatchEncoderTest, jaggedFeatureGroupThroughFallback) {
  auto colMeta =
      JaggedFeature()
          .valueEncoding(
              FeatureGroup()
                  .addFeature(10, DenseFeature().build())
                  .addFeature(20, DenseFeature().embedding().noMask().build()))
          .build();
  auto metadata = EncodingMetadata().addColumn("col", colMeta).build();
  auto inputType =
      ROW({"col"}, {ARRAY(ROW({"10", "20"}, {REAL(), ARRAY(REAL())}))});
  RebatchEncoder encoder(3, std::move(metadata), inputType);

  // Each row's candidates: a score and an embedding.
  auto makeInput = [&](const std::vector<vector_size_t>& rowOffsets,
                       const std::vector<std::optional<float>>& scores,
                       const std::vector<std::vector<float>>& embeddings) {
    return makeRowVector(
        {"col"},
        {makeArrayVector(
            rowOffsets,
            makeRowVector(
                {"10", "20"},
                {makeNullableFlatVector<float>(scores),
                 makeArrayVector<float>(embeddings)}))});
  };
  encoder.add(makeInput({0, 2}, {1.0f, 2.0f, 3.0f}, {{1, 2}, {3, 4}, {5, 6}}));
  encoder.add(makeInput({0}, {std::nullopt, 5.0f}, {{7}, {8, 9}}));

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto full = makeInput(
      {0, 2, 3},
      {1.0f, 2.0f, 3.0f, std::nullopt, 5.0f},
      {{1, 2}, {3, 4}, {5, 6}, {7}, {8, 9}});
  auto expected = encode(full->childAt(0), &colMeta, 0, 3);
  EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
      << tensorDiff(expected, batch->tensors[0]);
}

// ---------------------------------------------------------------------------
// Nested EVENT jagged column (ARRAY<ARRAY<T>> -> JaggedTensor(JaggedTensor)):
// the accumulator must now STREAM the nested shape (recursive JaggedStream,
// cat()-free on emit) instead of buffering fragments and cat()-ing them.  The
// streamed batches must be byte-identical to encode() over the same row range
// (encode() is the fragments+cat reference the streaming path replaces), and
// the column must actually take the streaming path (GrowableBuffer emits
// advance).
// ---------------------------------------------------------------------------
TEST_F(RebatchEncoderTest, nestedEventStreamsAndMatchesEncode) {
  auto inputType = ROW({"col0"}, {ARRAY(ARRAY(BIGINT()))});
  // EVENT: a jagged value-encoding nested inside a jagged column -> the encoder
  // emits a nested JaggedTensor(JaggedTensor(DenseNoMask)).
  auto colMeta =
      JaggedFeature()
          .valueEncoding(JaggedFeature().valueEncoding(DenseFeature().noMask()))
          .build();
  auto metadata = EncodingMetadata().addColumn("col0", colMeta).build();

  // Slices with empty rows, empty inner arrays, and ragged lengths so both
  // offset levels get rebased across multiple appends within a batch.
  auto makeSlice = [&](const std::vector<velox::vector_size_t>& outerOffsets,
                       const std::vector<velox::vector_size_t>& innerOffsets,
                       const std::vector<int64_t>& flat) {
    auto flatVec = makeFlatVector<int64_t>(flat);
    auto innerArray = makeArrayVector(innerOffsets, flatVec);
    auto outerArray = makeArrayVector(outerOffsets, innerArray);
    return makeRowVector({"col0"}, {outerArray});
  };

  std::vector<velox::RowVectorPtr> inputs = {
      // 3 rows: [[1,2],[3]], [[4]], [[5,6],[7,8]]
      makeSlice({0, 2, 3}, {0, 2, 3, 4, 6}, {1, 2, 3, 4, 5, 6, 7, 8}),
      // 2 rows: [], [[9],[10,11]]
      makeSlice({0, 0}, {0, 1}, {9, 10, 11}),
      // 4 rows: [[12,13,14]], [], [[15]], [[16,17],[18]]
      makeSlice({0, 1, 1, 2}, {0, 3, 4, 6}, {12, 13, 14, 15, 16, 17, 18}),
  };

  // Concatenate the inputs to form the encode() reference.
  velox::vector_size_t totalRows = 0;
  for (const auto& in : inputs) {
    totalRows += in->size();
  }
  auto concatenated = velox::BaseVector::create(inputType, totalRows, pool());
  velox::vector_size_t off = 0;
  for (const auto& in : inputs) {
    concatenated->copy(in.get(), off, 0, in->size());
    off += in->size();
  }
  auto concatChild =
      std::dynamic_pointer_cast<velox::RowVector>(concatenated)->childAt(0);

  // Enables GrowableBuffer emit stats for this test and guarantees they are
  // disabled again even if an assertion aborts the test early.
  struct RebatchStatsGuard {
    RebatchStatsGuard() {
      setRebatchBufferStatsEnabled(true);
    }
    ~RebatchStatsGuard() {
      setRebatchBufferStatsEnabled(false);
    }
  };
  RebatchStatsGuard statsGuard;
  const int64_t emitsBefore = rebatchBufferEmitCount();

  // targetBatchSize=4 over 9 rows -> batches [4, 4, 1] that straddle the slice
  // boundaries, so each batch appends fragments from multiple slices.
  RebatchEncoder encoder(4, std::move(metadata), inputType);
  for (const auto& in : inputs) {
    encoder.add(in);
  }
  std::vector<EncodedBatch> batches;
  while (auto b = encoder.takeNext()) {
    batches.push_back(std::move(*b));
  }
  if (auto partial = encoder.flush()) {
    batches.push_back(std::move(*partial));
  }

  velox::vector_size_t rangeOffset = 0;
  for (const auto& batch : batches) {
    ASSERT_EQ(batch.tensors.size(), 1u);
    auto batchRows =
        static_cast<velox::vector_size_t>(batch.tensors[0]->batchSize());
    auto expected = encode(concatChild, &colMeta, rangeOffset, batchRows);
    EXPECT_TRUE(tensorEquals(expected, batch.tensors[0]))
        << "range@" << rangeOffset << ": "
        << tensorDiff(expected, batch.tensors[0]);
    rangeOffset += batchRows;
  }
  EXPECT_EQ(rangeOffset, totalRows);

  // The nested column must have STREAMED (recursive JaggedStream drives
  // GrowableBuffers), not fallen back to fragment cat -- the fallback path
  // allocates no GrowableBuffer, so the emit counter would not advance.
  EXPECT_GT(rebatchBufferEmitCount(), emitsBefore);
}

TEST_F(RebatchEncoderTest, countsJaggedFragments) {
  // A deduplicated column has no streaming path, so every slice is encoded as
  // a fragment: one input cut into three batches counts three.
  auto meta = JaggedFeature()
                  .dictOutput()
                  .featureIds({10})
                  .deduplicateFeatureIds({10})
                  .valueEncoding(DenseFeature().noMask())
                  .build();
  auto column = makeMapVector(
      {0, 1, 2, 3, 4, 5},
      makeFlatVector<int64_t>({10, 10, 10, 10, 10, 10}),
      makeArrayVector<int64_t>({{1}, {1}, {2}, {2, 3}, {}, {1}}));
  auto input = makeRowVector({"dedup"}, {column});

  setRebatchBufferStatsEnabled(true);
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder rebatcher(
      2,
      EncodingMetadata().addColumn("dedup", meta).build(),
      velox::asRowType(input->type()));
  EXPECT_EQ(rebatcher.add(input), 3);
  EXPECT_EQ(rebatchFragmentCount() - fragmentsBefore, 3);
  setRebatchBufferStatsEnabled(false);
}

TEST_F(RebatchEncoderTest, flatColumnsStreamWithoutAClassificationFragment) {
  // Flat columns know their streams from their output schema, so even their
  // first slice streams: no slice is encoded as a fragment. A masked ARRAY, a
  // weighted SINGLE MAP, a DICT ROW with a feature it lacks, and a weighted
  // LIST ROW, each cut into three batches matching encode() of their rows.
  auto arrayMeta = JaggedFeature()
                       .valueEncoding(DenseFeature().addMask())
                       .featureIds({1})
                       .build();
  auto weightedMeta = JaggedFeature()
                          .valueEncoding(DenseFeature().weighted().skipNulls())
                          .build();
  auto rowMeta = JaggedFeature()
                     .dictOutput()
                     .featureIds({20, 99, 10})
                     .valueEncoding(DenseFeature().skipNulls())
                     .build();
  auto weightedRowMeta =
      JaggedFeature()
          .listOutput()
          .featureIds({10})
          .valueEncoding(DenseFeature().weighted().skipNulls())
          .build();
  auto columns = std::vector<velox::VectorPtr>{
      makeNullableArrayVector<int64_t>(
          {{{1, std::nullopt}}, {{2}}, {{}}, {{3, 4}}, std::nullopt, {{5}}}),
      makeMapVector<int64_t, float>(
          {{{1, 0.5f}}, {}, {{2, 1.5f}, {3, 2.5f}}, {}, {{4, 3.5f}}, {}}),
      makeRowVector(
          {"10", "20"},
          {makeArrayVector<float>({{1.0f}, {}, {2.0f, 3.0f}, {4.0f}, {}, {}}),
           makeArrayVector<float>({{5.0f}, {6.0f}, {}, {}, {7.0f}, {8.0f}})}),
      makeRowVector(
          {"10"},
          {makeMapVector<int64_t, float>(
              {{{1, 0.5f}},
               {},
               {{2, 1.5f}, {3, 2.5f}},
               {},
               {{4, 3.5f}},
               {}})})};
  auto input =
      makeRowVector({"array", "weighted", "row", "weightedRow"}, columns);
  auto metadata = EncodingMetadata()
                      .addColumn("array", arrayMeta)
                      .addColumn("weighted", weightedMeta)
                      .addColumn("row", rowMeta)
                      .addColumn("weightedRow", weightedRowMeta)
                      .build();
  const std::vector<const ColumnMetadata*> columnMetas = {
      &arrayMeta, &weightedMeta, &rowMeta, &weightedRowMeta};

  // Count fragments while the input is encoded.
  struct RebatchStatsGuard {
    RebatchStatsGuard() {
      setRebatchBufferStatsEnabled(true);
    }
    ~RebatchStatsGuard() {
      setRebatchBufferStatsEnabled(false);
    }
  };
  RebatchStatsGuard statsGuard;
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder rebatcher(
      2, std::move(metadata), velox::asRowType(input->type()));
  EXPECT_EQ(rebatcher.add(input), 3);
  EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);

  // Each batch matches encode() of its two rows, column by column.
  for (velox::vector_size_t offset = 0; offset < 6; offset += 2) {
    auto batch = rebatcher.takeNext();
    ASSERT_TRUE(batch.has_value());
    for (size_t c = 0; c < columns.size(); ++c) {
      auto expected = encode(columns[c], columnMetas[c], offset, 2);
      EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[c]))
          << "column " << c << ", rows " << offset << ": "
          << tensorDiff(expected, (*batch).tensors[c]);
    }
  }
}

TEST_F(RebatchEncoderTest, flatColumnsStreamFromSchemaEdgeCases) {
  // Streams set up from the schema carry its repr and dtypes, and size their
  // values from the first slice that writes any: an INTEGER ARRAY whose
  // boundaries are LENGTHS, an ARRAY whose first batch holds no values, and
  // one that holds none in any batch. Each is cut into three batches that
  // encode no fragment and match encode() of their rows.
  auto lengthsMeta =
      JaggedFeature().lengths().valueEncoding(DenseFeature().noMask()).build();
  auto sparseFirstMeta =
      JaggedFeature().valueEncoding(DenseFeature().skipNulls()).build();
  auto emptyMeta =
      JaggedFeature().valueEncoding(DenseFeature().addMask()).build();
  auto columns = std::vector<velox::VectorPtr>{
      makeArrayVector<int32_t>({{1, 2}, {}, {3}, {4, 5, 6}, {}, {7}}),
      makeNullableArrayVector<int64_t>(
          {std::nullopt, {{}}, {{1, 2, 3}}, {{4}}, {{5, 6}}, {{7}}}),
      makeNullableArrayVector<float>(
          {{{}}, std::nullopt, {{}}, {{}}, std::nullopt, {{}}})};
  auto input = makeRowVector({"lengths", "sparseFirst", "empty"}, columns);
  auto metadata = EncodingMetadata()
                      .addColumn("lengths", lengthsMeta)
                      .addColumn("sparseFirst", sparseFirstMeta)
                      .addColumn("empty", emptyMeta)
                      .build();
  const std::vector<const ColumnMetadata*> columnMetas = {
      &lengthsMeta, &sparseFirstMeta, &emptyMeta};

  // Count fragments while the input is encoded.
  setRebatchBufferStatsEnabled(true);
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder rebatcher(
      2, std::move(metadata), velox::asRowType(input->type()));
  EXPECT_EQ(rebatcher.add(input), 3);
  EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
  setRebatchBufferStatsEnabled(false);

  // Each batch matches encode() of its two rows, column by column.
  for (velox::vector_size_t offset = 0; offset < 6; offset += 2) {
    auto batch = rebatcher.takeNext();
    ASSERT_TRUE(batch.has_value());
    for (size_t c = 0; c < columns.size(); ++c) {
      auto expected = encode(columns[c], columnMetas[c], offset, 2);
      EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[c]))
          << "column " << c << ", rows " << offset << ": "
          << tensorDiff(expected, (*batch).tensors[c]);
    }
  }
}

TEST_F(RebatchEncoderTest, firstSliceWithoutValuesDoesNotSizeTheValues) {
  // The first batch's first slice holds no values, so it cannot size them: the
  // next slice, whose values are what the batch holds per row, does, and the
  // batch fits without growing.
  auto meta = JaggedFeature().valueEncoding(DenseFeature().noMask()).build();
  auto inputType = ROW({"col"}, {ARRAY(BIGINT())});
  auto empty =
      makeRowVector({"col"}, {makeArrayVector<int64_t>({{}, {}, {}, {}})});
  auto full = makeRowVector(
      {"col"},
      {makeArrayVector<int64_t>(
          {{1, 2, 3, 4, 5, 6, 7, 8},
           {9, 10, 11, 12, 13, 14, 15, 16},
           {17, 18, 19, 20, 21, 22, 23, 24},
           {25, 26, 27, 28, 29, 30, 31, 32}})});

  setRebatchBufferStatsEnabled(true);
  const int64_t growsBefore = rebatchBufferGrowCount();
  RebatchEncoder rebatcher(
      8, EncodingMetadata().addColumn("col", meta).build(), inputType);
  EXPECT_EQ(rebatcher.add(empty), 0);
  EXPECT_EQ(rebatcher.add(full), 1);
  EXPECT_EQ(rebatchBufferGrowCount(), growsBefore);
  setRebatchBufferStatsEnabled(false);

  // The batch is the empty rows' and then the full rows'.
  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto both = makeArrayVector<int64_t>(
      {{},
       {},
       {},
       {},
       {1, 2, 3, 4, 5, 6, 7, 8},
       {9, 10, 11, 12, 13, 14, 15, 16},
       {17, 18, 19, 20, 21, 22, 23, 24},
       {25, 26, 27, 28, 29, 30, 31, 32}});
  auto expected = encode(both, &meta, 0, 8);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(RebatchEncoderTest, nestedColumnsStreamWithoutAClassificationFragment) {
  // Nested columns know their streams from their output schema too, outer and
  // inner, so even their first slice streams: no slice is encoded as a
  // fragment. An EVENT ARRAY<ARRAY<T>> with a masked leaf, and a feature group
  // ROW of EVENT elements with one it lacks, each cut into three batches
  // matching encode() of their rows.
  auto eventMeta =
      JaggedFeature()
          .valueEncoding(
              JaggedFeature().valueEncoding(DenseFeature().addMask()))
          .build();
  auto groupMeta =
      FeatureGroup()
          .addFeature(
              10,
              JaggedFeature()
                  .valueEncoding(
                      JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
                  .build())
          .addFeature(
              99,
              JaggedFeature()
                  .valueEncoding(
                      JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
                  .build())
          .build();
  auto columns = std::vector<velox::VectorPtr>{
      makeNestedArrayVectorFromJson<int64_t>(
          {"[[1, null], [2]]",
           "[]",
           "[[3]]",
           "null",
           "[[4, 5], [], [6]]",
           "[[7]]"}),
      makeRowVector(
          {"10"},
          {makeNestedArrayVectorFromJson<float>(
              {"[[1.5]]",
               "[[2.5], [3.5]]",
               "[]",
               "[[4.5]]",
               "[[]]",
               "[[5.5, 6.5]]"})})};
  auto input = makeRowVector({"event", "group"}, columns);
  auto metadata = EncodingMetadata()
                      .addColumn("event", eventMeta)
                      .addColumn("group", groupMeta)
                      .build();
  const std::vector<const ColumnMetadata*> columnMetas = {
      &eventMeta, &groupMeta};

  // Count fragments while the input is encoded.
  setRebatchBufferStatsEnabled(true);
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder rebatcher(
      2, std::move(metadata), velox::asRowType(input->type()));
  EXPECT_EQ(rebatcher.add(input), 3);
  EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
  setRebatchBufferStatsEnabled(false);

  // Each batch matches encode() of its two rows, column by column.
  for (velox::vector_size_t offset = 0; offset < 6; offset += 2) {
    auto batch = rebatcher.takeNext();
    ASSERT_TRUE(batch.has_value());
    for (size_t c = 0; c < columns.size(); ++c) {
      auto expected = encode(columns[c], columnMetas[c], offset, 2);
      EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[c]))
          << "column " << c << ", rows " << offset << ": "
          << tensorDiff(expected, (*batch).tensors[c]);
    }
  }
}

TEST_F(RebatchEncoderTest, keyedJaggedColumnReadsAReorderedInputOnlyById) {
  // A KeyedJaggedTensor's keys are its declared ROW's children. Without
  // feature ids an input must list them in the same order, so one listing them
  // otherwise is rejected rather than putting values under the wrong keys. A
  // column selecting its features by id binds each by name.
  auto declared =
      ROW({"c"}, {ROW({"10", "20"}, {ARRAY(BIGINT()), ARRAY(BIGINT())})});
  auto reordered = makeRowVector(
      {"c"},
      {makeRowVector(
          {"20", "10"},
          {makeArrayVector<int64_t>({{200}}),
           makeArrayVector<int64_t>({{100}})})});

  // Positional features: rejected.
  auto positional = JaggedFeature().combinedOutput().lengths().valueEncoding(
      DenseFeature().skipNulls());
  RebatchEncoder byPosition(
      1,
      EncodingMetadata().addColumn("c", positional.build()).build(),
      declared);
  EXPECT_THROW(byPosition.add(reordered), Error);

  // Features by id: each read from its named child, as encode() reads them.
  auto byIdMeta = JaggedFeature()
                      .combinedOutput()
                      .lengths()
                      .featureIds({10, 20})
                      .valueEncoding(DenseFeature().skipNulls())
                      .build();
  RebatchEncoder byId(
      1, EncodingMetadata().addColumn("c", byIdMeta).build(), declared);
  ASSERT_EQ(byId.add(reordered), 1);
  auto batch = byId.takeNext();
  auto expected = encode(reordered->childAt(0), &byIdMeta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(RebatchEncoderTest, keyedJaggedColumnReadsAMissingFeatureAsEmptyRows) {
  // A column selecting its features by id, whose second input lacks feature
  // 20: its key stays, with empty rows for that input, as a null under SKIP.
  auto meta = JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .featureIds({10, 20})
                  .valueEncoding(DenseFeature().skipNulls())
                  .build();
  auto first = makeRowVector(
      {"c"},
      {makeRowVector(
          {"10", "20"},
          {makeArrayVector<int64_t>({{100}}),
           makeArrayVector<int64_t>({{200}})})});
  auto lacking = makeRowVector(
      {"c"}, {makeRowVector({"10"}, {makeArrayVector<int64_t>({{101}})})});
  RebatchEncoder rebatcher(
      2,
      EncodingMetadata().addColumn("c", meta).build(),
      velox::asRowType(first->type()));
  rebatcher.add(first);
  ASSERT_EQ(rebatcher.add(lacking), 1);
  auto batch = rebatcher.takeNext();

  // As encode() of both rows, feature 20 null in the second.
  auto expected = encode(
      makeRowVector(
          {"10", "20"},
          {makeArrayVector<int64_t>({{100}, {101}}),
           makeNullableArrayVector<int64_t>({{{200}}, std::nullopt})}),
      &meta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(RebatchEncoderTest, flatKeyedJaggedColumnStreamsWithoutFragments) {
  // A ROW's features as a KeyedJaggedTensor stream per key from the first
  // slice, and each batch assembles them: INTEGER ids under indexType=SCHEMA,
  // so int32 lengths, with nulls skipped, cut into three batches matching
  // encode() of their rows.
  auto meta = JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(DenseFeature().skipNulls())
                  .build();
  setColumnKjtIndexType(meta, KjtIndexType::SCHEMA);
  auto column = makeRowVector(
      {"a", "b"},
      {makeNullableArrayVector<int32_t>(
           {{{1, std::nullopt}}, {{2}}, {{}}, {{3, 4}}, std::nullopt, {{5}}}),
       makeArrayVector<int32_t>({{6}, {}, {7, 8}, {}, {9}, {10}})});
  auto input = makeRowVector({"kjt"}, {column});
  auto metadata = EncodingMetadata().addColumn("kjt", meta).build();

  // Count fragments while the input is encoded.
  setRebatchBufferStatsEnabled(true);
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder rebatcher(
      2, std::move(metadata), velox::asRowType(input->type()));
  EXPECT_EQ(rebatcher.add(input), 3);
  EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
  setRebatchBufferStatsEnabled(false);

  // Each batch matches encode() of its two rows.
  for (velox::vector_size_t offset = 0; offset < 6; offset += 2) {
    auto batch = rebatcher.takeNext();
    ASSERT_TRUE(batch.has_value());
    auto expected = encode(column, &meta, offset, 2);
    EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
        << "rows " << offset << ": "
        << tensorDiff(expected, (*batch).tensors[0]);
  }
}

TEST_F(RebatchEncoderTest, keyedJaggedColumnDeclaringOffsetsThrows) {
  // A KeyedJaggedTensor holds lengths only, so a column encoding to one, flat
  // or bitmask, cannot have the OFFSETS it declares, encoded once or streamed.
  auto column = makeRowVector(
      {"a", "b"},
      {makeArrayVector<int64_t>({{1}, {0, 2}}),
       makeArrayVector<int64_t>({{3}, {4, 0}})});
  auto input = makeRowVector({"kjt"}, {column});
  const auto expectLengthsRequired = [](const std::function<void()>& fn) {
    try {
      fn();
      ADD_FAILURE() << "expected a KeyedJaggedTensor column to require LENGTHS";
    } catch (const Error& e) {
      EXPECT_NE(
          std::string_view(e.what()).find("must declare LENGTHS boundaries"),
          std::string_view::npos)
          << e.what();
    }
  };

  for (const auto& meta :
       {JaggedFeature()
            .combinedOutput()
            .offsets()
            .valueEncoding(DenseFeature().skipNulls())
            .build(),
        JaggedFeature()
            .combinedOutput()
            .offsets()
            .valueEncoding(BitmaskFeature())
            .build()}) {
    expectLengthsRequired([&] { encode(column, &meta); });
    expectLengthsRequired([&] {
      RebatchEncoder(
          2,
          EncodingMetadata().addColumn("kjt", meta).build(),
          velox::asRowType(input->type()));
    });
  }
}

TEST_F(RebatchEncoderTest, weightedKeyedJaggedColumnStreamsWithoutFragments) {
  // A ROW's weighted features as a KeyedJaggedTensor stream per key too,
  // whether MAPs or ARRAY<ROW<K, V>> pairs: INTEGER ids, kept as int32 under
  // indexType=SCHEMA and widened to int64 under INT64, with a null row and a
  // null weight's pair skipped, and a null pair's fields read. One row, then
  // five: a batch completed by the second input, one from a single slice, and
  // a flushed one, each matching encode() of its rows.
  auto maps = makeRowVector(
      {"a", "b"},
      {makeNullableMapVector<int32_t, float>(
           {{{{1, 0.5f}}},
            {{{2, 1.5f}, {3, std::nullopt}}},
            std::nullopt,
            {{}},
            {{{4, 2.5f}}},
            {{{5, 3.5f}, {6, 4.5f}}}}),
       makeMapVector<int32_t, float>(
           {{{7, 5.5f}}, {}, {{8, 6.5f}}, {{9, 7.5f}}, {}, {{10, 8.5f}}})});
  auto aPairs = makeRowVector(
      {makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6}),
       makeNullableFlatVector<float>(
           {0.5f, 1.5f, std::nullopt, 2.5f, 3.5f, 4.5f})});
  aPairs->setNull(4, true);
  auto pairs = makeRowVector(
      {"a", "b"},
      {makeArrayVector({0, 1, 3, 3, 3, 4}, aPairs, {2}),
       makeArrayVector(
           {0, 1, 1, 2, 3, 3},
           makeRowVector(
               {makeFlatVector<int32_t>({7, 8, 9, 10}),
                makeFlatVector<float>({5.5f, 6.5f, 7.5f, 8.5f})}))});

  for (const auto& column : {maps, pairs}) {
    for (const auto indexType : {KjtIndexType::SCHEMA, KjtIndexType::INT64}) {
      SCOPED_TRACE(
          fmt::format(
              "{} {}",
              column == maps ? "maps" : "pairs",
              indexType == KjtIndexType::SCHEMA ? "SCHEMA" : "INT64"));
      auto meta = JaggedFeature()
                      .combinedOutput()
                      .lengths()
                      .valueEncoding(DenseFeature().weighted().skipNulls())
                      .build();
      setColumnKjtIndexType(meta, indexType);
      auto metadata = EncodingMetadata().addColumn("kjt", meta).build();

      // Encode one row, then five, counting fragments.
      setRebatchBufferStatsEnabled(true);
      const int64_t fragmentsBefore = rebatchFragmentCount();
      RebatchEncoder rebatcher(
          2, std::move(metadata), ROW({"kjt"}, {column->type()}));
      for (const auto& [offset, rows] :
           {std::pair<vector_size_t, vector_size_t>{0, 1}, {1, 5}}) {
        rebatcher.add(makeRowVector(
            {"kjt"},
            {std::dynamic_pointer_cast<RowVector>(
                column->slice(offset, rows))}));
      }
      std::vector<EncodedBatch> batches;
      while (auto batch = rebatcher.takeNext()) {
        batches.push_back(std::move(*batch));
      }
      if (auto batch = rebatcher.flush()) {
        batches.push_back(std::move(*batch));
      }
      EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
      setRebatchBufferStatsEnabled(false);

      // Each batch matches encode() of its rows.
      ASSERT_EQ(batches.size(), 3);
      vector_size_t offset = 0;
      for (const auto& batch : batches) {
        const auto& tensor = batch.tensors[0];
        const auto rows = static_cast<vector_size_t>(tensor->batchSize());
        auto expected = encode(column, &meta, offset, rows);
        EXPECT_TRUE(tensorEquals(expected, tensor))
            << "rows " << offset << ": " << tensorDiff(expected, tensor);
        offset += rows;
      }
      EXPECT_EQ(offset, column->size());
    }
  }
}

TEST_F(RebatchEncoderTest, weightedKeyedJaggedColumnWithoutKeysStreams) {
  // A weighted KeyedJaggedTensor that selects no feature streams too: no keys,
  // [0, rows] lengths, and empty int64 ids and float weights, as encode()
  // gives.
  auto column = makeRowVector(
      {"a"}, {makeMapVector<int32_t, float>({{{1, 0.5f}}, {}, {{2, 1.5f}}})});
  auto meta = JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .featureIds({})
                  .valueEncoding(DenseFeature().weighted().skipNulls())
                  .build();
  auto metadata = EncodingMetadata().addColumn("kjt", meta).build();

  setRebatchBufferStatsEnabled(true);
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder rebatcher(
      2, std::move(metadata), ROW({"kjt"}, {column->type()}));
  EXPECT_EQ(rebatcher.add(makeRowVector({"kjt"}, {column})), 1);
  auto batch = rebatcher.takeNext();
  auto flushed = rebatcher.flush();
  EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
  setRebatchBufferStatsEnabled(false);

  ASSERT_TRUE(batch.has_value());
  ASSERT_TRUE(flushed.has_value());
  EXPECT_TRUE(tensorEquals(encode(column, &meta, 0, 2), batch->tensors[0]))
      << tensorDiff(encode(column, &meta, 0, 2), batch->tensors[0]);
  EXPECT_TRUE(tensorEquals(encode(column, &meta, 2, 1), flushed->tensors[0]))
      << tensorDiff(encode(column, &meta, 2, 1), flushed->tensors[0]);
}

TEST_F(RebatchEncoderTest, eventCombinedColumnStreamsWithoutFragments) {
  // A ROW's EVENT features as a KeyedJaggedTensor of candidate slots stream
  // per key: each row's candidates the most events any feature has, a slot
  // past a feature's own events empty, null items skipped whatever the leaf
  // declares, with a null row, a null feature and a null event, under offsets
  // and lengths. One row, then five: a batch completed by the second input,
  // one from a single slice, and a flushed one, each matching encode() of its
  // rows.
  auto column = makeRowVector(
      {"a", "b"},
      {makeNestedArrayVectorFromJson<int64_t>(
           {"[[1, 2], [3]]",
            "[[4, null]]",
            "[[5]]",
            "null",
            "[]",
            "[[6], [7, 8], [9]]"}),
       makeNestedArrayVectorFromJson<int64_t>(
           {"[[10]]",
            "[[11], null, [12]]",
            "[[13]]",
            "[[14, 15]]",
            "[[16]]",
            "[]"})});
  column->setNull(2, true);

  for (const bool lengths : {false, true}) {
    SCOPED_TRACE(lengths ? "lengths" : "offsets");
    auto events = JaggedFeature();
    if (lengths) {
      events.lengths();
    }
    auto meta = events.combinedOutput()
                    .valueEncoding(
                        JaggedFeature().valueEncoding(DenseFeature().noMask()))
                    .build();
    auto metadata = EncodingMetadata().addColumn("events", meta).build();

    // Encode one row, then five, counting fragments.
    setRebatchBufferStatsEnabled(true);
    const int64_t fragmentsBefore = rebatchFragmentCount();
    RebatchEncoder rebatcher(
        2, std::move(metadata), ROW({"events"}, {column->type()}));
    for (const auto& [offset, rows] :
         {std::pair<vector_size_t, vector_size_t>{0, 1}, {1, 5}}) {
      rebatcher.add(makeRowVector(
          {"events"},
          {std::dynamic_pointer_cast<RowVector>(column->slice(offset, rows))}));
    }
    std::vector<EncodedBatch> batches;
    while (auto batch = rebatcher.takeNext()) {
      batches.push_back(std::move(*batch));
    }
    if (auto batch = rebatcher.flush()) {
      batches.push_back(std::move(*batch));
    }
    EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
    setRebatchBufferStatsEnabled(false);

    // Each batch matches encode() of its rows.
    ASSERT_EQ(batches.size(), 3);
    vector_size_t offset = 0;
    for (const auto& batch : batches) {
      const auto& tensor = batch.tensors[0];
      const auto rows = static_cast<vector_size_t>(tensor->batchSize());
      auto expected = encode(column, &meta, offset, rows);
      EXPECT_TRUE(tensorEquals(expected, tensor))
          << "rows " << offset << ": " << tensorDiff(expected, tensor);
      offset += rows;
    }
    EXPECT_EQ(offset, column->size());
  }
}

TEST_F(RebatchEncoderTest, eventCombinedColumnReadsAReorderedInputOnlyById) {
  // An EVENT KeyedJaggedTensor's keys are its declared ROW's children. Without
  // feature ids an input must list them in the same order, so one listing them
  // otherwise is rejected rather than putting events under the wrong keys. A
  // column selecting its features by id binds each by name.
  auto declared = ROW(
      {"c"},
      {ROW({"10", "20"}, {ARRAY(ARRAY(BIGINT())), ARRAY(ARRAY(BIGINT()))})});
  auto reordered = makeRowVector(
      {"c"},
      {makeRowVector(
          {"20", "10"},
          {makeNestedArrayVectorFromJson<int64_t>({"[[200], [201]]"}),
           makeNestedArrayVectorFromJson<int64_t>({"[[100]]"})})});
  auto events = [] {
    return JaggedFeature().combinedOutput().valueEncoding(
        JaggedFeature().valueEncoding(DenseFeature().noMask()));
  };

  // Positional features: rejected.
  RebatchEncoder byPosition(
      1, EncodingMetadata().addColumn("c", events().build()).build(), declared);
  EXPECT_THROW(byPosition.add(reordered), Error);

  // Features by id: each read from its named child, as encode() reads them.
  auto byIdMeta = events().featureIds({10, 20}).build();
  RebatchEncoder byId(
      1, EncodingMetadata().addColumn("c", byIdMeta).build(), declared);
  ASSERT_EQ(byId.add(reordered), 1);
  auto batch = byId.takeNext();
  auto expected = encode(reordered->childAt(0), &byIdMeta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(RebatchEncoderTest, bareArrayEmbeddingStreamsWithoutFragments) {
  // A bare ARRAY<ARRAY<T>> with an EMBEDDING leaf streams as one feature: each
  // row's inner arrays as [D] rows, D the batch's widest, under the leaf's
  // candidates (EVENT, SINGLE) or as a flat jagged column (whatever the
  // format but COMBINED), masked or not. One row, then six: a batch completed
  // by the second input, two from a single slice, and a flushed one, each
  // matching encode() of its rows.
  auto column = makeNullableNestedArrayVector<float>(
      {{{{{1.0f, 2.0f}}, {{3.0f}}}},
       {{{{4.0f, 5.0f, 6.0f}}}},
       std::nullopt,
       {{}},
       {{{{7.0f}}, std::nullopt, {{8.0f, std::nullopt}}}},
       {{{{9.0f}}}},
       {{{{10.0f, 11.0f}}}}});
  const std::vector<std::pair<std::string, ColumnMetadata>> metas{
      {"event single",
       JaggedFeature()
           .valueEncoding(
               JaggedFeature().valueEncoding(DenseFeature().embedding()))
           .build()},
      {"flat masked",
       JaggedFeature()
           .lengths()
           .valueEncoding(DenseFeature().embedding().addMask())
           .build()},
      {"flat dict",
       JaggedFeature()
           .dictOutput()
           .valueEncoding(DenseFeature().embedding())
           .build()},
  };

  for (const auto& [name, meta] : metas) {
    SCOPED_TRACE(name);
    auto metadata = EncodingMetadata().addColumn("embedding", meta).build();

    // Encode one row, then six, counting fragments.
    setRebatchBufferStatsEnabled(true);
    const int64_t fragmentsBefore = rebatchFragmentCount();
    RebatchEncoder rebatcher(
        2, std::move(metadata), ROW({"embedding"}, {column->type()}));
    for (const auto& [offset, rows] :
         {std::pair<vector_size_t, vector_size_t>{0, 1}, {1, 6}}) {
      rebatcher.add(
          makeRowVector({"embedding"}, {column->slice(offset, rows)}));
    }
    std::vector<EncodedBatch> batches;
    while (auto batch = rebatcher.takeNext()) {
      batches.push_back(std::move(*batch));
    }
    if (auto batch = rebatcher.flush()) {
      batches.push_back(std::move(*batch));
    }
    EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
    setRebatchBufferStatsEnabled(false);

    // Each batch matches encode() of its rows.
    ASSERT_EQ(batches.size(), 4);
    vector_size_t offset = 0;
    for (const auto& batch : batches) {
      const auto& tensor = batch.tensors[0];
      const auto rows = static_cast<vector_size_t>(tensor->batchSize());
      auto expected = encode(column, &meta, offset, rows);
      EXPECT_TRUE(tensorEquals(expected, tensor))
          << "rows " << offset << ": " << tensorDiff(expected, tensor);
      offset += rows;
    }
    EXPECT_EQ(offset, column->size());
  }
}

TEST_F(RebatchEncoderTest, bareArrayEmbeddingRejectsWhatEncodeRejects) {
  // A flat bare ARRAY<ARRAY<T>> with an EMBEDDING leaf to COMBINED, or with
  // deduplicated ids: encode() rejects both, and so does the rebatcher.
  auto column = makeNestedArrayVectorFromJson<float>({"[[1, 2], [3]]"});
  const std::vector<std::pair<std::string, ColumnMetadata>> metas{
      {"combined",
       JaggedFeature()
           .combinedOutput()
           .valueEncoding(DenseFeature().embedding())
           .build()},
      {"deduplicated",
       JaggedFeature()
           .deduplicateFeatureIds({0})
           .valueEncoding(DenseFeature().embedding())
           .build()},
  };

  for (const auto& [name, meta] : metas) {
    SCOPED_TRACE(name);

    // encode() rejects it.
    EXPECT_THROW(encode(column, &meta, 0, column->size()), std::exception);

    // So does the rebatcher, building the encoder or encoding the input.
    EXPECT_THROW(
        {
          RebatchEncoder rebatcher(
              1,
              EncodingMetadata().addColumn("embedding", meta).build(),
              ROW({"embedding"}, {column->type()}));
          rebatcher.add(makeRowVector({"embedding"}, {column}));
          rebatcher.flush();
        },
        std::exception);
  }
}

TEST_F(RebatchEncoderTest, featureGroupRejectsFlatElementTurningMap) {
  // Flat jagged feature 10 is ARRAY<BIGINT> in the first input and a MAP in the
  // second: the rebatcher rejects the second rather than read its keys.
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "group",
                          FeatureGroup()
                              .addFeature(
                                  10,
                                  JaggedFeature()
                                      .valueEncoding(DenseFeature().skipNulls())
                                      .build())
                              .build())
                      .build();
  auto first = makeRowVector({"10"}, {makeArrayVector<int64_t>({{1, 2}, {3}})});
  auto second =
      makeRowVector({"10"}, {makeMapVector<int64_t, float>({{{4, 0.5f}}})});

  // The first input encodes, the second throws.
  RebatchEncoder rebatcher(
      4, std::move(metadata), ROW({"group"}, {first->type()}));
  rebatcher.add(makeRowVector({"group"}, {first}));
  EXPECT_THROW(
      rebatcher.add(makeRowVector({"group"}, {second})), facebook::a11::Error);
}

TEST_F(RebatchEncoderTest, mixedFeatureGroupStreamsWithoutFragments) {
  // A feature group of every element kind it builds one by one streams: an
  // EVENT element, a dense scalar masked, a flat jagged element, and one the
  // ROW lacks, with null ROW rows. One row, then six: a batch completed by the
  // second input, two from a single slice, and a flushed one of the last row,
  // each matching encode() of its rows.
  auto column = makeRowVector(
      {"10", "20", "30"},
      {makeNestedArrayVectorFromJson<int64_t>(
           {"[[1, 2], [3]]",
            "[]",
            "[[4]]",
            "null",
            "[[5], [6, 7]]",
            "[[8]]",
            "[[9]]"}),
       makeNullableFlatVector<float>(
           {1.5f, std::nullopt, 2.5f, 3.5f, 4.5f, std::nullopt, 5.5f}),
       makeNullableArrayVector<int32_t>(
           {{{1, std::nullopt}},
            {{2}},
            {{}},
            {{3, 4}},
            std::nullopt,
            {{5}},
            {{6}}})});
  column->setNull(1, true);
  column->setNull(4, true);
  auto meta =
      FeatureGroup()
          .addFeature(
              10,
              JaggedFeature()
                  .valueEncoding(
                      JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
                  .build())
          .addFeature(20, DenseFeature().addMask().build())
          .addFeature(
              30,
              JaggedFeature().valueEncoding(DenseFeature().addMask()).build())
          .addFeature(
              40,
              JaggedFeature().valueEncoding(DenseFeature().skipNulls()).build())
          .build();
  auto metadata = EncodingMetadata().addColumn("group", meta).build();

  // Encode one row, then six, counting fragments.
  setRebatchBufferStatsEnabled(true);
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder rebatcher(
      2, std::move(metadata), ROW({"group"}, {column->type()}));
  for (const auto& [offset, rows] :
       {std::pair<vector_size_t, vector_size_t>{0, 1}, {1, 6}}) {
    rebatcher.add(makeRowVector(
        {"group"},
        {std::dynamic_pointer_cast<RowVector>(column->slice(offset, rows))}));
  }
  std::vector<EncodedBatch> batches;
  while (auto batch = rebatcher.takeNext()) {
    batches.push_back(std::move(*batch));
  }
  if (auto batch = rebatcher.flush()) {
    batches.push_back(std::move(*batch));
  }
  EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
  setRebatchBufferStatsEnabled(false);

  // Each batch matches encode() of its rows.
  ASSERT_EQ(batches.size(), 4);
  EXPECT_EQ(batches.back().tensors[0]->batchSize(), 1);
  vector_size_t offset = 0;
  for (const auto& batch : batches) {
    const auto& tensor = batch.tensors[0];
    const auto rows = static_cast<vector_size_t>(tensor->batchSize());
    auto expected = encode(column, &meta, offset, rows);
    EXPECT_TRUE(tensorEquals(expected, tensor))
        << "rows " << offset << ": " << tensorDiff(expected, tensor);
    offset += rows;
  }
  EXPECT_EQ(offset, column->size());
}

TEST_F(RebatchEncoderTest, featureGroupRejectsDenseScalarSkippingNulls) {
  // A dense scalar keeps a slot per row, so a group element skipping its nulls
  // is rejected by the rebatcher as by encode().
  auto column = makeRowVector(
      {"20"}, {makeNullableFlatVector<float>({1.5f, std::nullopt})});
  auto meta =
      FeatureGroup().addFeature(20, DenseFeature().skipNulls().build()).build();

  // encode() rejects it.
  EXPECT_THROW(encode(column, &meta, 0, 2), facebook::a11::Error);

  // So does the rebatcher.
  EXPECT_THROW(
      {
        RebatchEncoder rebatcher(
            2,
            EncodingMetadata().addColumn("group", meta).build(),
            ROW({"group"}, {column->type()}));
        rebatcher.add(makeRowVector({"group"}, {column}));
      },
      facebook::a11::Error);
}

TEST_F(RebatchEncoderTest, nestedEventRebatchesDictionaryWrappedInput) {
  // One input cut into three batches: the first slice classifies the column,
  // and the other two stream through the outer and inner decodes made once
  // for the input, which must address each slice's rows through both
  // dictionaries.
  auto colMeta =
      JaggedFeature()
          .valueEncoding(JaggedFeature().valueEncoding(DenseFeature().noMask()))
          .build();
  auto inputType = ROW({"col0"}, {ARRAY(ARRAY(BIGINT()))});
  RebatchEncoder rebatcher(
      2, EncodingMetadata().addColumn("col0", colMeta).build(), inputType);

  // Eight inner arrays read in reverse, grouped into six rows read in reverse.
  auto innerArrays = BaseVector::wrapInDictionary(
      nullptr,
      makeIndicesInReverse(8),
      8,
      makeArrayVector<int64_t>(
          {{1, 2}, {3}, {4}, {}, {5, 6}, {7}, {8, 9, 10}, {11}}));
  auto column = BaseVector::wrapInDictionary(
      nullptr,
      makeIndicesInReverse(6),
      6,
      makeArrayVector({0, 2, 3, 3, 5, 6}, innerArrays));
  EXPECT_EQ(rebatcher.add(makeRowVector({"col0"}, {column})), 3);

  // Each batch matches encode() of its two rows.
  for (velox::vector_size_t offset = 0; offset < 6; offset += 2) {
    auto batch = rebatcher.takeNext();
    ASSERT_TRUE(batch.has_value());
    auto expected = encode(column, &colMeta, offset, 2);
    EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
        << "rows " << offset << ": "
        << tensorDiff(expected, (*batch).tensors[0]);
  }
}

// A presenceBitmask column streams its single-key KeyedJaggedTensor without
// fragments. Target 2 over inputs of 3 and 2 rows makes batch 1 straddle the
// inputs and leaves a 1-row flush, so both a batch completed by the next input
// and the partial batch are covered.
TEST_F(RebatchEncoderTest, presenceBitmaskAcrossInputs) {
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "col",
                          JaggedFeature()
                              .combinedOutput()
                              .lengths()
                              .valueEncoding(BitmaskFeature())
                              .build())
                      .build();
  auto inputType =
      ROW({"col"}, {ROW({"0", "1"}, {ARRAY(INTEGER()), ARRAY(INTEGER())})});

  // Row 0: f0=[1,0,2], f1=[0,5,0] -> masks [1,2,1].
  // Row 1: f0=[3], f1=[0] -> masks [1].
  // Row 2: empty.
  auto first = makeRowVector(
      {"col"},
      {makeRowVector(
          {"0", "1"},
          {makeArrayVector<int32_t>({{1, 0, 2}, {3}, {}}),
           makeArrayVector<int32_t>({{0, 5, 0}, {0}, {}})})});

  // Row 3: f0=[4,null], f1=[6,7] -> masks [3,2]; the null leaves bit 0 clear.
  // Row 4: null arrays in both features -> length 0.
  auto f0 = makeNullableArrayVector<int32_t>({{4, std::nullopt}, {8}});
  auto f1 = makeNullableArrayVector<int32_t>({{6, 7}, {9}});
  f0->setNull(1, true);
  f1->setNull(1, true);
  auto second = makeRowVector({"col"}, {makeRowVector({"0", "1"}, {f0, f1})});

  setRebatchBufferStatsEnabled(true);
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder encoder(2, std::move(metadata), inputType);
  EXPECT_EQ(encoder.add(first), 1);
  EXPECT_EQ(encoder.add(second), 2);
  std::vector<TensorPtr> batches;
  while (auto batch = encoder.takeNext()) {
    batches.push_back(batch->tensors.at(0));
  }
  auto partial = encoder.flush();
  ASSERT_TRUE(partial.has_value());
  batches.push_back(partial->tensors.at(0));
  EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
  setRebatchBufferStatsEnabled(false);

  auto kjt = [](const std::vector<int64_t>& lengths,
                const std::vector<int32_t>& masks) {
    return std::make_shared<KeyedJaggedTensor>(
        std::vector<std::string>{"presence_bitmask"},
        at::tensor(lengths, at::kLong),
        std::make_shared<DenseTensor>(at::tensor(masks, at::kInt), 0));
  };
  const std::vector<TensorPtr> expected = {
      kjt({3, 1}, {1, 2, 1, 1}),
      kjt({0, 2}, {3, 2}),
      kjt({0}, {}),
  };
  ASSERT_EQ(batches.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_TRUE(tensorEquals(expected[i], batches[i]))
        << "batch " << i << ": " << tensorDiff(expected[i], batches[i]);
  }
}

TEST_F(RebatchEncoderTest, groupedBitmaskStreamsWithoutFragments) {
  // A grouped bitmask column streams a KeyedJaggedTensor of a key per group,
  // each its own rows: a null group, null arrays and a null element. One row,
  // then five: a batch completed by the second input, one from a single
  // slice, and a flushed one, each matching encode() of its rows.
  auto groupA = makeRowVector(
      {"0", "1"},
      {makeNullableArrayVector<int64_t>(
           {{1, 0}, {2}, {}, {3, std::nullopt}, {0}, {4}}),
       makeNullableArrayVector<int64_t>({{0, 5}, {0}, {}, {6, 7}, {1}, {0}})});
  groupA->setNull(2, true);
  auto b0 = makeArrayVector<int64_t>({{1}, {}, {2, 3}, {4}, {}, {5}});
  b0->setNull(4, true);
  auto groupB = makeRowVector({"0"}, {b0});
  auto column = makeRowVector({"a", "b"}, {groupA, groupB});
  auto meta = JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(BitmaskFeature())
                  .build();
  auto metadata = EncodingMetadata().addColumn("bitmask", meta).build();

  // Encode one row, then five, counting fragments.
  setRebatchBufferStatsEnabled(true);
  const int64_t fragmentsBefore = rebatchFragmentCount();
  RebatchEncoder rebatcher(
      2, std::move(metadata), ROW({"bitmask"}, {column->type()}));
  for (const auto& [offset, rows] :
       {std::pair<vector_size_t, vector_size_t>{0, 1}, {1, 5}}) {
    rebatcher.add(makeRowVector(
        {"bitmask"},
        {std::dynamic_pointer_cast<RowVector>(column->slice(offset, rows))}));
  }
  std::vector<EncodedBatch> batches;
  while (auto batch = rebatcher.takeNext()) {
    batches.push_back(std::move(*batch));
  }
  if (auto batch = rebatcher.flush()) {
    batches.push_back(std::move(*batch));
  }
  EXPECT_EQ(rebatchFragmentCount(), fragmentsBefore);
  setRebatchBufferStatsEnabled(false);

  // Each batch matches encode() of its rows.
  ASSERT_EQ(batches.size(), 3);
  vector_size_t offset = 0;
  for (const auto& batch : batches) {
    const auto& tensor = batch.tensors[0];
    const auto rows = static_cast<vector_size_t>(tensor->batchSize());
    auto expected = encode(column, &meta, offset, rows);
    EXPECT_TRUE(tensorEquals(expected, tensor))
        << "rows " << offset << ": " << tensorDiff(expected, tensor);
    offset += rows;
  }
  EXPECT_EQ(offset, column->size());
}

TEST_F(RebatchEncoderTest, groupedBitmaskReadsAReorderedInputOnlyById) {
  // A grouped bitmask's keys are its declared ROW's groups. Without group ids
  // an input must list them in the same order, so one listing them otherwise
  // is rejected rather than putting bitmasks under the wrong keys. A column
  // selecting its groups by id binds each by name.
  auto group = ROW({"0"}, {ARRAY(BIGINT())});
  auto declared = ROW({"c"}, {ROW({"10", "20"}, {group, group})});
  auto reordered = makeRowVector(
      {"c"},
      {makeRowVector(
          {"20", "10"},
          {makeRowVector({"0"}, {makeArrayVector<int64_t>({{1, 0}})}),
           makeRowVector({"0"}, {makeArrayVector<int64_t>({{0}})})})});

  // Positional groups: rejected.
  auto positional = JaggedFeature()
                        .combinedOutput()
                        .lengths()
                        .valueEncoding(BitmaskFeature())
                        .build();
  RebatchEncoder byPosition(
      1, EncodingMetadata().addColumn("c", positional).build(), declared);
  EXPECT_THROW(byPosition.add(reordered), Error);

  // Groups by id: each read from its named child, as encode() reads them.
  auto byIdMeta = JaggedFeature()
                      .combinedOutput()
                      .lengths()
                      .featureIds({10, 20})
                      .valueEncoding(BitmaskFeature())
                      .build();
  RebatchEncoder byId(
      1, EncodingMetadata().addColumn("c", byIdMeta).build(), declared);
  ASSERT_EQ(byId.add(reordered), 1);
  auto batch = byId.takeNext();
  auto expected = encode(reordered->childAt(0), &byIdMeta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(RebatchEncoderTest, groupedBitmaskGroupReorderingItsFeaturesThrows) {
  // A group's features are its children by position, bit f for child f, so a
  // later input listing them in another order is rejected rather than swapping
  // their bits.
  auto declared =
      ROW({"c"},
          {ROW({"10"}, {ROW({"a", "b"}, {ARRAY(BIGINT()), ARRAY(BIGINT())})})});
  auto reordered = makeRowVector(
      {"c"},
      {makeRowVector(
          {"10"},
          {makeRowVector(
              {"b", "a"},
              {makeArrayVector<int64_t>({{1}}),
               makeArrayVector<int64_t>({{0}})})})});
  auto meta = JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .featureIds({10})
                  .valueEncoding(BitmaskFeature())
                  .build();
  RebatchEncoder encoder(
      1, EncodingMetadata().addColumn("c", meta).build(), declared);
  EXPECT_THROW(encoder.add(reordered), Error);
}

TEST_F(RebatchEncoderTest, bitmaskInputSwitchingFlatAndGroupedThrows) {
  // A column declared grouped keeps its groups, and one declared flat its one
  // group, so an input of the other shape, its children named alike, is
  // rejected rather than read as a different number of groups.
  auto arrays = [&] { return makeArrayVector<int64_t>({{1}}); };
  auto group = [&] { return makeRowVector({"0"}, {arrays()}); };
  auto flat =
      makeRowVector({"c"}, {makeRowVector({"10", "20"}, {arrays(), arrays()})});
  auto grouped =
      makeRowVector({"c"}, {makeRowVector({"10", "20"}, {group(), group()})});
  auto meta = JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .featureIds({10, 20})
                  .valueEncoding(BitmaskFeature())
                  .build();

  RebatchEncoder declaredGrouped(
      1,
      EncodingMetadata().addColumn("c", meta).build(),
      asRowType(grouped->type()));
  EXPECT_THROW(declaredGrouped.add(flat), Error);

  RebatchEncoder declaredFlat(
      1,
      EncodingMetadata().addColumn("c", meta).build(),
      asRowType(flat->type()));
  EXPECT_THROW(declaredFlat.add(grouped), Error);
}

TEST_F(RebatchEncoderTest, bitmaskSliceWithoutMasksMatchesEncode) {
  // A slice whose rows' first feature has no elements has no masks, so, as
  // encode() of it, writes none and leaves feature 1's arrays unchecked. Row 0
  // has an empty and a nonempty array; row 1 is aligned.
  auto column = makeRowVector(
      {"0", "1"},
      {makeArrayVector<int64_t>({{}, {1, 0}}),
       makeArrayVector<int64_t>({{1}, {0, 1}})});
  auto meta = JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(BitmaskFeature())
                  .build();
  RebatchEncoder rebatcher(
      1,
      EncodingMetadata().addColumn("c", meta).build(),
      ROW({"c"}, {column->type()}));

  ASSERT_EQ(rebatcher.add(makeRowVector({"c"}, {column})), 2);
  for (vector_size_t row = 0; row < column->size(); ++row) {
    auto batch = rebatcher.takeNext();
    ASSERT_TRUE(batch.has_value());
    auto expected = encode(column, &meta, row, 1);
    EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
        << "row " << row << ": " << tensorDiff(expected, batch->tensors[0]);
  }
}

// ---------------------------------------------------------------------------
// Empty projection: an empty / all-INPUT_ONLY jagged MAP converts to explicit
// empty featureIds, and the FLAT-MAP encoder then returns a
// supported empty DICT container (JaggedEncoder wrapEntries({}, DICT)).  The
// fused streaming RebatchEncoder must handle this zero-entry (zero-stream)
// container -- the pre-streaming fragment+cat accumulator did -- and emit an
// empty DICT rather than throw.  The fuzzer helper always creates >=1 feature
// id, so this shape is only covered here.
// ---------------------------------------------------------------------------
TEST_F(RebatchEncoderTest, emptyFeatureIdJaggedMapEmitsEmptyDict) {
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "col",
                          JaggedFeature()
                              .dictOutput()
                              .featureIds({}) // empty projection -> empty DICT
                              .valueEncoding(DenseFeature().skipNulls())
                              .build())
                      .build();
  auto inputType = ROW({"col"}, {MAP(BIGINT(), ARRAY(BIGINT()))});
  RebatchEncoder encoder(3, std::move(metadata), inputType);

  // Contents are irrelevant under an empty projection. Use a partial flush to
  // verify the output carries the actual row count, not the target batch size.
  auto keys = makeFlatVector<int64_t>({100, 200});
  auto values = makeArrayVector<int64_t>({{1, 2}, {3}});
  auto input = makeRowVector({"col"}, {makeMapVector({0, 2}, keys, values)});

  std::optional<EncodedBatch> batch;
  // Must not throw on the fused path for the supported empty-DICT input.
  ASSERT_NO_THROW({
    encoder.add(input);
    batch = encoder.flush();
  });
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 1);

  const auto* dict =
      a11::as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  ASSERT_NE(dict, nullptr);
  EXPECT_EQ(dict->size(), 0);
  EXPECT_EQ(dict->batchSize(), 2);
}

TEST_F(RebatchEncoderTest, emptyFeatureIdJaggedMapEmitsEmptyList) {
  auto metadata = EncodingMetadata()
                      .addColumn(
                          "col",
                          JaggedFeature()
                              .listOutput()
                              .featureIds({}) // empty projection -> empty LIST
                              .valueEncoding(DenseFeature().skipNulls())
                              .build())
                      .build();
  auto inputType = ROW({"col"}, {MAP(BIGINT(), ARRAY(BIGINT()))});
  RebatchEncoder encoder(3, std::move(metadata), inputType);

  auto keys = makeFlatVector<int64_t>({100, 200});
  auto values = makeArrayVector<int64_t>({{1, 2}, {3}});
  auto input = makeRowVector({"col"}, {makeMapVector({0, 2}, keys, values)});

  encoder.add(input);
  auto batch = encoder.flush();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 1);

  const auto* list = a11::as<const ListTensor>((*batch).tensors[0].get());
  ASSERT_NE(list, nullptr);
  EXPECT_EQ(list->size(), 0);
  EXPECT_EQ(list->batchSize(), 2);
}

// ---------------------------------------------------------------------------
// Per-input stream reuse (InputStream).
//
// The column-major path builds a SourceView per ROW child and reuses it across
// the slices of one input. Bool children are the sharpest case: they are
// bit-packed, so the view is UNPACKED into the cache's arena rather than
// borrowed, and a stale entry is therefore real data from the wrong input
// rather than a dangling read a sanitizer would flag.
// ---------------------------------------------------------------------------

namespace {
TensorEncodingMetadata colMajorBoolMetadata() {
  return EncodingMetadata()
      .addColumn(
          "col",
          DenseFeature()
              .combinedOutput()
              .columnMajor()
              .nullHandling(NullHandling::NO_MASK)
              .build())
      .build();
}

TensorEncodingMetadata boolMetadataWithIds(bool columnMajor) {
  return EncodingMetadata()
      .addColumn(
          "col",
          DenseFeature()
              .combinedOutput()
              .featureIds({0, 1})
              .columnMajor(columnMajor)
              .nullHandling(NullHandling::NO_MASK)
              .build())
      .build();
}
} // namespace

// The featureIds path resolves BOTH layouts through resolveRowChildSource, so
// the reuse has to hold for the strided write too -- and there the cached view
// spans the whole input rather than the slice's window, which is exactly what
// a wrong span would corrupt. Both layouts are covered here so the row-major
// half is not left to the column-major tests below.
//
// A loop with SCOPED_TRACE rather than a value-parameterised suite: the target
// lists its tests statically, which INSTANTIATE_TEST_SUITE_P does not support,
// and turning that off for the whole target would slow listing for every test
// in it to accommodate this one.
TEST_F(RebatchEncoderTest, mappedSlicesMatchOneShot) {
  for (const bool columnMajor : {false, true}) {
    SCOPED_TRACE(columnMajor ? "columnMajor" : "rowMajor");

    auto inputType = ROW({"col"}, {ROW({"0", "1"}, {BOOLEAN(), BOOLEAN()})});
    auto input = makeRowVector(
        {"col"},
        {makeRowVector(
            {"0", "1"},
            {makeFlatVector<bool>({true, false, true, false, true, false}),
             makeFlatVector<bool>({false, false, true, true, false, true})})});

    RebatchEncoder sliced(2, boolMetadataWithIds(columnMajor), inputType);
    ASSERT_EQ(sliced.add(input), 3);

    RebatchEncoder oneShot(6, boolMetadataWithIds(columnMajor), inputType);
    ASSERT_EQ(oneShot.add(input), 1);
    auto whole = oneShot.takeNext();
    ASSERT_TRUE(whole.has_value());
    const auto* want = a11::as<const DenseTensor>((*whole).tensors[0].get());

    for (int64_t batch = 0; batch < 3; ++batch) {
      auto got = sliced.takeNext();
      ASSERT_TRUE(got.has_value()) << "batch " << batch;
      const auto* have = a11::as<const DenseTensor>((*got).tensors[0].get());
      for (int64_t feature = 0; feature < 2; ++feature) {
        for (int64_t row = 0; row < 2; ++row) {
          // Column-major is [feature, row]; row-major is [row, feature].
          const auto haveVal = columnMajor
              ? have->tensor()[feature][row].item<bool>()
              : have->tensor()[row][feature].item<bool>();
          const auto wantVal = columnMajor
              ? want->tensor()[feature][batch * 2 + row].item<bool>()
              : want->tensor()[batch * 2 + row][feature].item<bool>();
          EXPECT_EQ(haveVal, wantVal)
              << "batch=" << batch << " feature=" << feature << " row=" << row;
        }
      }
    }
  }
}

// A dictionary-wrapped ROW reads its children through the parent's indices,
// so a child view reused across slices has to span the PARENT's length -- here
// shorter than the children, reordered, and with a null of its own. A view
// sized to the first slice, or to the child, reads the wrong rows.
TEST_F(RebatchEncoderTest, dictionaryRowSlicesMatchOneShot) {
  for (const bool columnMajor : {false, true}) {
    SCOPED_TRACE(columnMajor ? "columnMajor" : "rowMajor");

    const auto metadata = EncodingMetadata()
                              .addColumn(
                                  "col",
                                  DenseFeature()
                                      .combinedOutput()
                                      .columnMajor(columnMajor)
                                      .nullHandling(NullHandling::ADD_MASK)
                                      .build())
                              .build();
    auto inputType = ROW({"col"}, {ROW({"0", "1"}, {BOOLEAN(), BOOLEAN()})});
    auto base = makeRowVector(
        {"0", "1"},
        {makeNullableFlatVector<bool>(
             {true, false, std::nullopt, true, false, true, false, true}),
         makeFlatVector<bool>(
             {false, true, true, false, false, true, true, false})});
    // Six rows over eight, in a new order, the third of them null.
    auto input = makeRowVector(
        {"col"},
        {BaseVector::wrapInDictionary(
            makeNulls(6, [](auto row) { return row == 2; }),
            makeIndices({7, 5, 3, 1, 0, 2}),
            6,
            base)});

    RebatchEncoder sliced(2, metadata, inputType);
    ASSERT_EQ(sliced.add(input), 3);
    for (int64_t batch = 0; batch < 3; ++batch) {
      auto got = sliced.takeNext();
      ASSERT_TRUE(got.has_value()) << "batch " << batch;
      EXPECT_TRUE(tensorEquals(
          (*got).tensors[0],
          encode(
              input->childAt(0)->slice(batch * 2, 2),
              &metadata.columns()->at("col"))))
          << "batch " << batch;
    }
  }
}

TEST_F(RebatchEncoderTest, dictionaryMapSlicesMatchOneShot) {
  for (const bool columnMajor : {false, true}) {
    SCOPED_TRACE(columnMajor ? "columnMajor" : "rowMajor");

    const auto metadata = EncodingMetadata()
                              .addColumn(
                                  "col",
                                  DenseFeature()
                                      .combinedOutput()
                                      .columnMajor(columnMajor)
                                      .featureIds({10, 20})
                                      .build())
                              .build();
    auto inputType = ROW({"col"}, {MAP(BIGINT(), REAL())});
    auto base = makeNullableMapVector<int64_t, float>({
        {{{10, 1.0f}, {20, 2.0f}}},
        {{{10, std::nullopt}}},
        {{{20, 3.0f}, {30, 9.0f}}},
        std::nullopt,
        {{{10, 4.0f}}},
        {{}},
        {{{20, 5.0f}, {10, 6.0f}}},
        {{{10, 7.0f}, {20, std::nullopt}}},
    });
    // Six rows over eight, in a new order, the third of them null.
    auto input = makeRowVector(
        {"col"},
        {BaseVector::wrapInDictionary(
            makeNulls(6, [](auto row) { return row == 2; }),
            makeIndices({7, 5, 3, 1, 0, 2}),
            6,
            base)});

    RebatchEncoder sliced(2, metadata, inputType);
    ASSERT_EQ(sliced.add(input), 3);
    for (int64_t batch = 0; batch < 3; ++batch) {
      auto got = sliced.takeNext();
      ASSERT_TRUE(got.has_value()) << "batch " << batch;
      EXPECT_TRUE(tensorEquals(
          (*got).tensors[0],
          encode(
              input->childAt(0)->slice(batch * 2, 2),
              &metadata.columns()->at("col"))))
          << "batch " << batch;
    }
  }
}

TEST_F(RebatchEncoderTest, columnMajorBoolSlicesMatchOneShot) {
  // Slicing changes only which window of the child each call consumes, so it
  // must not change what comes out. The reused view spans the whole input
  // while each slice reads further into it, which is the part that would go
  // wrong if the view were sized to the first slice.
  auto inputType = ROW({"col"}, {ROW({"0", "1"}, {BOOLEAN(), BOOLEAN()})});
  auto input = makeRowVector(
      {"col"},
      {makeRowVector(
          {"0", "1"},
          {makeFlatVector<bool>({true, false, true, false, true, false}),
           makeFlatVector<bool>({false, false, true, true, false, true})})});

  RebatchEncoder sliced(2, colMajorBoolMetadata(), inputType);
  ASSERT_EQ(sliced.add(input), 3);

  RebatchEncoder oneShot(6, colMajorBoolMetadata(), inputType);
  ASSERT_EQ(oneShot.add(input), 1);
  auto whole = oneShot.takeNext();
  ASSERT_TRUE(whole.has_value());
  const auto* want = a11::as<const DenseTensor>((*whole).tensors[0].get());

  for (int64_t batch = 0; batch < 3; ++batch) {
    auto got = sliced.takeNext();
    ASSERT_TRUE(got.has_value()) << "batch " << batch;
    const auto* have = a11::as<const DenseTensor>((*got).tensors[0].get());
    for (int64_t feature = 0; feature < 2; ++feature) {
      for (int64_t row = 0; row < 2; ++row) {
        EXPECT_EQ(
            have->tensor()[feature][row].item<bool>(),
            want->tensor()[feature][batch * 2 + row].item<bool>())
            << "batch " << batch << " feature " << feature << " row " << row;
      }
    }
  }
}

TEST_F(RebatchEncoderTest, columnMajorStreamsDroppedBetweenInputs) {
  // A cached view borrows from the input that built it, so the next input has
  // to rebuild. Two inputs of identical shape and opposite values: if the
  // second reuses the first's entries, its rows read back inverted rather
  // than crashing, so nothing but a value check catches it.
  auto inputType = ROW({"col"}, {ROW({"0"}, {BOOLEAN()})});
  RebatchEncoder encoder(2, colMajorBoolMetadata(), inputType);

  auto allTrue = makeRowVector(
      {"col"}, {makeRowVector({"0"}, {makeFlatVector<bool>({true, true})})});
  auto allFalse = makeRowVector(
      {"col"}, {makeRowVector({"0"}, {makeFlatVector<bool>({false, false})})});

  // add() reports batches READY, cumulatively, not batches produced by the
  // call.
  ASSERT_EQ(encoder.add(allTrue), 1);
  ASSERT_EQ(encoder.add(allFalse), 2);

  auto first = encoder.takeNext();
  ASSERT_TRUE(first.has_value());
  const auto* d1 = a11::as<const DenseTensor>((*first).tensors[0].get());
  EXPECT_TRUE(d1->tensor()[0][0].item<bool>());
  EXPECT_TRUE(d1->tensor()[0][1].item<bool>());

  auto second = encoder.takeNext();
  ASSERT_TRUE(second.has_value());
  const auto* d2 = a11::as<const DenseTensor>((*second).tensors[0].get());
  EXPECT_FALSE(d2->tensor()[0][0].item<bool>()) << "reused the previous input";
  EXPECT_FALSE(d2->tensor()[0][1].item<bool>()) << "reused the previous input";
}

TEST_F(RebatchEncoderTest, primitiveStreamsAcrossSlicesAndInputs) {
  // Primitive columns whose views are built rather than borrowed: a dictionary
  // over a nullable base, and booleans, which are unpacked. Each input is cut
  // into three slices that reuse one view, and the second input has to
  // rebuild it: reusing the first input's view would read back its values.
  auto inputType = ROW({"ids", "flags"}, {BIGINT(), BOOLEAN()});
  auto metadata =
      EncodingMetadata()
          .addColumn("ids", DenseFeature().combinedOutput().build())
          .addColumn("flags", DenseFeature().combinedOutput().build())
          .build();
  RebatchEncoder encoder(2, std::move(metadata), inputType);

  // The indices reverse the base, so row i reads base row 5 - i.
  const auto makeInput = [&](const std::vector<std::optional<int64_t>>& ids,
                             const std::vector<std::optional<bool>>& flags) {
    std::vector<std::optional<int64_t>> base(ids.rbegin(), ids.rend());
    return makeRowVector(
        {"ids", "flags"},
        {BaseVector::wrapInDictionary(
             nullptr,
             makeIndices(6, [](auto row) { return 5 - row; }),
             6,
             makeNullableFlatVector<int64_t>(base)),
         makeNullableFlatVector<bool>(flags)});
  };
  const std::vector<std::optional<int64_t>> idsA{
      5, std::nullopt, 3, 2, std::nullopt, 0};
  const std::vector<std::optional<bool>> flagsA{
      true, false, std::nullopt, true, false, true};
  const std::vector<std::optional<int64_t>> idsB{
      std::nullopt, 14, 13, std::nullopt, 11, 10};
  const std::vector<std::optional<bool>> flagsB{
      false, true, true, std::nullopt, true, false};

  ASSERT_EQ(encoder.add(makeInput(idsA, flagsA)), 3);
  ASSERT_EQ(encoder.add(makeInput(idsB, flagsB)), 6);

  const auto expectColumn = [](const DenseMaskedTensor& have,
                               const auto& want,
                               int64_t firstRow,
                               const char* column) {
    using T = typename std::decay_t<decltype(want)>::value_type::value_type;
    for (int64_t row = 0; row < 2; ++row) {
      const auto& expected = want[firstRow + row];
      EXPECT_EQ(have.tensor()[row].item<T>(), expected.value_or(T{}))
          << column << " row " << firstRow + row;
      EXPECT_EQ(have.mask()[row].item<bool>(), expected.has_value())
          << column << " row " << firstRow + row;
    }
  };
  for (int64_t batch = 0; batch < 6; ++batch) {
    auto got = encoder.takeNext();
    ASSERT_TRUE(got.has_value()) << "batch " << batch;
    const bool second = batch >= 3;
    const int64_t firstRow = (batch % 3) * 2;
    expectColumn(
        *a11::as<const DenseMaskedTensor>((*got).tensors[0].get()),
        second ? idsB : idsA,
        firstRow,
        second ? "second input ids" : "first input ids");
    expectColumn(
        *a11::as<const DenseMaskedTensor>((*got).tensors[1].get()),
        second ? flagsB : flagsA,
        firstRow,
        second ? "second input flags" : "first input flags");
  }
}

// ---------------------------------------------------------------------------
// Arena-off regression guard: with no arena pool the streaming GrowableBuffers
// must refill their allocation in place across batches, exactly as they did
// before arenas existed.  The production call pattern is one add() per input
// with takeNext() draining and the batch dropped before the next add(), which
// is what leaves the buffer uniquely owned and therefore reusable.  A version
// that carves a fresh region every batch reports reuses=0 here.
// ---------------------------------------------------------------------------
TEST_F(RebatchEncoderTest, arenaOffReusesBuffersInPlaceAcrossBatches) {
  auto inputType = ROW({"col0"}, {ARRAY(BIGINT())});
  auto colMeta = JaggedFeature().valueEncoding(DenseFeature().noMask()).build();
  auto metadata = EncodingMetadata().addColumn("col0", colMeta).build();

  struct StatsGuard {
    StatsGuard() {
      setRebatchBufferStatsEnabled(true);
    }
    ~StatsGuard() {
      setRebatchBufferStatsEnabled(false);
    }
  } statsGuard;
  logRebatchBufferStats(); // reset counters left over from earlier tests

  constexpr int kRounds = 20;
  RebatchEncoder encoder(4, std::move(metadata), inputType);
  for (int round = 0; round < kRounds; ++round) {
    auto flat = makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6, 7, 8});
    auto arr = makeArrayVector({0, 2, 4, 6}, flat);
    encoder.add(makeRowVector({"col0"}, {arr}));
    while (auto batch = encoder.takeNext()) {
      // Dropped here, before the next add() -- as a consumer would.
    }
  }

  // Two buffers per batch (values + offsets), one batch per round; only the
  // first round of each has to allocate.
  EXPECT_EQ(rebatchBufferEmitCount(), 2 * kRounds);
  EXPECT_EQ(rebatchBufferReuseCount(), 2 * (kRounds - 1));
}

// A buffer's first batch is sized from its first write, scaled to the batch by
// the batch's rows so far: here 4095 empty rows and then one row of 1000
// values, so 1000 values per 4096 rows, not 1000 per row.
TEST_F(RebatchEncoderTest, firstWriteAfterEmptyRowsSizesFromTheBatchsRows) {
  auto inputType = ROW({"col0"}, {ARRAY(BIGINT())});
  auto colMeta = JaggedFeature().valueEncoding(DenseFeature().noMask()).build();
  RebatchEncoder encoder(
      4096, EncodingMetadata().addColumn("col0", colMeta).build(), inputType);

  const std::vector<std::vector<int64_t>> emptyRows(4095);
  const std::vector<int64_t> denseRow(1000, 7);
  EXPECT_EQ(
      encoder.add(
          makeRowVector({"col0"}, {makeArrayVector<int64_t>(emptyRows)})),
      0);
  EXPECT_EQ(
      encoder.add(
          makeRowVector({"col0"}, {makeArrayVector<int64_t>({denseRow})})),
      1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto& jagged = as<const JaggedTensor>(batch->tensors[0].get());
  const auto& values = as<const DenseTensor>(jagged->values().get())->tensor();
  EXPECT_EQ(values.numel(), 1000);
  // 1000 values and the 10% headroom, rather than 4096 rows of 1000.
  EXPECT_EQ(values.storage().nbytes(), 1100 * sizeof(int64_t));
}

TEST_F(RebatchEncoderTest, columnsFollowInputSchemaOrder) {
  // Metadata iterates alphabetically ("a" before "z"); the batch follows the
  // input schema and skips the column without metadata.
  auto inputType = ROW({"z", "unencoded", "a"}, {INTEGER(), DOUBLE(), REAL()});
  RebatchEncoder encoder(2, twoDenseMetadata("z", "a"), inputType);

  auto input = makeRowVector(
      {"z", "unencoded", "a"},
      {
          makeFlatVector<int32_t>({1, 2}),
          makeFlatVector<double>({0.5, 1.5}),
          makeFlatVector<float>({1.1f, 2.2f}),
      });
  EXPECT_EQ(encoder.add(input), 1);

  auto batch = encoder.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 2);
  EXPECT_EQ(
      a11::as<const DenseMaskedTensor>(batch->tensors[0].get())
          ->tensor()
          .dtype(),
      at::kInt);
  EXPECT_EQ(
      a11::as<const DenseMaskedTensor>(batch->tensors[1].get())
          ->tensor()
          .dtype(),
      at::kFloat);
}

TEST_F(RebatchEncoderTest, metadataColumnMissingFromSchemaThrows) {
  EXPECT_THROW(
      RebatchEncoder(2, twoDenseMetadata("a", "b"), ROW({"a"}, {INTEGER()})),
      Error);
}

TEST_F(RebatchEncoderTest, batchModeEncodesEachInputAsOneBatch) {
  // The column without metadata is skipped; the rest match encode().
  const auto metadata = mixedMetadata("dense_col", "jagged_col");
  const auto inputType =
      ROW({"dense_col", "unencoded", "jagged_col"},
          {INTEGER(), DOUBLE(), ARRAY(BIGINT())});
  TensorEncoder encoder(share(metadata), inputType);

  const std::vector<RowVectorPtr> inputs = {
      makeRowVector(
          {"dense_col", "unencoded", "jagged_col"},
          {
              makeFlatVector<int32_t>({1, 2, 3}),
              makeFlatVector<double>({0.5, 1.5, 2.5}),
              makeArrayVector<int64_t>({{1, 2}, {}, {3}}),
          }),
      makeRowVector(
          {"dense_col", "unencoded", "jagged_col"},
          {
              makeNullableFlatVector<int32_t>({std::nullopt, 5}),
              makeFlatVector<double>({3.5, 4.5}),
              makeArrayVector<int64_t>({{4}, {5, 6, 7}}),
          }),
  };
  for (const auto& input : inputs) {
    EXPECT_EQ(encoder.add(input), 1);
    EXPECT_EQ(encoder.bufferedRows(), 0);

    auto batch = encoder.next();
    ASSERT_TRUE(batch.has_value());
    ASSERT_EQ(batch->tensors.size(), 2);
    EXPECT_TRUE(tensorEquals(
        batch->tensors[0],
        encode(input->childAt(0), &metadata.columns()->at("dense_col"))));
    EXPECT_TRUE(tensorEquals(
        batch->tensors[1],
        encode(input->childAt(2), &metadata.columns()->at("jagged_col"))));
    EXPECT_FALSE(encoder.next().has_value());
  }
  EXPECT_FALSE(encoder.flush().has_value());
}

TEST_F(RebatchEncoderTest, batchModeEmptyInputEmitsEmptyBatch) {
  const auto metadata = denseMetadata("col0");
  const auto inputType = ROW({"col0"}, {INTEGER()});
  TensorEncoder encoder(share(metadata), inputType);

  const auto input = makeRowVector(
      {"col0"}, {makeFlatVector<int32_t>(std::vector<int32_t>{})});
  EXPECT_EQ(encoder.add(input), 1);

  auto batch = encoder.next();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 1);
  EXPECT_EQ(batch->tensors[0]->batchSize(), 0);
  EXPECT_TRUE(tensorEquals(
      batch->tensors[0],
      encode(input->childAt(0), &metadata.columns()->at("col0"))));
}

// Serves each acquire() from a fresh heap arena of exactly the requested size
// and keeps the last one, so a test can check what was asked for and served.
class HeapArenaPool : public ArenaPool {
 public:
  class Arena : public BufferArena {
   public:
    explicit Arena(int64_t capacity)
        : storage_{std::make_unique<char[]>(capacity + kArenaAlignment)},
          base_{alignUp(storage_.get())},
          capacity_{capacity} {}

    void reset(int64_t /*requiredBytes*/) override {}

    char* allocate(int64_t bytes, int64_t align, bool zero) override {
      const int64_t offset = (used_ + align - 1) / align * align;
      if (offset + bytes > capacity_) {
        ++spills_;
        return nullptr;
      }
      used_ = offset + bytes;
      if (zero) {
        std::memset(base_ + offset, 0, bytes);
      }
      return base_ + offset;
    }

    int64_t capacity() const override {
      return capacity_;
    }

    void recordSpill(int64_t /*spilledBytes*/) override {
      ++spills_;
    }

    bool contains(const void* ptr) const {
      const auto* byte = static_cast<const char*>(ptr);
      return byte >= base_ && byte < base_ + capacity_;
    }

    int64_t used() const {
      return used_;
    }

    int64_t spills() const {
      return spills_;
    }

   private:
    static char* alignUp(char* ptr) {
      const auto address = reinterpret_cast<uintptr_t>(ptr);
      return ptr +
          (kArenaAlignment - address % kArenaAlignment) % kArenaAlignment;
    }

    std::unique_ptr<char[]> storage_;
    char* base_;
    int64_t capacity_;
    int64_t used_{0};
    int64_t spills_{0};
  };

  std::shared_ptr<BufferArena> acquire(int64_t requiredBytes) override {
    last_ = std::make_shared<Arena>(requiredBytes);
    return last_;
  }

  ArenaPoolStats getStats() const override {
    return {};
  }

  const Arena* last() const {
    return last_.get();
  }

  // References to the last arena outside this pool.
  long lastOutsideRefs() const {
    return last_.use_count() - 1;
  }

 private:
  std::shared_ptr<Arena> last_;
};

TEST_F(RebatchEncoderTest, discardedBatchReleasesItsArena) {
  // Direct-to-SHM frees an unclaimed segment only when its arena dies, and
  // acquire() blocks until one is free, so nothing outside the batch may keep
  // its arena alive.
  const auto metadata =
      EncodingMetadata()
          .addColumn("primitive", DenseFeature().combinedOutput().build())
          .addColumn(
              "map",
              DenseFeature().combinedOutput().featureIds({10, 20}).build())
          // Deduplicated, so it is encoded as fragments when streaming.
          .addColumn(
              "dedup",
              JaggedFeature()
                  .dictOutput()
                  .featureIds({10})
                  .deduplicateFeatureIds({10})
                  .valueEncoding(DenseFeature().noMask())
                  .build())
          .build();
  const auto inputType =
      ROW({"primitive", "map", "dedup"},
          {INTEGER(), MAP(BIGINT(), REAL()), MAP(BIGINT(), ARRAY(BIGINT()))});
  const auto input = makeRowVector(
      {"primitive", "map", "dedup"},
      {makeFlatVector<int32_t>({1, 2, 3}),
       makeMapVector<int64_t, float>({{{10, 1.0f}}, {}, {{20, 3.0f}}}),
       makeMapVector(
           {0, 1, 2},
           makeFlatVector<int64_t>({10, 10, 10}),
           makeArrayVector<int64_t>({{1}, {2, 3}, {}}))});

  for (const std::optional<int64_t> batchSize :
       {std::optional<int64_t>{8}, std::optional<int64_t>{}}) {
    SCOPED_TRACE(batchSize.has_value() ? "streaming" : "batch");
    HeapArenaPool pool;
    TensorEncoder encoder(
        share(metadata),
        inputType,
        {.batchSize = batchSize, .arenaPool = &pool});
    encoder.add(input);
    auto batch = batchSize.has_value() ? encoder.flush() : encoder.next();
    ASSERT_TRUE(batch.has_value());
    ASSERT_NE(pool.last(), nullptr);
    batch.reset();
    EXPECT_EQ(pool.lastOutsideRefs(), 0);
  }
}

TEST_F(RebatchEncoderTest, batchModeAllocatesDenseColumnsFromArena) {
  // Batch mode encodes the dense columns through column encoders, which take
  // their buffers from the batch's arena, and the jagged one through
  // encodeColumn(), which allocates standalone.
  const auto metadata =
      EncodingMetadata()
          .addColumn("primitive", DenseFeature().combinedOutput().build())
          .addColumn(
              "map",
              DenseFeature().combinedOutput().featureIds({10, 20}).build())
          .addColumn(
              "jagged",
              JaggedFeature()
                  .dictOutput()
                  .valueEncoding(DenseFeature().skipNulls())
                  .build())
          .build();
  const auto inputType =
      ROW({"primitive", "map", "jagged"},
          {INTEGER(), MAP(BIGINT(), REAL()), ARRAY(BIGINT())});
  const auto input = makeRowVector(
      {"primitive", "map", "jagged"},
      {makeNullableFlatVector<int32_t>({1, std::nullopt, 3}),
       makeMapVector<int64_t, float>(
           {{{10, 1.0f}, {20, 2.0f}}, {}, {{20, 3.0f}}}),
       makeArrayVector<int64_t>({{1, 2}, {}, {3}})});

  HeapArenaPool pool;
  TensorEncoder encoder(share(metadata), inputType, {.arenaPool = &pool});
  ASSERT_EQ(encoder.add(input), 1);
  auto batch = encoder.next();
  ASSERT_TRUE(batch.has_value());

  // The arena was sized exactly for the dense columns, up to the alignment of
  // the last region, and handed to the batch.
  const auto* arena = pool.last();
  ASSERT_NE(arena, nullptr);
  EXPECT_EQ(batch->arena.get(), arena);
  EXPECT_EQ(
      (arena->used() + kArenaAlignment - 1) / kArenaAlignment * kArenaAlignment,
      arena->capacity());
  EXPECT_EQ(arena->spills(), 0);

  for (const std::string name : {"primitive", "map"}) {
    SCOPED_TRACE(name);
    const auto& tensor = batch->tensors[inputType->getChildIdx(name)];
    const auto* masked = as<const DenseMaskedTensor>(tensor.get());
    EXPECT_TRUE(arena->contains(masked->tensor().data_ptr()));
    EXPECT_TRUE(arena->contains(masked->mask().data_ptr()));
  }
  for (uint32_t i = 0; i < inputType->size(); ++i) {
    SCOPED_TRACE(inputType->nameOf(i));
    EXPECT_TRUE(tensorEquals(
        batch->tensors[i],
        encode(
            input->childAt(i), &metadata.columns()->at(inputType->nameOf(i)))));
  }
}

TEST_F(RebatchEncoderTest, denseEmbeddingNextToArenaColumnsMatchesEncode) {
  // Production's direct-to-SHM path streams with an arena pool. Dense EMBEDDING
  // allocates its own buffers, since its width is unknown when the arena is
  // sized, next to a column that takes its buffers from the arena; every batch
  // must still match encode(), in both modes.
  const auto metadata =
      EncodingMetadata()
          .addColumn("primitive", DenseFeature().combinedOutput().build())
          .addColumn(
              "embedding",
              DenseFeature().embedding().listOutput().featureIds({10}).build())
          .build();
  const auto inputType = ROW(
      {"primitive", "embedding"}, {INTEGER(), ROW({"10"}, {ARRAY(REAL())})});
  const auto input = makeRowVector(
      {"primitive", "embedding"},
      {makeNullableFlatVector<int32_t>({1, std::nullopt, 3}),
       makeRowVector(
           {"10"},
           {makeArrayVector<float>(
               {{1.0f, 2.0f}, {3.0f}, {4.0f, 5.0f, 6.0f}})})});

  for (const std::optional<int64_t> batchSize :
       {std::optional<int64_t>{}, std::optional<int64_t>{2}}) {
    SCOPED_TRACE(batchSize.has_value() ? "streaming" : "batch");

    // Encode, collecting every batch.
    HeapArenaPool pool;
    TensorEncoder encoder(
        share(metadata),
        inputType,
        {.batchSize = batchSize, .arenaPool = &pool});
    std::vector<EncodedBatch> batches;
    encoder.add(input);
    while (auto batch = encoder.next()) {
      batches.push_back(std::move(*batch));
    }
    if (auto batch = encoder.flush()) {
      batches.push_back(std::move(*batch));
    }

    // Each batch matches encode() of its rows, and the primitive column lives
    // in the batch's arena.
    vector_size_t offset = 0;
    for (const auto& batch : batches) {
      const auto rows =
          static_cast<vector_size_t>(batch.tensors[0]->batchSize());
      const auto* arena =
          static_cast<const HeapArenaPool::Arena*>(batch.arena.get());
      ASSERT_NE(arena, nullptr);
      const auto* primitive =
          as<const DenseMaskedTensor>(batch.tensors[0].get());
      EXPECT_TRUE(arena->contains(primitive->tensor().data_ptr()));
      for (uint32_t i = 0; i < inputType->size(); ++i) {
        SCOPED_TRACE(inputType->nameOf(i));
        EXPECT_TRUE(tensorEquals(
            batch.tensors[i],
            encode(
                input->childAt(i),
                &metadata.columns()->at(inputType->nameOf(i)),
                offset,
                rows)))
            << "rows " << offset << "+" << rows;
      }
      offset += rows;
    }
    EXPECT_EQ(offset, input->size());
  }
}

TEST_F(RebatchEncoderTest, keyedJaggedColumnAllocatesFromArena) {
  // A streamed KeyedJaggedTensor is what the batch emits, so it takes its
  // lengths and values from the batch's arena, while its key streams, which
  // only stage earlier slices, take none. Three batches of two rows: one
  // completed by the next input, one from a single slice, and one flushed.
  auto meta = JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(DenseFeature().skipNulls())
                  .build();
  auto metadata = EncodingMetadata().addColumn("kjt", meta).build();
  auto column = makeRowVector(
      {"a", "b"},
      {makeArrayVector<int64_t>({{1}, {3}, {5}, {7}, {9}}),
       makeArrayVector<int64_t>({{2}, {4}, {6}, {8}, {10}})});
  const auto inputType = ROW({"kjt"}, {column->type()});

  // Encode one row, then four, collecting every batch.
  HeapArenaPool pool;
  TensorEncoder encoder(
      share(metadata), inputType, {.batchSize = 2, .arenaPool = &pool});
  std::vector<EncodedBatch> batches;
  for (const auto& [offset, rows] :
       {std::pair<vector_size_t, vector_size_t>{0, 1}, {1, 4}}) {
    encoder.add(makeRowVector(
        {"kjt"},
        {std::dynamic_pointer_cast<RowVector>(column->slice(offset, rows))}));
    while (auto batch = encoder.next()) {
      batches.push_back(std::move(*batch));
    }
  }
  if (auto batch = encoder.flush()) {
    batches.push_back(std::move(*batch));
  }
  ASSERT_EQ(batches.size(), 3);

  // Each batch matches encode() of its rows, with its lengths in its arena.
  // The values are too once a batch has sized them, and then nothing spills.
  vector_size_t offset = 0;
  for (size_t i = 0; i < batches.size(); ++i) {
    SCOPED_TRACE(fmt::format("batch {}", i));
    const auto& tensor = batches[i].tensors[0];
    const auto rows = static_cast<vector_size_t>(tensor->batchSize());
    EXPECT_TRUE(tensorEquals(tensor, encode(column, &meta, offset, rows)))
        << tensorDiff(encode(column, &meta, offset, rows), tensor);
    offset += rows;

    const auto* arena =
        static_cast<const HeapArenaPool::Arena*>(batches[i].arena.get());
    ASSERT_NE(arena, nullptr);
    const auto* kjt = as<const KeyedJaggedTensor>(tensor.get());
    EXPECT_TRUE(arena->contains(kjt->lengths().data_ptr()));
    if (i > 0) {
      EXPECT_TRUE(arena->contains(
          as<const DenseTensor>(kjt->values().get())->tensor().data_ptr()));
      EXPECT_EQ(arena->spills(), 0);
    }
  }
  EXPECT_EQ(offset, column->size());
}

TEST_F(RebatchEncoderTest, singleOutputOnRowAndMapMatchesEncode) {
  // encode() accepts SINGLE output on a ROW or MAP column with exactly one
  // feature, so both modes must too.
  const auto metadata =
      EncodingMetadata()
          .addColumn("row", DenseFeature().singleOutput().build())
          .addColumn(
              "map", DenseFeature().singleOutput().featureIds({10}).build())
          .build();
  const auto inputType =
      ROW({"row", "map"}, {ROW({"10"}, {REAL()}), MAP(BIGINT(), REAL())});
  const auto input = makeRowVector(
      {"row", "map"},
      {makeRowVector(
           {"10"},
           {makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f, 4.0f})}),
       makeMapVector<int64_t, float>(
           {{{10, 1.0f}}, {}, {{10, 3.0f}, {20, 9.0f}}, {{10, 4.0f}}})});

  for (const std::optional<int64_t> batchSize :
       {std::optional<int64_t>{}, std::optional<int64_t>{2}}) {
    SCOPED_TRACE(batchSize.has_value() ? "streaming" : "batch");
    TensorEncoder encoder(share(metadata), inputType, {.batchSize = batchSize});
    encoder.add(input);
    vector_size_t offset = 0;
    while (auto batch = encoder.next()) {
      const auto rows =
          static_cast<vector_size_t>(batch->tensors[0]->batchSize());
      for (uint32_t i = 0; i < inputType->size(); ++i) {
        SCOPED_TRACE(inputType->nameOf(i));
        EXPECT_TRUE(tensorEquals(
            batch->tensors[i],
            encode(
                input->childAt(i),
                &metadata.columns()->at(inputType->nameOf(i)),
                offset,
                rows)));
      }
      offset += rows;
    }
    EXPECT_EQ(offset, input->size());
  }
}

TEST_F(RebatchEncoderTest, singleOutputWithTwoFeaturesThrows) {
  // SINGLE means exactly one feature, in both modes as in encode().
  const auto metadata =
      EncodingMetadata()
          .addColumn("row", DenseFeature().singleOutput().build())
          .build();
  const auto inputType = ROW({"row"}, {ROW({"10", "20"}, {REAL(), REAL()})});
  const auto input = makeRowVector(
      {"row"},
      {makeRowVector(
          {"10", "20"},
          {makeFlatVector<float>({1.0f, 2.0f}),
           makeFlatVector<float>({3.0f, 4.0f})})});

  EXPECT_THROW(
      encode(input->childAt(0), &metadata.columns()->at("row")), a11::Error);
  for (const std::optional<int64_t> batchSize :
       {std::optional<int64_t>{}, std::optional<int64_t>{2}}) {
    SCOPED_TRACE(batchSize.has_value() ? "streaming" : "batch");
    EXPECT_THROW(
        TensorEncoder(share(metadata), inputType, {.batchSize = batchSize}),
        a11::Error);
  }
}

TEST_F(RebatchEncoderTest, streamingModeMatchesRebatchEncoder) {
  const auto metadata = mixedMetadata("dense_col", "jagged_col");
  const auto inputType =
      ROW({"dense_col", "jagged_col"}, {INTEGER(), ARRAY(BIGINT())});
  TensorEncoder encoder(share(metadata), inputType, {.batchSize = 2});
  RebatchEncoder expected(2, metadata, inputType);

  const auto input = makeRowVector(
      {"dense_col", "jagged_col"},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeArrayVector<int64_t>({{1, 2}, {}, {3}}),
      });
  EXPECT_EQ(encoder.add(input), expected.add(input));
  EXPECT_EQ(encoder.bufferedRows(), 1);

  const auto expectSameBatch = [](const std::optional<EncodedBatch>& actual,
                                  const std::optional<EncodedBatch>& want) {
    ASSERT_TRUE(actual.has_value());
    ASSERT_TRUE(want.has_value());
    ASSERT_EQ(actual->tensors.size(), want->tensors.size());
    for (size_t i = 0; i < want->tensors.size(); ++i) {
      EXPECT_TRUE(tensorEquals(actual->tensors[i], want->tensors[i]));
    }
  };
  expectSameBatch(encoder.next(), expected.takeNext());
  expectSameBatch(encoder.flush(), expected.flush());
}

TEST_F(RebatchEncoderTest, addCountsBatchesNotTakenYet) {
  const auto metadata = denseMetadata("col0");
  const auto inputType = ROW({"col0"}, {INTEGER()});
  const auto input = makeRowVector({"col0"}, {makeFlatVector<int32_t>({1, 2})});

  // Both modes emit one batch per add() for this input.
  for (const std::optional<int64_t> batchSize :
       {std::optional<int64_t>{}, std::optional<int64_t>{2}}) {
    SCOPED_TRACE(batchSize.has_value() ? "streaming" : "batch");
    TensorEncoder encoder(share(metadata), inputType, {.batchSize = batchSize});
    EXPECT_EQ(encoder.add(input), 1);
    EXPECT_EQ(encoder.add(input), 2);
    EXPECT_TRUE(encoder.next().has_value());
    EXPECT_EQ(encoder.batchesReady(), 1);
    EXPECT_EQ(encoder.add(input), 2);
    EXPECT_EQ(encoder.batchesReady(), 2);
  }
}

TEST_F(RebatchEncoderTest, sharedMetadataOutlivesCaller) {
  const auto expected = denseMetadata("col0");
  const auto inputType = ROW({"col0"}, {INTEGER()});
  const auto input = makeRowVector({"col0"}, {makeFlatVector<int32_t>({1, 2})});

  for (const std::optional<int64_t> batchSize :
       {std::optional<int64_t>{}, std::optional<int64_t>{2}}) {
    SCOPED_TRACE(batchSize.has_value() ? "streaming" : "batch");
    auto metadata = std::make_shared<const TensorEncodingMetadata>(expected);
    TensorEncoder encoder(metadata, inputType, {.batchSize = batchSize});
    // Shared rather than copied, then released by the caller.
    EXPECT_GT(metadata.use_count(), 1);
    metadata.reset();

    EXPECT_EQ(encoder.add(input), 1);
    auto batch = encoder.next();
    ASSERT_TRUE(batch.has_value());
    EXPECT_TRUE(tensorEquals(
        batch->tensors[0],
        encode(input->childAt(0), &expected.columns()->at("col0"))));
  }
}

TEST_F(RebatchEncoderTest, jaggedWeightedStringMapAndEmptyProjection) {
  auto makeSlice = [&](const std::vector<std::string>& keys,
                       const std::vector<float>& weights) {
    auto inner = makeMapVector(
        {0, 1, 2},
        makeFlatVector<std::string>(keys),
        makeFlatVector<float>(weights));
    auto outer =
        makeMapVector({0, 2}, makeFlatVector<int32_t>({1, 2, 1}), inner);
    return makeRowVector({"col0"}, {outer});
  };
  const auto slice1 = makeSlice({"a", "b", "c"}, {1.0f, 2.0f, 3.0f});
  const auto slice2 = makeSlice({"d", "e", "f"}, {4.0f, 5.0f, 6.0f});
  const auto inputType =
      std::dynamic_pointer_cast<const velox::RowType>(slice1->type());

  auto combined = velox::BaseVector::create(inputType, 4, pool());
  combined->copy(slice1.get(), 0, 0, 2);
  combined->copy(slice2.get(), 2, 0, 2);
  const auto combinedRow =
      std::dynamic_pointer_cast<velox::RowVector>(combined);

  for (auto repr : {BoundaryRepr::OFFSETS, BoundaryRepr::LENGTHS}) {
    for (const auto& ids : std::vector<std::vector<int64_t>>{{1, 2, 99}, {}}) {
      auto metadata = EncodingMetadata()
                          .addColumn(
                              "col0",
                              JaggedFeature()
                                  .dictOutput()
                                  .boundaryRepr(repr)
                                  .featureIds(ids)
                                  .valueEncoding(WeightedStringFeature())
                                  .build())
                          .build();
      RebatchEncoder encoder(3, metadata, inputType);
      encoder.add(slice1);
      encoder.add(slice2);

      auto batch0 = encoder.takeNext();
      ASSERT_TRUE(batch0.has_value());
      EXPECT_EQ(batch0->tensors[0]->batchSize(), 3);
      EXPECT_TRUE(tensorEquals(
          batch0->tensors[0],
          encode(
              combinedRow->childAt(0), &metadata.columns()->at("col0"), 0, 3)));

      auto batch1 = encoder.flush();
      ASSERT_TRUE(batch1.has_value());
      EXPECT_EQ(batch1->tensors[0]->batchSize(), 1);
      EXPECT_TRUE(tensorEquals(
          batch1->tensors[0],
          encode(
              combinedRow->childAt(0), &metadata.columns()->at("col0"), 3, 1)));
    }
  }
}

TEST_F(RebatchEncoderTest, jaggedWeightedStringRow) {
  auto makeSlice = [&](const std::vector<std::string>& keys,
                       const std::vector<float>& weights) {
    auto child = makeMapVector(
        {0, 1},
        makeFlatVector<std::string>(keys),
        makeFlatVector<float>(weights));
    return makeRowVector({"col0"}, {makeRowVector({"10"}, {child})});
  };
  const auto slice1 = makeSlice({"x", "y"}, {1.0f, 2.0f});
  const auto slice2 = makeSlice({"z", "w"}, {3.0f, 4.0f});
  const auto inputType =
      std::dynamic_pointer_cast<const velox::RowType>(slice1->type());

  auto combined = velox::BaseVector::create(inputType, 4, pool());
  combined->copy(slice1.get(), 0, 0, 2);
  combined->copy(slice2.get(), 2, 0, 2);
  const auto combinedRow =
      std::dynamic_pointer_cast<velox::RowVector>(combined);

  auto metadata = EncodingMetadata()
                      .addColumn(
                          "col0",
                          JaggedFeature()
                              .dictOutput()
                              .featureIds({10, 99})
                              .valueEncoding(WeightedStringFeature())
                              .build())
                      .build();
  RebatchEncoder encoder(3, metadata, inputType);
  encoder.add(slice1);
  encoder.add(slice2);

  auto batch0 = encoder.takeNext();
  ASSERT_TRUE(batch0.has_value());
  EXPECT_TRUE(tensorEquals(
      batch0->tensors[0],
      encode(combinedRow->childAt(0), &metadata.columns()->at("col0"), 0, 3)));

  auto batch1 = encoder.flush();
  ASSERT_TRUE(batch1.has_value());
  EXPECT_TRUE(tensorEquals(
      batch1->tensors[0],
      encode(combinedRow->childAt(0), &metadata.columns()->at("col0"), 3, 1)));
}

} // namespace facebook::a11::encoder
