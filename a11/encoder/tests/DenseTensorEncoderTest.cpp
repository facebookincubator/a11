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

#include <string_view>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/ListTensor.h"
#include "a11/encoder/DenseEncoder.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11::encoder {

class DenseTensorEncoderTest : public ::testing::Test,
                               public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    // Poison fresh CPU allocations so a kernel that fails to write an
    // output position is caught here rather than reading a stale zero.
    test::installPoisoningAllocator();
    velox::memory::MemoryManager::testingSetInstance({});
  }
};

TEST_F(DenseTensorEncoderTest, encodePrimitiveInteger) {
  auto vector = makeFlatVector<int32_t>({1, 2, 3, 4, 5});
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kInt);
  // Shape: [5].
  EXPECT_EQ(dense->tensor().dim(), 1);
  EXPECT_EQ(dense->tensor().size(0), 5);
  EXPECT_EQ(dense->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(dense->tensor()[4].item<int32_t>(), 5);
}

TEST_F(DenseTensorEncoderTest, encodePrimitiveBigint) {
  auto vector = makeFlatVector<int64_t>({10, 20, 30});
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kLong);
  EXPECT_EQ(dense->tensor().dim(), 1);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor()[0].item<int64_t>(), 10);
  EXPECT_EQ(dense->tensor()[2].item<int64_t>(), 30);
}

TEST_F(DenseTensorEncoderTest, encodePrimitiveReal) {
  auto vector = makeFlatVector<float>({1.5f, 2.5f, 3.5f});
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kFloat);
  EXPECT_EQ(dense->tensor().dim(), 1);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_FLOAT_EQ(dense->tensor()[0].item<float>(), 1.5f);
  EXPECT_FLOAT_EQ(dense->tensor()[2].item<float>(), 3.5f);
}

TEST_F(DenseTensorEncoderTest, encodePrimitiveDouble) {
  auto vector = makeFlatVector<double>({1.1, 2.2});
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kDouble);
  EXPECT_EQ(dense->tensor().dim(), 1);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_DOUBLE_EQ(dense->tensor()[0].item<double>(), 1.1);
  EXPECT_DOUBLE_EQ(dense->tensor()[1].item<double>(), 2.2);
}

TEST_F(DenseTensorEncoderTest, encodePrimitiveTinyint) {
  auto vector = makeFlatVector<int8_t>({1, -1, 127});
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kChar);
  EXPECT_EQ(dense->tensor().dim(), 1);
  EXPECT_EQ(dense->tensor().size(0), 3);
}

TEST_F(DenseTensorEncoderTest, encodePrimitiveSmallint) {
  auto vector = makeFlatVector<int16_t>({100, 200, 300});
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kShort);
  EXPECT_EQ(dense->tensor().dim(), 1);
  EXPECT_EQ(dense->tensor().size(0), 3);
}

TEST_F(DenseTensorEncoderTest, encodePrimitiveBoolean) {
  auto vector = makeFlatVector<bool>({true, false, true});
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kBool);
  EXPECT_EQ(dense->tensor().dim(), 1);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_TRUE(dense->tensor()[0].item<bool>());
  EXPECT_FALSE(dense->tensor()[1].item<bool>());
  EXPECT_TRUE(dense->tensor()[2].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodePrimitiveBooleanWithNulls) {
  auto vector =
      makeNullableFlatVector<bool>({true, std::nullopt, false, std::nullopt});
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kBool);
  EXPECT_EQ(dense->tensor().dim(), 1);
  EXPECT_EQ(dense->tensor().size(0), 4);
  EXPECT_TRUE(dense->tensor()[0].item<bool>());
  // Null positions should be false (zero).
  EXPECT_FALSE(dense->tensor()[1].item<bool>());
  EXPECT_FALSE(dense->tensor()[2].item<bool>());
  EXPECT_FALSE(dense->tensor()[3].item<bool>());
  // Mask: true, false, true, false.
  EXPECT_TRUE(dense->mask()[0].item<bool>());
  EXPECT_FALSE(dense->mask()[1].item<bool>());
  EXPECT_TRUE(dense->mask()[2].item<bool>());
  EXPECT_FALSE(dense->mask()[3].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodePrimitiveDictionaryOutOfRangeNullIndex) {
  // A real DictionaryVector can carry an out-of-range index at a null row:
  // Velox leaves index values at null positions undefined, and buffer reuse or
  // partial fills can leave stale/uninitialized indices there. The dense gather
  // copies every row and relies on the null mask to discard null-row values, so
  // the out-of-range index must never be dereferenced. Regression test for the
  // read-behind-null heap-buffer-overflow in flattenDecodedVectorInto.
  auto base = makeFlatVector<double>({1.1, 2.2, 3.3, 4.4});
  // Row 2 is null and its index (999) points far past the 4-element base.
  auto indices = makeIndices({0, 1, 999, 3});
  auto nulls = makeNulls({false, false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 4, base);

  auto result = encode(dict);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kDouble);
  EXPECT_EQ(dense->tensor().size(0), 4);
  // Non-null rows decode their real values.
  EXPECT_DOUBLE_EQ(dense->tensor()[0].item<double>(), 1.1);
  EXPECT_DOUBLE_EQ(dense->tensor()[1].item<double>(), 2.2);
  EXPECT_DOUBLE_EQ(dense->tensor()[3].item<double>(), 4.4);
  // The null row is zeroed and masked; its out-of-range index is never read.
  EXPECT_DOUBLE_EQ(dense->tensor()[2].item<double>(), 0.0);
  EXPECT_TRUE(dense->mask()[0].item<bool>());
  EXPECT_TRUE(dense->mask()[1].item<bool>());
  EXPECT_FALSE(dense->mask()[2].item<bool>());
  EXPECT_TRUE(dense->mask()[3].item<bool>());
}

TEST_F(
    DenseTensorEncoderTest,
    encodePrimitiveBooleanDictionaryOutOfRangeNullIndex) {
  // Same hazard for the bit-unpacking (bool) branch of the dense gather.
  auto base = makeFlatVector<bool>({true, false, true});
  // Row 1 is null and its index (777) is out of range.
  auto indices = makeIndices({0, 777, 2});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, base);

  auto result = encode(dict);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kBool);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_TRUE(dense->tensor()[0].item<bool>());
  EXPECT_TRUE(dense->tensor()[2].item<bool>());
  // The null row is false (zeroed) and masked; its index is never read.
  EXPECT_FALSE(dense->tensor()[1].item<bool>());
  EXPECT_TRUE(dense->mask()[0].item<bool>());
  EXPECT_FALSE(dense->mask()[1].item<bool>());
  EXPECT_TRUE(dense->mask()[2].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeDictionaryNullBufferNoNulls) {
  // Verify the conditional codepath for when a null buffer can be present while
  // no row is actually null.
  auto encodeAllNonNullDict =
      [&](const velox::VectorPtr& base,
          const std::vector<velox::vector_size_t>& indices) {
        auto indicesBuffer = makeIndices(indices);
        auto nulls = makeNulls(std::vector<bool>(base->size(), false));
        auto dict = velox::BaseVector::wrapInDictionary(
            nulls, indicesBuffer, base->size(), base);
        auto result = encode(dict);
        const auto* dense = as<const DenseMaskedTensor>(result.get());
        EXPECT_EQ(dense->tensor().size(0), static_cast<int64_t>(base->size()));
        // No row is null, so the mask is all-true.
        for (int64_t i = 0; i < dense->tensor().size(0); ++i) {
          EXPECT_TRUE(dense->mask()[i].item<bool>());
        }
        return result;
      };

  // Width-based value gather (double).
  {
    auto result = encodeAllNonNullDict(
        makeFlatVector<double>({1.1, 2.2, 3.3, 4.4}), {3, 0, 2, 1});
    const auto& tensor = as<const DenseMaskedTensor>(result.get())->tensor();
    EXPECT_EQ(tensor.dtype(), at::kDouble);
    EXPECT_DOUBLE_EQ(tensor[0].item<double>(), 4.4);
    EXPECT_DOUBLE_EQ(tensor[1].item<double>(), 1.1);
    EXPECT_DOUBLE_EQ(tensor[2].item<double>(), 3.3);
    EXPECT_DOUBLE_EQ(tensor[3].item<double>(), 2.2);
  }

  // Bit-unpacking (bool) branch.
  {
    auto result = encodeAllNonNullDict(
        makeFlatVector<bool>({true, false, true}), {2, 0, 1});
    const auto& tensor = as<const DenseMaskedTensor>(result.get())->tensor();
    EXPECT_EQ(tensor.dtype(), at::kBool);
    EXPECT_TRUE(tensor[0].item<bool>()); // base[2] = true
    EXPECT_TRUE(tensor[1].item<bool>()); // base[0] = true
    EXPECT_FALSE(tensor[2].item<bool>()); // base[1] = false
  }
}

TEST_F(DenseTensorEncoderTest, encodeRowBoolean) {
  auto vector = makeRowVector({
      makeFlatVector<bool>({true, false, true}),
      makeFlatVector<bool>({false, true, false}),
  });
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kBool);
  // Shape: [3 rows, 2 columns].
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor().size(1), 2);
  EXPECT_TRUE(dense->tensor()[0][0].item<bool>());
  EXPECT_FALSE(dense->tensor()[0][1].item<bool>());
  EXPECT_FALSE(dense->tensor()[1][0].item<bool>());
  EXPECT_TRUE(dense->tensor()[1][1].item<bool>());
  EXPECT_TRUE(dense->tensor()[2][0].item<bool>());
  EXPECT_FALSE(dense->tensor()[2][1].item<bool>());
  // All mask entries should be true.
  auto expectedMask = at::ones({3, 2}, at::kBool);
  EXPECT_TRUE(dense->mask().equal(expectedMask));
}

TEST_F(DenseTensorEncoderTest, encodeRowBooleanWithNulls) {
  auto vector = makeRowVector({
      makeNullableFlatVector<bool>({true, std::nullopt, false}),
      makeNullableFlatVector<bool>({std::nullopt, true, true}),
  });
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kBool);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor().size(1), 2);
  EXPECT_TRUE(dense->tensor()[0][0].item<bool>());
  EXPECT_FALSE(dense->tensor()[0][1].item<bool>()); // null → false
  EXPECT_FALSE(dense->tensor()[1][0].item<bool>()); // null → false
  EXPECT_TRUE(dense->tensor()[1][1].item<bool>());
  EXPECT_FALSE(dense->tensor()[2][0].item<bool>());
  EXPECT_TRUE(dense->tensor()[2][1].item<bool>());
  // Mask: true where present, false where null.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_FALSE(dense->mask()[0][1].item<bool>());
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_TRUE(dense->mask()[1][1].item<bool>());
  EXPECT_TRUE(dense->mask()[2][0].item<bool>());
  EXPECT_TRUE(dense->mask()[2][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeRowBooleanColumnMajor) {
  auto vector = makeRowVector({
      makeFlatVector<bool>({true, false}),
      makeFlatVector<bool>({false, true}),
  });
  auto meta = DenseFeature().combinedOutput().columnMajor().build();
  auto result = encode(vector, &meta);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kBool);
  // Shape: [2 columns, 2 rows].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  const auto* denseShape = as<const DenseMaskedShape>(dense->shape().get());
  EXPECT_EQ(denseShape->batchDimension(), 1);
  // Column 0: {true, false}, Column 1: {false, true}.
  EXPECT_TRUE(dense->tensor()[0][0].item<bool>());
  EXPECT_FALSE(dense->tensor()[0][1].item<bool>());
  EXPECT_FALSE(dense->tensor()[1][0].item<bool>());
  EXPECT_TRUE(dense->tensor()[1][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeRowNoMetadata) {
  auto vector = makeRowVector({
      makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
      makeFlatVector<float>({4.0f, 5.0f, 6.0f}),
  });
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kFloat);
  // Shape: [3 rows, 2 columns].
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor().size(1), 2);
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2][1].item<float>(), 6.0f);
}

TEST_F(DenseTensorEncoderTest, encodeRowWithNulls) {
  auto vector = makeRowVector({
      makeNullableFlatVector<int32_t>({1, std::nullopt, 3}),
      makeNullableFlatVector<int32_t>({std::nullopt, 5, 6}),
  });
  auto result = encode(vector);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor()[0][0].item<int32_t>(), 1);
  // Null positions should be zero.
  EXPECT_EQ(dense->tensor()[1][0].item<int32_t>(), 0);
  EXPECT_EQ(dense->tensor()[0][1].item<int32_t>(), 0);
  EXPECT_EQ(dense->tensor()[2][1].item<int32_t>(), 6);
}

TEST_F(DenseTensorEncoderTest, encodeRowColumnMajor) {
  auto vector = makeRowVector({
      makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
      makeFlatVector<float>({4.0f, 5.0f, 6.0f}),
  });
  auto meta = DenseFeature().combinedOutput().columnMajor().build();
  auto result = encode(vector, &meta);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().dtype(), at::kFloat);
  // Shape: [2 columns, 3 rows].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  // batchDimension should be 1.
  const auto* denseShape = as<const DenseMaskedShape>(dense->shape().get());
  EXPECT_EQ(denseShape->batchDimension(), 1);
  // Column 0: {1, 2, 3}, Column 1: {4, 5, 6}.
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][2].item<float>(), 6.0f);
}

TEST_F(DenseTensorEncoderTest, encodeRowColumnMajorWithNulls) {
  auto vector = makeRowVector({
      makeNullableFlatVector<int32_t>({1, std::nullopt, 3}),
      makeNullableFlatVector<int32_t>({std::nullopt, 5, 6}),
  });
  auto meta = DenseFeature().combinedOutput().columnMajor().build();
  auto result = encode(vector, &meta);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  // Shape: [2 columns, 3 rows].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  // Column 0: {1, 0(null), 3}.
  EXPECT_EQ(dense->tensor()[0][0].item<int32_t>(), 1);
  EXPECT_EQ(dense->tensor()[0][1].item<int32_t>(), 0);
  EXPECT_EQ(dense->tensor()[0][2].item<int32_t>(), 3);
  // Column 1: {0(null), 5, 6}.
  EXPECT_EQ(dense->tensor()[1][0].item<int32_t>(), 0);
  EXPECT_EQ(dense->tensor()[1][1].item<int32_t>(), 5);
  EXPECT_EQ(dense->tensor()[1][2].item<int32_t>(), 6);
}

TEST_F(DenseTensorEncoderTest, encodeRowColumnMajorMatchesRowMajor) {
  auto vector = makeRowVector({
      makeFlatVector<double>({1.1, 2.2, 3.3}),
      makeFlatVector<double>({4.4, 5.5, 6.6}),
      makeFlatVector<double>({7.7, 8.8, 9.9}),
  });

  auto rowMajor = encode(vector);
  auto colMeta = DenseFeature().combinedOutput().columnMajor().build();
  auto colMajor = encode(vector, &colMeta);

  auto rowTensor = as<const DenseMaskedTensor>(rowMajor.get())->tensor();
  auto colTensor = as<const DenseMaskedTensor>(colMajor.get())->tensor();

  // Transposing column-major should equal row-major.
  EXPECT_TRUE(at::equal(colTensor.t(), rowTensor));
}

// Descriptor-shaped child names (illustrative, not real feature names). The
// dense encoder resolves these to ids through featureNameToId, exactly as the
// jagged paths do; the names are not integer-parseable, so without the map
// resolution fails.
constexpr std::string_view kDescWidget =
    "ENTITY_FEATURE ENTITY_TYPE(WIDGET) KEY(WIDGET_ID) "
    "TRAIT(EXAMPLE_WIDGET_EMBEDDING)";
constexpr std::string_view kDescGadget =
    "ENTITY_FEATURE ENTITY_TYPE(GADGET) KEY(GADGET_ID) TRAIT(EXAMPLE_TRAIT)";

TEST_F(DenseTensorEncoderTest, combinedDescriptorNamesResolveViaMap) {
  // COMBINED selects children by feature id, so it resolves each
  // descriptor-named child through featureNameToId instead of parsing the name
  // as an integer.
  auto vector = makeRowVector(
      {std::string(kDescWidget), std::string(kDescGadget)},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto meta = DenseFeature()
                  .combinedOutput()
                  .noMask()
                  .featureIds({7002, 7001})
                  .featureNameToId({{kDescWidget, 7001}, {kDescGadget, 7002}})
                  .build();
  auto result = encode(vector, &meta);

  const auto* dense = as<const DenseTensor>(result.get());
  ASSERT_NE(dense, nullptr);
  ASSERT_EQ(dense->tensor().size(1), 2);
  // featureIds drives the column order: column 0 = 7002, column 1 = 7001.
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 1.0f);
}

TEST_F(DenseTensorEncoderTest, combinedDescriptorNamesThrowWithoutMap) {
  // Same column without featureNameToId: the descriptor is not an integer
  // feature id, so resolution fails loudly rather than mis-keying the output.
  auto vector = makeRowVector(
      {std::string(kDescWidget), std::string(kDescGadget)},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto meta =
      DenseFeature().combinedOutput().noMask().featureIds({7001, 7002}).build();

  EXPECT_THROW(encode(vector, &meta), facebook::a11::Error);
}

TEST_F(DenseTensorEncoderTest, dictDescriptorNamesResolveViaMap) {
  // DICT resolves through resolveFeatureIds(), the second dense site that
  // consumes the descriptor map.
  auto row = makeRowVector(
      {std::string(kDescWidget), std::string(kDescGadget)},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeFlatVector<int32_t>({4, 5, 6}),
      });
  auto meta = DenseFeature()
                  .dictOutput()
                  .noMask()
                  .featureIds({7001, 7002})
                  .featureNameToId({{kDescWidget, 7001}, {kDescGadget, 7002}})
                  .build();
  auto result = encode(row, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);
  EXPECT_TRUE(
      as<const DenseTensor>(dict->get(7001).get())
          ->tensor()
          .equal(at::tensor({1, 2, 3}, at::kInt)));
  EXPECT_TRUE(
      as<const DenseTensor>(dict->get(7002).get())
          ->tensor()
          .equal(at::tensor({4, 5, 6}, at::kInt)));
}

TEST_F(DenseTensorEncoderTest, encodeRowWithFeatureIdsMatchingNames) {
  // ROW children named "10", "20", "30"; featureIds={10,30}.
  // Output [N,2] with only children "10" and "30". Child "20" excluded.
  auto vector = makeRowVector(
      {"10", "20", "30"},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
          makeFlatVector<float>({5.0f, 6.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({10, 30}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Column 0 = feature 10 (child "10"), Column 1 = feature 30 (child "30").
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 6.0f);
  // All entries present, mask all true.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_TRUE(dense->mask()[0][1].item<bool>());
  EXPECT_TRUE(dense->mask()[1][0].item<bool>());
  EXPECT_TRUE(dense->mask()[1][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeRowWithFeatureIdsReordered) {
  // ROW children named "20", "10"; featureIds={10,20}.
  // Output [N,2] where column 0 = child "10" (index 1),
  // column 1 = child "20" (index 0). Tests reordering.
  auto vector = makeRowVector(
      {"20", "10"},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Column 0 = feature 10 (child "10" at index 1): {3, 4}.
  // Column 1 = feature 20 (child "20" at index 0): {1, 2}.
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 2.0f);
}

TEST_F(DenseTensorEncoderTest, encodeRowWithFeatureIdsMissingChild) {
  // featureIds={10, 20, 99} but ROW only has children "10" and "20".
  // Feature 99 has no matching child — column should be all zeros with
  // mask=false.
  auto vector = makeRowVector(
      {"10", "20"},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({10, 20, 99}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  // Column 0 = feature 10: {1, 2}, Column 1 = feature 20: {3, 4}.
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 4.0f);
  // Column 2 = feature 99 (missing): {0, 0}.
  EXPECT_FLOAT_EQ(dense->tensor()[0][2].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][2].item<float>(), 0.0f);
  // Mask: true for present features, false for missing.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_TRUE(dense->mask()[0][1].item<bool>());
  EXPECT_FALSE(dense->mask()[0][2].item<bool>());
  EXPECT_TRUE(dense->mask()[1][0].item<bool>());
  EXPECT_TRUE(dense->mask()[1][1].item<bool>());
  EXPECT_FALSE(dense->mask()[1][2].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeRowAllNullChild) {
  // An entirely-null child reaches the row-major kernel as an all-null
  // SourceView -- no bitmap and no values pointer -- so its column is written
  // without reading anything.
  //
  // Distinct from a MISSING feature, which never reaches the kernel at all:
  // the driver fills unsourced columns itself via zeroDenseColumn(). The
  // second, flat child keeps the strided write honest about which column it
  // is filling.
  auto vector = makeRowVector(
      {"10", "20"},
      {
          makeNullableFlatVector<float>(
              {std::nullopt, std::nullopt, std::nullopt}),
          makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  ASSERT_EQ(dense->tensor().size(0), 3);
  ASSERT_EQ(dense->tensor().size(1), 2);
  const auto expected =
      at::tensor({0.0f, 1.0f, 0.0f, 2.0f, 0.0f, 3.0f}, at::kFloat)
          .reshape({3, 2});
  EXPECT_TRUE(at::equal(dense->tensor(), expected));
  const auto expectedMask =
      at::tensor({0, 1, 0, 1, 0, 1}, at::kInt).reshape({3, 2}).to(at::kBool);
  EXPECT_TRUE(at::equal(dense->mask(), expectedMask));
}

TEST_F(DenseTensorEncoderTest, encodeRowDictionaryChild) {
  // A dictionary-encoded ROW CHILD -- not a dictionary-wrapped ROW -- reaches
  // the row-major kernel as an INDEXED source, the one shape there with no
  // direct value run to read. Two children so the flat one pins the indexed
  // one's gather to its own column.
  auto base = makeFlatVector<float>({10.0f, 20.0f, 30.0f});
  auto dictChild = wrapInDictionary(makeIndices({2, 0, 1}), base);
  auto vector = makeRowVector(
      {"10", "20"},
      {
          dictChild,
          makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  ASSERT_EQ(dense->tensor().size(0), 3);
  ASSERT_EQ(dense->tensor().size(1), 2);
  // Column 0 is the dictionary child reordered by {2, 0, 1}; column 1 is flat.
  const auto expected =
      at::tensor({30.0f, 1.0f, 10.0f, 2.0f, 20.0f, 3.0f}, at::kFloat)
          .reshape({3, 2});
  EXPECT_TRUE(at::equal(dense->tensor(), expected));
  EXPECT_TRUE(at::equal(dense->mask(), at::ones({3, 2}, at::kBool)));
}

TEST_F(DenseTensorEncoderTest, encodeRowDictionaryChildOutOfRangeNullIndex) {
  // Row-major counterpart of encodePrimitiveDictionaryOutOfRangeNullIndex.
  // Velox leaves a dictionary's indices undefined where it is null, so the
  // kernel must test the null BEFORE gathering; row 1's index (999) points far
  // past the 3-element base and must never be dereferenced.
  auto base = makeFlatVector<float>({10.0f, 20.0f, 30.0f});
  auto dictChild = velox::BaseVector::wrapInDictionary(
      makeNulls({false, true, false}), makeIndices({2, 999, 1}), 3, base);
  auto vector = makeRowVector(
      {"10", "20"},
      {
          dictChild,
          makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  ASSERT_EQ(dense->tensor().size(0), 3);
  ASSERT_EQ(dense->tensor().size(1), 2);
  // The null row is zeroed rather than gathered.
  const auto expected =
      at::tensor({30.0f, 1.0f, 0.0f, 2.0f, 20.0f, 3.0f}, at::kFloat)
          .reshape({3, 2});
  EXPECT_TRUE(at::equal(dense->tensor(), expected));
  // Built from ints: at::tensor() over a bool list goes through ArrayRef<bool>
  // and crashes, which is why the rest of this file only ever uses at::ones().
  const auto expectedMask =
      at::tensor({1, 1, 0, 1, 1, 1}, at::kInt).reshape({3, 2}).to(at::kBool);
  EXPECT_TRUE(at::equal(dense->mask(), expectedMask));
}

TEST_F(DenseTensorEncoderTest, encodeRowWithFeatureIdsEmpty) {
  auto vector = makeRowVector(
      {"10", "20"},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Shape: [2, 0] — zero-width tensor.
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 0);
}

TEST_F(DenseTensorEncoderTest, encodeRowWithFeatureIdsColumnMajor) {
  // Same as encodeRowWithFeatureIdsMatchingNames but column-major.
  auto vector = makeRowVector(
      {"10", "20", "30"},
      {
          makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
          makeFlatVector<float>({4.0f, 5.0f, 6.0f}),
          makeFlatVector<float>({7.0f, 8.0f, 9.0f}),
      });
  auto meta = DenseFeature()
                  .combinedOutput()
                  .featureIds({10, 30})
                  .columnMajor()
                  .build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Shape: [2 features, 3 batch rows].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  auto denseShape =
      std::dynamic_pointer_cast<const DenseMaskedShape>(dense->shape());
  ASSERT_NE(denseShape, nullptr);
  EXPECT_EQ(denseShape->batchDimension(), 1);
  // Feature 10 (child "10"): {1, 2, 3}.
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][2].item<float>(), 3.0f);
  // Feature 30 (child "30"): {7, 8, 9}.
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 7.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 8.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][2].item<float>(), 9.0f);
}

TEST_F(DenseTensorEncoderTest, encodeRowWithFeatureIdsWithNulls) {
  // Nullable children with name-based matching.
  auto vector = makeRowVector(
      {"10", "20", "30"},
      {
          makeNullableFlatVector<int32_t>({1, std::nullopt, 3}),
          makeNullableFlatVector<int32_t>({std::nullopt, 5, 6}),
          makeNullableFlatVector<int32_t>({10, 20, 30}),
      });
  // Select features 10 and 20 only.
  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Column 0 = feature 10: {1, 0(null), 3}.
  EXPECT_EQ(dense->tensor()[0][0].item<int32_t>(), 1);
  EXPECT_EQ(dense->tensor()[1][0].item<int32_t>(), 0);
  EXPECT_EQ(dense->tensor()[2][0].item<int32_t>(), 3);
  // Column 1 = feature 20: {0(null), 5, 6}.
  EXPECT_EQ(dense->tensor()[0][1].item<int32_t>(), 0);
  EXPECT_EQ(dense->tensor()[1][1].item<int32_t>(), 5);
  EXPECT_EQ(dense->tensor()[2][1].item<int32_t>(), 6);
  // Mask.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_TRUE(dense->mask()[2][0].item<bool>());
  EXPECT_FALSE(dense->mask()[0][1].item<bool>());
  EXPECT_TRUE(dense->mask()[1][1].item<bool>());
  EXPECT_TRUE(dense->mask()[2][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeRowWithFeatureIdsEmptyNames) {
  // Explicit featureIds with empty child names should fail.
  auto vector = makeRowVector(
      {"", "", ""},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
          makeFlatVector<float>({5.0f, 6.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({0, 2}).build();
  EXPECT_THROW(encode(vector, &meta), Error);
}

TEST_F(DenseTensorEncoderTest, encodeRowWithFeatureIdsNonNumericNames) {
  // Explicit featureIds with non-numeric child names should fail.
  auto vector = makeRowVector(
      {"foo", "bar", "baz"},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
          makeFlatVector<float>({5.0f, 6.0f}),
      });
  auto meta = DenseFeature().combinedOutput().featureIds({0, 2}).build();
  EXPECT_THROW(encode(vector, &meta), Error);
}

TEST_F(DenseTensorEncoderTest, encodeRowWithNoFeatureIdsIgnoresChildNames) {
  // A column listing no feature ids selects nothing, so child names that are
  // not feature ids are not an error: an empty [N, 0] tensor.
  auto vector = makeRowVector(
      {"widget", "gadget"},
      {makeFlatVector<float>({1.0f, 2.0f}),
       makeFlatVector<float>({3.0f, 4.0f})});
  auto meta = DenseFeature().combinedOutput().featureIds({}).build();
  auto result = encode(vector, &meta);
  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 0);
}

TEST_F(DenseTensorEncoderTest, encodeRowWithRepeatedFeatureIdMatchesMap) {
  // An id listed twice fills only its last column, the earlier one zero and
  // masked off, as a MAP input with the same ids does.
  auto meta = DenseFeature().combinedOutput().featureIds({5, 5}).build();
  auto row = makeRowVector({"5"}, {makeFlatVector<float>({1.0f, 2.0f})});
  auto map = makeMapVector(
      {0, 1},
      makeFlatVector<int64_t>({5, 5}),
      makeFlatVector<float>({1.0f, 2.0f}));
  auto fromRow = encode(row, &meta);
  const auto* dense = as<const DenseMaskedTensor>(fromRow.get());
  for (int64_t r = 0; r < 2; ++r) {
    SCOPED_TRACE(r);
    EXPECT_FLOAT_EQ(dense->tensor()[r][0].item<float>(), 0.0f);
    EXPECT_FALSE(dense->mask()[r][0].item<bool>());
    EXPECT_FLOAT_EQ(dense->tensor()[r][1].item<float>(), 1.0f + r);
    EXPECT_TRUE(dense->mask()[r][1].item<bool>());
  }

  // The same ids over a MAP give the same tensor.
  auto fromMap = encode(map, &meta);
  const auto* mapDense = as<const DenseMaskedTensor>(fromMap.get());
  EXPECT_TRUE(at::equal(dense->tensor(), mapDense->tensor()));
  EXPECT_TRUE(at::equal(dense->mask(), mapDense->mask()));
}

TEST_F(DenseTensorEncoderTest, encodeRowWithNoRows) {
  // A ROW with no rows encodes to an empty [0, F] (or [F, 0]) tensor in both
  // layouts, writing nothing into it.
  auto vector = makeRowVector(
      {"0", "1"},
      {makeFlatVector<float>(std::vector<float>{}),
       makeFlatVector<float>(std::vector<float>{})});
  for (const bool columnMajor : {false, true}) {
    SCOPED_TRACE(columnMajor ? "column-major" : "row-major");
    auto builder = DenseFeature().combinedOutput().featureIds({0, 1});
    if (columnMajor) {
      builder.columnMajor();
    }
    auto meta = builder.build();
    auto result = encode(vector, &meta);
    const auto* dense = as<const DenseMaskedTensor>(result.get());
    EXPECT_EQ(dense->tensor().numel(), 0);
    EXPECT_EQ(dense->tensor().size(columnMajor ? 0 : 1), 2);
  }
}

TEST_F(DenseTensorEncoderTest, encodeRowWithoutFeatureIdsNonNumericNames) {
  // No featureIds + non-numeric names: positional indices used.
  auto vector = makeRowVector(
      {"foo", "bar"},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto meta = DenseFeature().combinedOutput().build();
  auto result = encode(vector, &meta);
  const auto* dense = as<const DenseMaskedTensor>(result.get());
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 3.0f);
}

TEST_F(DenseTensorEncoderTest, encodeRowWithoutFeatureIdsEmptyNames) {
  // No featureIds + empty names: positional indices used.
  auto vector = makeRowVector(
      {"", ""},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto meta = DenseFeature().combinedOutput().build();
  auto result = encode(vector, &meta);
  const auto* dense = as<const DenseMaskedTensor>(result.get());
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
}

TEST_F(DenseTensorEncoderTest, encodeRowNoMask) {
  // When nullHandling=NO_MASK, encodeDenseRow should return DenseTensor.
  auto vector = makeRowVector(
      {"10", "20"},
      {
          makeNullableFlatVector<float>({1.0f, std::nullopt}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto meta =
      DenseFeature().combinedOutput().featureIds({10, 20}).noMask().build();
  auto result = encode(vector, &meta);

  auto noMask = std::dynamic_pointer_cast<const DenseTensor>(result);
  ASSERT_NE(noMask, nullptr);
  EXPECT_EQ(noMask->tensor().size(0), 2);
  EXPECT_EQ(noMask->tensor().size(1), 2);
  // Null positions are zeroed in the data tensor.
  EXPECT_FLOAT_EQ(noMask->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(noMask->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(noMask->tensor()[0][1].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(noMask->tensor()[1][1].item<float>(), 4.0f);
}

// --- Dense MAP encoding tests ---

TEST_F(DenseTensorEncoderTest, encodeDenseMapBasic) {
  // Row 0: {10: 1.0, 20: 2.0, 30: 3.0}
  // Row 1: {10: 4.0, 20: 5.0, 30: 6.0}
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}, {30, 3.0f}},
      {{10, 4.0f}, {20, 5.0f}, {30, 6.0f}},
  });

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20, 30}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().dtype(), at::kFloat);
  // Shape: [2, 3].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][2].item<float>(), 6.0f);
  // All mask entries should be true.
  auto expectedMask = at::ones({2, 3}, at::kBool);
  EXPECT_TRUE(dense->mask().equal(expectedMask));
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapColumnMajor) {
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}},
      {{10, 3.0f}, {20, 4.0f}},
  });

  auto meta = DenseFeature()
                  .combinedOutput()
                  .featureIds({10, 20})
                  .columnMajor()
                  .build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Shape: [2 features, 2 rows].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  auto denseShape =
      std::dynamic_pointer_cast<const DenseMaskedShape>(dense->shape());
  ASSERT_NE(denseShape, nullptr);
  EXPECT_EQ(denseShape->batchDimension(), 1);
  // Feature 10 column: [1.0, 3.0], Feature 20 column: [2.0, 4.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 4.0f);
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapMissingKeys) {
  // Row 0: {10: 1.0}           — missing feature 20 and 30
  // Row 1: {20: 5.0, 30: 6.0}  — missing feature 10
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}},
      {{20, 5.0f}, {30, 6.0f}},
  });

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20, 30}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  // Row 0: [1.0, 0.0, 0.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][2].item<float>(), 0.0f);
  // Row 1: [0.0, 5.0, 6.0].
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][2].item<float>(), 6.0f);
  // Mask: true where present, false where missing.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_FALSE(dense->mask()[0][1].item<bool>());
  EXPECT_FALSE(dense->mask()[0][2].item<bool>());
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_TRUE(dense->mask()[1][1].item<bool>());
  EXPECT_TRUE(dense->mask()[1][2].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapUnknownKeys) {
  // Row 0: {10: 1.0, 99: 9.0}  — feature 99 not in featureIds
  // Row 1: {20: 2.0, 77: 7.0}  — feature 77 not in featureIds
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {99, 9.0f}},
      {{20, 2.0f}, {77, 7.0f}},
  });

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Unknown keys are silently dropped.
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 2.0f);
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapMostlyUnrequestedKeys) {
  // Each map carries 10 unrequested keys beside a requested one, so the keys
  // test the index's filter first.
  std::vector<std::vector<std::pair<int64_t, std::optional<float>>>> rows(3);
  for (int64_t row = 0; row < 3; ++row) {
    for (int64_t key = 100; key < 110; ++key) {
      rows[row].emplace_back(key + row * 10, 9.0f);
    }
  }
  rows[0].emplace_back(10, 1.0f);
  rows[1].emplace_back(20, 2.0f);
  rows[2].emplace_back(10, 3.0f);
  auto vector = makeMapVector<int64_t, float>(rows);

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_TRUE(dense->tensor().equal(
      at::tensor({1.0f, 0.0f, 0.0f, 2.0f, 3.0f, 0.0f}).view({3, 2})));
  EXPECT_TRUE(dense->mask().equal(
      at::tensor({1, 0, 0, 1, 1, 0}).to(at::kBool).view({3, 2})));
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapFlaggedCleanValues) {
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {99, 9.0f}, {20, 2.0f}},
      {{77, 7.0f}, {20, 4.0f}, {10, 3.0f}},
  });

  auto* map = vector->as<velox::MapVector>();
  map->mapValues()->mutableRawNulls();

  ASSERT_FALSE(map->mapKeys()->mayHaveNulls());
  ASSERT_TRUE(map->mapValues()->mayHaveNulls());

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 4.0f);
  EXPECT_TRUE(dense->mask().equal(at::ones({2, 2}, at::kBool)));
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapNullRow) {
  // Row 0: {10: 1.0, 20: 2.0}
  // Row 1: null
  // Row 2: {10: 3.0}
  auto vector = makeMapVector(
      {0, 2, 2},
      makeFlatVector<int64_t>({10, 20, 10}),
      makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
      {1});

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Row 0: [1.0, 2.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 2.0f);
  // Row 1 (null): [0.0, 0.0].
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 0.0f);
  // Row 2: [3.0, 0.0].
  EXPECT_FLOAT_EQ(dense->tensor()[2][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2][1].item<float>(), 0.0f);
  // Mask for null row should be all false.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_TRUE(dense->mask()[0][1].item<bool>());
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_FALSE(dense->mask()[1][1].item<bool>());
  EXPECT_TRUE(dense->mask()[2][0].item<bool>());
  EXPECT_FALSE(dense->mask()[2][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapNullValues) {
  // Row 0: {10: 1.0, 20: null}  — null value at key 20
  // Row 1: {10: null, 20: 4.0}  — null value at key 10
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, std::nullopt}},
      {{10, std::nullopt}, {20, 4.0f}},
  });

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Row 0: [1.0, 0.0], Row 1: [0.0, 4.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 4.0f);
  // Mask: false where value was null.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_FALSE(dense->mask()[0][1].item<bool>());
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_TRUE(dense->mask()[1][1].item<bool>());
}

#ifndef NDEBUG
// Debug builds only: the dense MAP kernel reads keys without a null test, so a
// null key is rejected by a debug check rather than read.
TEST_F(DenseTensorEncoderTest, encodeDenseMapRejectsNullKeyInDebugBuilds) {
  auto vector = makeMapVector(
      {0},
      makeNullableFlatVector<int64_t>({10, std::nullopt}),
      makeFlatVector<float>({1.0f, 2.0f}));
  auto meta = DenseFeature().combinedOutput().featureIds({10}).build();
  EXPECT_THROW(encode(vector, &meta), velox::VeloxRuntimeError);
}
#endif

TEST_F(DenseTensorEncoderTest, encodeDenseMapNoMask) {
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}},
      {{10, 3.0f}, {20, 4.0f}},
  });

  auto meta =
      DenseFeature().combinedOutput().featureIds({10, 20}).noMask().build();
  auto result = encode(vector, &meta);

  auto noMask = std::dynamic_pointer_cast<const DenseTensor>(result);
  ASSERT_NE(noMask, nullptr);
  EXPECT_EQ(noMask->tensor().size(0), 2);
  EXPECT_EQ(noMask->tensor().size(1), 2);
  EXPECT_FLOAT_EQ(noMask->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(noMask->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(noMask->tensor()[1][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(noMask->tensor()[1][1].item<float>(), 4.0f);
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapIntegerKeys) {
  // Test with INTEGER (int32_t) keys instead of BIGINT.
  auto vector = makeMapVector<int32_t, double>({
      {{1, 10.0}, {2, 20.0}},
      {{1, 30.0}, {2, 40.0}},
  });

  auto meta = DenseFeature().combinedOutput().featureIds({1, 2}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().dtype(), at::kDouble);
  EXPECT_DOUBLE_EQ(dense->tensor()[0][0].item<double>(), 10.0);
  EXPECT_DOUBLE_EQ(dense->tensor()[0][1].item<double>(), 20.0);
  EXPECT_DOUBLE_EQ(dense->tensor()[1][0].item<double>(), 30.0);
  EXPECT_DOUBLE_EQ(dense->tensor()[1][1].item<double>(), 40.0);
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapNonConsecutiveOffsets) {
  // Underlying keys/values arrays laid out as:
  //   index: 0     1     2     3     4
  //   key:   10    20    10    20    30
  //   val:   7.0   8.0   1.0   2.0   3.0
  //
  // Row 0 -> offset=2, size=3 (indices 2,3,4: {10:1, 20:2, 30:3})
  // Row 1 -> offset=0, size=2 (indices 0,1:   {10:7, 20:8})
  auto keys = makeFlatVector<int64_t>({10, 20, 10, 20, 30});
  auto values = makeFlatVector<float>({7.0f, 8.0f, 1.0f, 2.0f, 3.0f});
  auto vector = makeMapVector({2, 0}, {3, 2}, keys, values);

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20, 30}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  // Row 0: [1.0, 2.0, 3.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][2].item<float>(), 3.0f);
  // Row 1: [7.0, 8.0, 0.0].
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 7.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 8.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][2].item<float>(), 0.0f);
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapOffsetsWithGaps) {
  // Underlying arrays have 6 entries but rows only reference some, leaving
  // gaps (indices 2 and 3 are unused).
  //   index: 0     1     2     3     4     5
  //   key:   10    20    99    88    30    10
  //   val:   1.0   2.0   0.0   0.0   3.0   4.0
  //
  // Row 0 -> offset=0, size=2 (indices 0,1: {10:1, 20:2})
  // Row 1 -> offset=4, size=2 (indices 4,5: {30:3, 10:4})
  auto keys = makeFlatVector<int64_t>({10, 20, 99, 88, 30, 10});
  auto values = makeFlatVector<float>({1.0f, 2.0f, 0.0f, 0.0f, 3.0f, 4.0f});
  auto vector = makeMapVector({0, 4}, {2, 2}, keys, values);

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20, 30}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  // Row 0: [1.0, 2.0, 0.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][2].item<float>(), 0.0f);
  // Row 1: [4.0, 0.0, 3.0].
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][2].item<float>(), 3.0f);
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapNonConsecutiveWithNulls) {
  // Non-consecutive offsets combined with null rows.
  //   index: 0     1     2     3
  //   key:   10    20    10    20
  //   val:   5.0   6.0   9.0   8.0
  //
  // Row 0 -> offset=2, size=2 (indices 2,3: {10:9, 20:8})
  // Row 1 -> null
  // Row 2 -> offset=0, size=2 (indices 0,1: {10:5, 20:6})
  auto keys = makeFlatVector<int64_t>({10, 20, 10, 20});
  auto values = makeFlatVector<float>({5.0f, 6.0f, 9.0f, 8.0f});
  auto vector = makeMapVector({2, 0, 0}, {2, 0, 2}, keys, values, {1});

  auto meta = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Row 0: [9.0, 8.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 9.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 8.0f);
  // Row 1 (null): [0.0, 0.0].
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 0.0f);
  // Row 2: [5.0, 6.0].
  EXPECT_FLOAT_EQ(dense->tensor()[2][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2][1].item<float>(), 6.0f);
  // Mask.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_TRUE(dense->mask()[0][1].item<bool>());
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_FALSE(dense->mask()[1][1].item<bool>());
  EXPECT_TRUE(dense->mask()[2][0].item<bool>());
  EXPECT_TRUE(dense->mask()[2][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapColumnMajorMissingKeys) {
  // Row 0: {10: 1.0}           — missing feature 20
  // Row 1: {20: 5.0}           — missing feature 10
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}},
      {{20, 5.0f}},
  });

  auto meta = DenseFeature()
                  .combinedOutput()
                  .featureIds({10, 20})
                  .columnMajor()
                  .build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Shape: [2 features, 2 rows].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Feature 10: [1.0, 0.0], Feature 20: [0.0, 5.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 5.0f);
  // Mask.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_FALSE(dense->mask()[0][1].item<bool>());
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_TRUE(dense->mask()[1][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapColumnMajorNullRow) {
  // Row 0: {10: 1.0, 20: 2.0}
  // Row 1: null
  // Row 2: {10: 3.0}
  auto vector = makeMapVector(
      {0, 2, 2},
      makeFlatVector<int64_t>({10, 20, 10}),
      makeFlatVector<float>({1.0f, 2.0f, 3.0f}),
      {1});

  auto meta = DenseFeature()
                  .combinedOutput()
                  .featureIds({10, 20})
                  .columnMajor()
                  .build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Shape: [2 features, 3 rows].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 3);
  // Feature 10: [1.0, 0.0(null), 3.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][2].item<float>(), 3.0f);
  // Feature 20: [2.0, 0.0(null), 0.0(missing)].
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][2].item<float>(), 0.0f);
  // Mask.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_FALSE(dense->mask()[0][1].item<bool>());
  EXPECT_TRUE(dense->mask()[0][2].item<bool>());
  EXPECT_TRUE(dense->mask()[1][0].item<bool>());
  EXPECT_FALSE(dense->mask()[1][1].item<bool>());
  EXPECT_FALSE(dense->mask()[1][2].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapColumnMajorNullValues) {
  // Row 0: {10: 1.0, 20: null}
  // Row 1: {10: null, 20: 4.0}
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, std::nullopt}},
      {{10, std::nullopt}, {20, 4.0f}},
  });

  auto meta = DenseFeature()
                  .combinedOutput()
                  .featureIds({10, 20})
                  .columnMajor()
                  .build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Shape: [2 features, 2 rows].
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  // Feature 10: [1.0, 0.0(null)], Feature 20: [0.0(null), 4.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 4.0f);
  // Mask.
  EXPECT_TRUE(dense->mask()[0][0].item<bool>());
  EXPECT_FALSE(dense->mask()[0][1].item<bool>());
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_TRUE(dense->mask()[1][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapColumnMajorNonConsecutiveOffsets) {
  // Non-consecutive offsets with column-major layout.
  //   index: 0     1     2     3     4
  //   key:   10    20    10    20    30
  //   val:   7.0   8.0   1.0   2.0   3.0
  //
  // Row 0 -> offset=2, size=3 (indices 2,3,4: {10:1, 20:2, 30:3})
  // Row 1 -> offset=0, size=2 (indices 0,1:   {10:7, 20:8})
  auto keys = makeFlatVector<int64_t>({10, 20, 10, 20, 30});
  auto values = makeFlatVector<float>({7.0f, 8.0f, 1.0f, 2.0f, 3.0f});
  auto vector = makeMapVector({2, 0}, {3, 2}, keys, values);

  auto meta = DenseFeature()
                  .combinedOutput()
                  .featureIds({10, 20, 30})
                  .columnMajor()
                  .build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Shape: [3 features, 2 rows].
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor().size(1), 2);
  auto denseShape =
      std::dynamic_pointer_cast<const DenseMaskedShape>(dense->shape());
  ASSERT_NE(denseShape, nullptr);
  EXPECT_EQ(denseShape->batchDimension(), 1);
  // Feature 10: [1.0, 7.0], Feature 20: [2.0, 8.0], Feature 30: [3.0, 0.0].
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 7.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 8.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2][1].item<float>(), 0.0f);
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapEmptyFeatureIds) {
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}},
      {{10, 3.0f}},
  });

  auto meta = DenseFeature().combinedOutput().featureIds({}).build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  // Shape: [2, 0] — zero-width tensor.
  EXPECT_EQ(dense->tensor().dim(), 2);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 0);
  EXPECT_EQ(dense->mask().size(0), 2);
  EXPECT_EQ(dense->mask().size(1), 0);
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapEmptyFeatureIdsNoMask) {
  auto vector = makeMapVector<int64_t, float>({
      {{10, 1.0f}},
  });

  auto meta = DenseFeature().combinedOutput().featureIds({}).noMask().build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseTensor>(result);
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().dim(), 2);
  EXPECT_EQ(dense->tensor().size(0), 1);
  EXPECT_EQ(dense->tensor().size(1), 0);
}

TEST_F(DenseTensorEncoderTest, encodeDictionaryEncodedVector) {
  // Dictionary-encoded vectors are transparently handled by the encoder
  // and should produce the same output as the underlying flat vector.
  auto flat = makeFlatVector<int32_t>({1, 2, 3});
  auto indices = makeIndices({2, 0, 1});
  auto dict = wrapInDictionary(indices, flat);

  auto dictResult = encode(dict);

  // Encoding the dictionary-wrapped vector should produce a valid result
  // matching the reordered values {3, 1, 2}.
  auto* denseDictResult =
      dynamic_cast<const DenseBaseTensor*>(dictResult.get());
  ASSERT_NE(denseDictResult, nullptr);
  EXPECT_EQ(denseDictResult->tensor().dim(), 1);
  EXPECT_EQ(denseDictResult->tensor().size(0), 3);

  // Values should be {3, 1, 2} (reordered by dictionary indices).
  auto expected = at::tensor({3, 1, 2}, at::kInt);
  EXPECT_TRUE(at::equal(denseDictResult->tensor(), expected));
}

TEST_F(DenseTensorEncoderTest, encodeConstantEncodedVector) {
  // Constant-encoded vectors are transparently handled by the encoder
  // and should produce a vector of repeated values.
  auto flat = makeFlatVector<int32_t>({42});
  auto constant = velox::BaseVector::wrapInConstant(3, 0, flat);

  auto result = encode(constant);

  auto* denseResult = dynamic_cast<const DenseBaseTensor*>(result.get());
  ASSERT_NE(denseResult, nullptr);
  EXPECT_EQ(denseResult->tensor().dim(), 1);
  EXPECT_EQ(denseResult->tensor().size(0), 3);

  // All values should be 42.
  auto expected = at::tensor({42, 42, 42}, at::kInt);
  EXPECT_TRUE(at::equal(denseResult->tensor(), expected));
}

// ---------------------------------------------------------------------------
// Dense SINGLE format: encodes a single child as a flat [N] tensor.
// ---------------------------------------------------------------------------

TEST_F(DenseTensorEncoderTest, scalarSingleRow) {
  // SINGLE format with ROW: encodes the single child independently → [N].
  auto row = makeRowVector({"42"}, {makeFlatVector<int64_t>({10, 20, 30})});

  auto meta = DenseFeature().featureIds({42}).noMask().build();
  auto result = encode(row, &meta);

  const auto* dense = as<const DenseTensor>(result.get());
  EXPECT_EQ(dense->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_EQ(dense->tensor()[0].item<int64_t>(), 10);
  EXPECT_EQ(dense->tensor()[2].item<int64_t>(), 30);
}

TEST_F(DenseTensorEncoderTest, scalarSingleRowColumnMajor) {
  // A column-major layout puts the feature on dimension 0, so the single
  // feature is still unwrapped to [N], the same as row-major.
  auto row = makeRowVector(
      {"42"}, {makeNullableFlatVector<int64_t>({10, std::nullopt, 30})});

  auto columnMajor = DenseFeature().featureIds({42}).columnMajor(true).build();
  auto result = encode(row, &columnMajor);

  const auto* masked = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(masked->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_EQ(masked->mask().sizes(), (std::vector<int64_t>{3}));
  EXPECT_EQ(result->batchSize(), 3);
  auto rowMajor = DenseFeature().featureIds({42}).build();
  auto expected = encode(row, &rowMajor);
  const auto* expectedMasked = as<const DenseMaskedTensor>(expected.get());
  EXPECT_TRUE(at::equal(masked->tensor(), expectedMasked->tensor()));
  EXPECT_TRUE(at::equal(masked->mask(), expectedMasked->mask()));
}

TEST_F(DenseTensorEncoderTest, scalarSinglePrimitive) {
  // SINGLE format with a bare FlatVector → [N] (same as COMBINED for
  // primitives).
  auto vector = makeFlatVector<float>({1.0f, 2.0f, 3.0f});

  auto meta = DenseFeature().noMask().build();
  auto result = encode(vector, &meta);

  const auto* dense = as<const DenseTensor>(result.get());
  EXPECT_EQ(dense->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_EQ(dense->tensor()[0].item<float>(), 1.0f);
  EXPECT_EQ(dense->tensor()[2].item<float>(), 3.0f);
}

TEST_F(DenseTensorEncoderTest, scalarSingleRowMultiChildFails) {
  // SINGLE format with ROW having 2+ children should fail — SINGLE means
  // exactly one feature.
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });

  auto meta = DenseFeature().featureIds({10, 20}).noMask().build();
  EXPECT_THROW(encode(row, &meta), std::exception);
}

TEST_F(DenseTensorEncoderTest, scalarSingleDictionaryRow) {
  // SINGLE format with a dictionary-wrapped ROW vector: the encoder should
  // transparently peel the dictionary encoding and produce the same [N] output
  // as for a plain ROW.
  auto flat = makeFlatVector<int64_t>({10, 20, 30, 40});
  auto row = makeRowVector({"42"}, {flat});

  // Dictionary indices that reorder/duplicate rows: {3, 1, 0} → {40, 20, 10}.
  auto indices = makeIndices({3, 1, 0});
  auto dict = wrapInDictionary(indices, row);

  auto meta = DenseFeature().featureIds({42}).noMask().build();
  auto result = encode(dict, &meta);

  const auto* dense = as<const DenseTensor>(result.get());
  EXPECT_EQ(dense->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_EQ(dense->tensor()[0].item<int64_t>(), 40);
  EXPECT_EQ(dense->tensor()[1].item<int64_t>(), 20);
  EXPECT_EQ(dense->tensor()[2].item<int64_t>(), 10);
}

TEST_F(DenseTensorEncoderTest, scalarSingleDictionaryRowWithNulls) {
  // Dictionary-wrapped ROW with nulls in both the dictionary and the child.
  auto flat =
      makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f, 4.0f, 5.0f});
  auto row = makeRowVector({"0"}, {flat});

  // Dictionary with a null at position 1: {4, null, 0} → {5.0, null, 1.0}.
  auto indices = makeIndices({4, 0, 0});
  auto dictNulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(dictNulls, indices, 3, row);

  auto meta = DenseFeature().build();
  auto result = encode(dict, &meta);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_FLOAT_EQ(dense->tensor()[0].item<float>(), 5.0f);
  // Position 1 is dictionary-null → zero.
  EXPECT_FLOAT_EQ(dense->tensor()[1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2].item<float>(), 1.0f);
}

TEST_F(DenseTensorEncoderTest, scalarCombinedRow) {
  // COMBINED format with ROW → packed [N, F] tensor.
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeFlatVector<int32_t>({1, 2}),
          makeFlatVector<int32_t>({3, 4}),
      });

  auto meta =
      DenseFeature().combinedOutput().featureIds({10, 20}).noMask().build();
  auto result = encode(row, &meta);

  const auto* dense = as<const DenseTensor>(result.get());
  EXPECT_EQ(dense->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(dense->tensor()[0][0].item<int32_t>(), 1);
  EXPECT_EQ(dense->tensor()[0][1].item<int32_t>(), 3);
  EXPECT_EQ(dense->tensor()[1][0].item<int32_t>(), 2);
  EXPECT_EQ(dense->tensor()[1][1].item<int32_t>(), 4);
}

TEST_F(DenseTensorEncoderTest, scalarSingleMap) {
  // SINGLE format with MAP input: delegates to DICT, then unwraps the single
  // entry. MAP<int, float> with featureIds={10} → [N] tensor for feature 10.
  auto map = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}},
      {{10, 3.0f}},
      {{20, 5.0f}},
  });

  auto meta = DenseFeature().featureIds({10}).noMask().build();
  auto result = encode(map, &meta);

  const auto* noMask = as<const DenseTensor>(result.get());
  EXPECT_EQ(noMask->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_FLOAT_EQ(noMask->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(noMask->tensor()[1].item<float>(), 3.0f);
  // Row 2 has no feature 10 → zero.
  EXPECT_FLOAT_EQ(noMask->tensor()[2].item<float>(), 0.0f);
}

TEST_F(DenseTensorEncoderTest, scalarSingleMapWithMask) {
  // SINGLE format with MAP input and nulls mask.
  auto map = makeMapVector<int64_t, float>({
      {{10, 1.0f}},
      {{10, 2.0f}},
      {{20, 3.0f}},
  });

  auto meta = DenseFeature().featureIds({10}).build();
  auto result = encode(map, &meta);

  const auto* dense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(dense->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_FLOAT_EQ(dense->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[2].item<float>(), 0.0f);
  // Mask: {true, true, false} — row 2 has no feature 10.
  EXPECT_TRUE(dense->mask()[0].item<bool>());
  EXPECT_TRUE(dense->mask()[1].item<bool>());
  EXPECT_FALSE(dense->mask()[2].item<bool>());
}

// ---------------------------------------------------------------------------
// Dense DICT format: each child becomes its own tensor in a DictTensor.
// ---------------------------------------------------------------------------

TEST_F(DenseTensorEncoderTest, scalarDictRow) {
  // ROW<int, int> with SCALAR + DICT → DictTensor with two [N] tensors.
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeFlatVector<int32_t>({1, 2, 3}),
          makeFlatVector<int32_t>({4, 5, 6}),
      });

  auto meta = DenseFeature().dictOutput().featureIds({10, 20}).noMask().build();
  auto result = encode(row, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);

  // Feature 10 → [1, 2, 3].
  const auto* f10 = as<const DenseTensor>(dict->get(10).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_EQ(f10->tensor()[0].item<int32_t>(), 1);
  EXPECT_EQ(f10->tensor()[2].item<int32_t>(), 3);

  // Feature 20 → [4, 5, 6].
  const auto* f20 = as<const DenseTensor>(dict->get(20).get());
  EXPECT_EQ(f20->tensor()[0].item<int32_t>(), 4);
  EXPECT_EQ(f20->tensor()[2].item<int32_t>(), 6);
}

TEST_F(DenseTensorEncoderTest, scalarDictRowMissingFeature) {
  // featureIds references a feature not in the ROW → produces zero tensor.
  auto row = makeRowVector({"10"}, {makeFlatVector<float>({1.0f, 2.0f})});

  auto meta = DenseFeature().dictOutput().featureIds({10, 99}).noMask().build();
  auto result = encode(row, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);

  // Feature 99 not in ROW → [0, 0].
  const auto* f99 = as<const DenseTensor>(dict->get(99).get());
  EXPECT_EQ(f99->tensor().sizes(), (std::vector<int64_t>{2}));
  EXPECT_TRUE(at::equal(f99->tensor(), at::zeros({2})));
}

TEST_F(DenseTensorEncoderTest, scalarDictNoFeatureIds) {
  // No featureIds: encode all children positionally (index as feature ID).
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });

  auto meta = DenseFeature().dictOutput().noMask().build();
  auto result = encode(row, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);

  // Child 0 → feature ID 0, [2].
  const auto* f0 = as<const DenseTensor>(dict->get(0).get());
  EXPECT_EQ(f0->tensor().sizes(), (std::vector<int64_t>{2}));
  EXPECT_EQ(f0->tensor()[0].item<float>(), 1.0f);

  // Child 1 → feature ID 1, [2].
  const auto* f1 = as<const DenseTensor>(dict->get(1).get());
  EXPECT_EQ(f1->tensor().sizes(), (std::vector<int64_t>{2}));
  EXPECT_EQ(f1->tensor()[1].item<float>(), 4.0f);
}

TEST_F(DenseTensorEncoderTest, scalarDictDictionaryRow) {
  // DICT format with a dictionary-wrapped ROW vector: the encoder should
  // transparently peel the dictionary encoding.
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeFlatVector<int64_t>({1, 2, 3, 4}),
          makeFlatVector<int64_t>({5, 6, 7, 8}),
      });

  // Dictionary indices that reorder rows: {3, 1, 0} → rows 3, 1, 0.
  auto indices = makeIndices({3, 1, 0});
  auto dict = wrapInDictionary(indices, row);

  auto meta = DenseFeature().dictOutput().featureIds({10, 20}).noMask().build();
  auto result = encode(dict, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dictResult->size(), 2);

  // Feature 10: reordered child 0 → [4, 2, 1].
  const auto* f10 = as<const DenseTensor>(dictResult->get(10).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_EQ(f10->tensor()[0].item<int64_t>(), 4);
  EXPECT_EQ(f10->tensor()[1].item<int64_t>(), 2);
  EXPECT_EQ(f10->tensor()[2].item<int64_t>(), 1);

  // Feature 20: reordered child 1 → [8, 6, 5].
  const auto* f20 = as<const DenseTensor>(dictResult->get(20).get());
  EXPECT_EQ(f20->tensor()[0].item<int64_t>(), 8);
  EXPECT_EQ(f20->tensor()[1].item<int64_t>(), 6);
  EXPECT_EQ(f20->tensor()[2].item<int64_t>(), 5);
}

TEST_F(DenseTensorEncoderTest, scalarDictDictionaryRowWithNulls) {
  // Dictionary-wrapped ROW with nulls in both the dictionary and the children.
  auto row = makeRowVector(
      {"0", "1"},
      {
          makeNullableFlatVector<float>({1.0f, std::nullopt, 3.0f, 4.0f, 5.0f}),
          makeFlatVector<float>({10.0f, 20.0f, 30.0f, 40.0f, 50.0f}),
      });

  // Dictionary with a null at position 1: {4, null, 0}.
  auto indices = makeIndices({4, 0, 0});
  auto dictNulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(dictNulls, indices, 3, row);

  auto meta = DenseFeature().dictOutput().featureIds({0, 1}).build();
  auto result = encode(dict, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dictResult->size(), 2);

  // Feature 0: {5.0, null(→0), 1.0}. Position 1 is dict-null.
  const auto* f0 = as<const DenseMaskedTensor>(dictResult->get(0).get());
  EXPECT_EQ(f0->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_FLOAT_EQ(f0->tensor()[0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(f0->tensor()[1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f0->tensor()[2].item<float>(), 1.0f);
  // Mask: {true, false, true}.
  EXPECT_TRUE(f0->mask()[0].item<bool>());
  EXPECT_FALSE(f0->mask()[1].item<bool>());
  EXPECT_TRUE(f0->mask()[2].item<bool>());

  // Feature 1: {50.0, null(→0), 10.0}. Position 1 is dict-null.
  const auto* f1 = as<const DenseMaskedTensor>(dictResult->get(1).get());
  EXPECT_FLOAT_EQ(f1->tensor()[0].item<float>(), 50.0f);
  EXPECT_FLOAT_EQ(f1->tensor()[1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f1->tensor()[2].item<float>(), 10.0f);
}

// ---------------------------------------------------------------------------
// Dense DICT format with MAP input.
// ---------------------------------------------------------------------------

TEST_F(DenseTensorEncoderTest, scalarDictMap) {
  // MAP<int, float> with DICT → DictTensor with per-feature [N] tensors.
  auto map = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}, {30, 3.0f}},
      {{10, 4.0f}, {20, 5.0f}, {30, 6.0f}},
  });

  auto meta =
      DenseFeature().dictOutput().featureIds({10, 20, 30}).noMask().build();
  auto result = encode(map, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 3);

  // Feature 10 → [1.0, 4.0].
  const auto* f10 = as<const DenseTensor>(dict->get(10).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1].item<float>(), 4.0f);

  // Feature 20 → [2.0, 5.0].
  const auto* f20 = as<const DenseTensor>(dict->get(20).get());
  EXPECT_FLOAT_EQ(f20->tensor()[0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1].item<float>(), 5.0f);

  // Feature 30 → [3.0, 6.0].
  const auto* f30 = as<const DenseTensor>(dict->get(30).get());
  EXPECT_FLOAT_EQ(f30->tensor()[0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f30->tensor()[1].item<float>(), 6.0f);
}

TEST_F(DenseTensorEncoderTest, scalarDictMapMissingKeys) {
  // featureIds includes a key not present in some rows → zero-filled.
  auto map = makeMapVector<int64_t, float>({
      {{10, 1.0f}},
      {{20, 5.0f}},
  });

  auto meta = DenseFeature().dictOutput().featureIds({10, 20}).noMask().build();
  auto result = encode(map, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: [1.0, 0.0] — row 1 has no feature 10.
  const auto* f10 = as<const DenseTensor>(dict->get(10).get());
  EXPECT_FLOAT_EQ(f10->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1].item<float>(), 0.0f);

  // Feature 20: [0.0, 5.0] — row 0 has no feature 20.
  const auto* f20 = as<const DenseTensor>(dict->get(20).get());
  EXPECT_FLOAT_EQ(f20->tensor()[0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1].item<float>(), 5.0f);
}

TEST_F(DenseTensorEncoderTest, scalarDictMapWithMask) {
  // MAP with mask: missing keys → zero data, false mask.
  auto map = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}},
      {{10, 3.0f}},
  });

  auto meta = DenseFeature().dictOutput().featureIds({10, 20}).build();
  auto result = encode(map, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: [1.0, 3.0], mask [true, true].
  const auto* f10 = as<const DenseMaskedTensor>(dict->get(10).get());
  EXPECT_FLOAT_EQ(f10->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1].item<float>(), 3.0f);
  EXPECT_TRUE(f10->mask()[0].item<bool>());
  EXPECT_TRUE(f10->mask()[1].item<bool>());

  // Feature 20: [2.0, 0.0], mask [true, false].
  const auto* f20 = as<const DenseMaskedTensor>(dict->get(20).get());
  EXPECT_FLOAT_EQ(f20->tensor()[0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1].item<float>(), 0.0f);
  EXPECT_TRUE(f20->mask()[0].item<bool>());
  EXPECT_FALSE(f20->mask()[1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, scalarDictMapNullRow) {
  // Null map rows → zero data, false mask for all features.
  auto map = makeNullableMapVector<int64_t, float>({
      {{{10, 1.0f}, {20, 2.0f}}},
      std::nullopt,
  });

  auto meta = DenseFeature().dictOutput().featureIds({10, 20}).build();
  auto result = encode(map, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);

  // Feature 10: [1.0, 0.0], mask [true, false].
  const auto* f10 = as<const DenseMaskedTensor>(dict->get(10).get());
  EXPECT_FLOAT_EQ(f10->tensor()[0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1].item<float>(), 0.0f);
  EXPECT_TRUE(f10->mask()[0].item<bool>());
  EXPECT_FALSE(f10->mask()[1].item<bool>());

  // Feature 20: [2.0, 0.0], mask [true, false].
  const auto* f20 = as<const DenseMaskedTensor>(dict->get(20).get());
  EXPECT_FLOAT_EQ(f20->tensor()[0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1].item<float>(), 0.0f);
  EXPECT_TRUE(f20->mask()[0].item<bool>());
  EXPECT_FALSE(f20->mask()[1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, scalarDictMapIntegerKeys) {
  // MAP<int32, int32> with DICT format.
  auto map = makeMapVector<int32_t, int32_t>({
      {{10, 100}, {20, 200}},
      {{10, 300}, {20, 400}},
  });

  auto meta = DenseFeature().dictOutput().featureIds({10, 20}).noMask().build();
  auto result = encode(map, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);

  const auto* f10 = as<const DenseTensor>(dict->get(10).get());
  EXPECT_EQ(f10->tensor()[0].item<int32_t>(), 100);
  EXPECT_EQ(f10->tensor()[1].item<int32_t>(), 300);

  const auto* f20 = as<const DenseTensor>(dict->get(20).get());
  EXPECT_EQ(f20->tensor()[0].item<int32_t>(), 200);
  EXPECT_EQ(f20->tensor()[1].item<int32_t>(), 400);
}

TEST_F(DenseTensorEncoderTest, scalarDictMapDictionary) {
  // DICT format with a dictionary-wrapped MAP vector: the encoder should
  // transparently peel the dictionary encoding.
  auto map = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}},
      {{10, 3.0f}, {20, 4.0f}},
      {{10, 5.0f}, {20, 6.0f}},
      {{10, 7.0f}, {20, 8.0f}},
  });

  // Dictionary indices that reorder rows: {3, 1, 0} → rows 3, 1, 0.
  auto indices = makeIndices({3, 1, 0});
  auto dict = wrapInDictionary(indices, map);

  auto meta = DenseFeature().dictOutput().featureIds({10, 20}).noMask().build();
  auto result = encode(dict, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dictResult->size(), 2);

  // Feature 10: rows 3, 1, 0 → [7.0, 3.0, 1.0].
  const auto* f10 = as<const DenseTensor>(dictResult->get(10).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_FLOAT_EQ(f10->tensor()[0].item<float>(), 7.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2].item<float>(), 1.0f);

  // Feature 20: rows 3, 1, 0 → [8.0, 4.0, 2.0].
  const auto* f20 = as<const DenseTensor>(dictResult->get(20).get());
  EXPECT_FLOAT_EQ(f20->tensor()[0].item<float>(), 8.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[2].item<float>(), 2.0f);
}

TEST_F(DenseTensorEncoderTest, scalarDictMapDictionaryWithNulls) {
  // DICT format with a dictionary-wrapped MAP that has dictionary-level nulls.
  auto map = makeMapVector<int64_t, float>({
      {{10, 1.0f}, {20, 2.0f}},
      {{10, 3.0f}, {20, 4.0f}},
      {{10, 5.0f}, {20, 6.0f}},
  });

  // Dictionary with a null at position 1: {2, null, 0}.
  auto indices = makeIndices({2, 0, 0});
  auto dictNulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(dictNulls, indices, 3, map);

  auto meta = DenseFeature().dictOutput().featureIds({10, 20}).build();
  auto result = encode(dict, &meta);

  const auto* dictResult = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dictResult->size(), 2);

  // Feature 10: {5.0, null(→0), 1.0}. Position 1 is dict-null.
  const auto* f10 = as<const DenseMaskedTensor>(dictResult->get(10).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3}));
  EXPECT_FLOAT_EQ(f10->tensor()[0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2].item<float>(), 1.0f);
  EXPECT_TRUE(f10->mask()[0].item<bool>());
  EXPECT_FALSE(f10->mask()[1].item<bool>());
  EXPECT_TRUE(f10->mask()[2].item<bool>());

  // Feature 20: {6.0, null(→0), 2.0}. Position 1 is dict-null.
  const auto* f20 = as<const DenseMaskedTensor>(dictResult->get(20).get());
  EXPECT_FLOAT_EQ(f20->tensor()[0].item<float>(), 6.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[2].item<float>(), 2.0f);
  EXPECT_TRUE(f20->mask()[0].item<bool>());
  EXPECT_FALSE(f20->mask()[1].item<bool>());
  EXPECT_TRUE(f20->mask()[2].item<bool>());
}

// ---------------------------------------------------------------------------
// Dense EMBEDDING format: ROW<ARRAY<T>...> → per-feature [N, D] tensors.
// ---------------------------------------------------------------------------

TEST_F(DenseTensorEncoderTest, embeddingBasic) {
  auto row = makeRowVector(
      {"10", "20"},
      {
          makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}}),
          makeArrayVector<float>({{7.0f, 8.0f}, {9.0f, 10.0f}}),
      });

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .noMask()
                  .featureIds({10, 20})
                  .build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 2);

  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 3}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][2].item<float>(), 6.0f);

  const auto* f20 = as<const DenseTensor>(list->at(1).get());
  EXPECT_EQ(f20->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_FLOAT_EQ(f20->tensor()[0][0].item<float>(), 7.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1][1].item<float>(), 10.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingVariableLength) {
  auto row = makeRowVector(
      {"10"},
      {
          makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f}, {5.0f, 6.0f}}),
      });

  auto meta =
      DenseFeature().embedding().listOutput().noMask().featureIds({10}).build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);

  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 3}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][2].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][1].item<float>(), 6.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][2].item<float>(), 0.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingNullRows) {
  auto arrays =
      makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}});
  auto row = makeRowVector({"10"}, {arrays});

  auto indices = makeIndices({0, 2, 2});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, row);

  auto meta =
      DenseFeature().embedding().listOutput().noMask().featureIds({10}).build();
  auto result = encode(dict, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][1].item<float>(), 6.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingDictionaryVector) {
  auto arrays = makeArrayVector<float>(
      {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}});
  auto row = makeRowVector({"10"}, {arrays});

  auto indices = makeIndices({2, 0, 1});
  auto dict = wrapInDictionary(indices, row);

  auto meta =
      DenseFeature().embedding().listOutput().noMask().featureIds({10}).build();
  auto result = encode(dict, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 3}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 7.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][2].item<float>(), 9.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][2].item<float>(), 6.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingDictionaryArrayChild) {
  auto arrays = makeArrayVector<float>(
      {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}, {7.0f, 8.0f}});

  auto indices = makeIndices({3, 1, 0});
  auto dictArray = wrapInDictionary(indices, arrays);

  auto row = makeRowVector({"10"}, {dictArray});

  auto meta =
      DenseFeature().embedding().listOutput().noMask().featureIds({10}).build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 7.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 8.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][1].item<float>(), 2.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingSingle) {
  // EMBEDDING + SINGLE format: unwraps the single entry from DictTensor.
  auto row = makeRowVector(
      {"10"}, {makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}})});

  auto meta = DenseFeature()
                  .featureType(DenseFeatureType::EMBEDDING)
                  .singleOutput()
                  .noMask()
                  .featureIds({10})
                  .build();
  auto result = encode(row, &meta);

  // SINGLE unwraps the single entry from the list.
  const auto* noMask = as<const DenseTensor>(result.get());
  EXPECT_EQ(noMask->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_FLOAT_EQ(noMask->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(noMask->tensor()[1][1].item<float>(), 4.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingNoFeatureIds) {
  // No featureIds: positional indices used as keys.
  auto row = makeRowVector(
      {"a", "b"},
      {
          makeArrayVector<int32_t>({{10, 20}, {30, 40}}),
          makeArrayVector<int32_t>({{50}, {60}}),
      });

  auto meta = DenseFeature()
                  .featureType(DenseFeatureType::EMBEDDING)
                  .dictOutput()
                  .noMask()
                  .build();
  auto result = encode(row, &meta);

  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->size(), 2);

  // Feature 0 (child "a"): [2, 2].
  const auto* f0 = as<const DenseTensor>(dict->get(0).get());
  EXPECT_EQ(f0->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(f0->tensor()[0][0].item<int32_t>(), 10);
  EXPECT_EQ(f0->tensor()[1][1].item<int32_t>(), 40);

  // Feature 1 (child "b"): [2, 1].
  const auto* f1 = as<const DenseTensor>(dict->get(1).get());
  EXPECT_EQ(f1->tensor().sizes(), (std::vector<int64_t>{2, 1}));
  EXPECT_EQ(f1->tensor()[0][0].item<int32_t>(), 50);
}

TEST_F(DenseTensorEncoderTest, embeddingMissingFeature) {
  auto row = makeRowVector({"10"}, {makeArrayVector<float>({{1.0f}, {2.0f}})});

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .noMask()
                  .featureIds({10, 99})
                  .build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 2);

  // Feature 10 present: [2, 1].
  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 1}));

  // Feature 99 not in ROW: [2, 0].
  const auto* f99 = as<const DenseTensor>(list->at(1).get());
  EXPECT_EQ(f99->tensor().sizes(), (std::vector<int64_t>{2, 0}));
}

TEST_F(DenseTensorEncoderTest, embeddingCombinedNotSupported) {
  // EMBEDDING with COMBINED format should fail.
  auto row = makeRowVector({"10"}, {makeArrayVector<float>({{1.0f}})});

  auto meta = DenseFeature()
                  .combinedOutput()
                  .featureType(DenseFeatureType::EMBEDDING)
                  .noMask()
                  .featureIds({10})
                  .build();
  EXPECT_THROW(encode(row, &meta), Error);
}

// ---------------------------------------------------------------------------
// EMBEDDING with a presence mask. The mask marks copied source elements, not
// padded zeros, so a short row's tail and a null row are false. ADD_MASK also
// forces the zero-filled allocation, so padded positions must read 0.
// ---------------------------------------------------------------------------

TEST_F(DenseTensorEncoderTest, embeddingMaskUniform) {
  // Uniform width: the copy coalesces both rows into one run, so the mask fill
  // spans the whole [2, 2] block.
  auto row = makeRowVector(
      {"10"}, {makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}})});

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .addMask()
                  .featureIds({10})
                  .build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseMaskedTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 4.0f);
  EXPECT_EQ(f10->mask().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_TRUE(f10->mask()[0][0].item<bool>());
  EXPECT_TRUE(f10->mask()[0][1].item<bool>());
  EXPECT_TRUE(f10->mask()[1][0].item<bool>());
  EXPECT_TRUE(f10->mask()[1][1].item<bool>());
}

TEST_F(DenseTensorEncoderTest, embeddingMaskRagged) {
  // Ragged: row 1 is short, so its padded tail is zero and mask=false.
  auto row = makeRowVector(
      {"10"},
      {makeArrayVector<float>({{1.0f, 2.0f, 3.0f}, {4.0f}, {5.0f, 6.0f}})});

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .addMask()
                  .featureIds({10})
                  .build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseMaskedTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 3}));

  const std::vector<std::vector<float>> expectedData = {
      {1.0f, 2.0f, 3.0f}, {4.0f, 0.0f, 0.0f}, {5.0f, 6.0f, 0.0f}};
  const std::vector<std::vector<bool>> expectedMask = {
      {true, true, true}, {true, false, false}, {true, true, false}};
  for (int64_t r = 0; r < 3; ++r) {
    for (int64_t c = 0; c < 3; ++c) {
      EXPECT_FLOAT_EQ(f10->tensor()[r][c].item<float>(), expectedData[r][c])
          << "row " << r << " col " << c;
      EXPECT_EQ(f10->mask()[r][c].item<bool>(), expectedMask[r][c])
          << "row " << r << " col " << c;
    }
  }
}

TEST_F(DenseTensorEncoderTest, embeddingMaskNullRow) {
  // A null outer row is a gap: its whole output row stays zero with mask=false.
  auto arrays =
      makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}});
  auto row = makeRowVector({"10"}, {arrays});
  auto indices = makeIndices({0, 2, 2});
  auto nulls = makeNulls({false, true, false});
  auto dict = velox::BaseVector::wrapInDictionary(nulls, indices, 3, row);

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .addMask()
                  .featureIds({10})
                  .build();
  auto result = encode(dict, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseMaskedTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[2][0].item<float>(), 5.0f);
  EXPECT_TRUE(f10->mask()[0][0].item<bool>());
  EXPECT_FALSE(f10->mask()[1][0].item<bool>());
  EXPECT_FALSE(f10->mask()[1][1].item<bool>());
  EXPECT_TRUE(f10->mask()[2][0].item<bool>());
}

// ---------------------------------------------------------------------------
// EMBEDDING inputs that cannot take the bulk-memcpy path and must fall back to
// the per-element gather: null elements inside the arrays, dictionary-encoded
// elements, and bool (bit-packed in Velox).
// ---------------------------------------------------------------------------

TEST_F(DenseTensorEncoderTest, embeddingElementNulls) {
  // Null *elements* (not null rows): the gather skips them, leaving the zero
  // from the zero-filled allocation. This also forces at::zeros rather than
  // at::empty, so an unwritten position reading non-zero would be a bug.
  auto arrays = makeNullableArrayVector<float>(
      {{1.0f, std::nullopt, 3.0f}, {std::nullopt, 5.0f, 6.0f}});
  auto row = makeRowVector({"10"}, {arrays});

  auto meta =
      DenseFeature().embedding().listOutput().noMask().featureIds({10}).build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 3}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 0.0f); // null -> 0
  EXPECT_FLOAT_EQ(f10->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 0.0f); // null -> 0
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][2].item<float>(), 6.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingElementNullsWithMask) {
  // Null elements with a mask: only the copied positions are marked.
  auto arrays = makeNullableArrayVector<float>(
      {{1.0f, std::nullopt, 3.0f}, {4.0f, 5.0f, std::nullopt}});
  auto row = makeRowVector({"10"}, {arrays});

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .addMask()
                  .featureIds({10})
                  .build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseMaskedTensor>(list->at(0).get());
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][2].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][2].item<float>(), 0.0f);
  EXPECT_TRUE(f10->mask()[0][0].item<bool>());
  EXPECT_FALSE(f10->mask()[0][1].item<bool>());
  EXPECT_TRUE(f10->mask()[0][2].item<bool>());
  EXPECT_TRUE(f10->mask()[1][0].item<bool>());
  EXPECT_TRUE(f10->mask()[1][1].item<bool>());
  EXPECT_FALSE(f10->mask()[1][2].item<bool>());
}

TEST_F(DenseTensorEncoderTest, embeddingBool) {
  // Velox bit-packs booleans, so this cannot memcpy and must gather per
  // element.
  auto row = makeRowVector(
      {"10"},
      {makeArrayVector<bool>({{true, false, true}, {false, true, false}})});

  auto meta =
      DenseFeature().embedding().listOutput().noMask().featureIds({10}).build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().dtype(), at::kBool);
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 3}));
  EXPECT_TRUE(f10->tensor()[0][0].item<bool>());
  EXPECT_FALSE(f10->tensor()[0][1].item<bool>());
  EXPECT_TRUE(f10->tensor()[0][2].item<bool>());
  EXPECT_FALSE(f10->tensor()[1][0].item<bool>());
  EXPECT_TRUE(f10->tensor()[1][1].item<bool>());
  EXPECT_FALSE(f10->tensor()[1][2].item<bool>());
}

TEST_F(DenseTensorEncoderTest, embeddingBoolRagged) {
  // Bool + ragged: the padded tail must be false, not uninitialized.
  auto row = makeRowVector(
      {"10"}, {makeArrayVector<bool>({{true, true, true}, {true}})});

  auto meta =
      DenseFeature().embedding().listOutput().noMask().featureIds({10}).build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 3}));
  EXPECT_TRUE(f10->tensor()[0][0].item<bool>());
  EXPECT_TRUE(f10->tensor()[0][1].item<bool>());
  EXPECT_TRUE(f10->tensor()[0][2].item<bool>());
  EXPECT_TRUE(f10->tensor()[1][0].item<bool>());
  EXPECT_FALSE(f10->tensor()[1][1].item<bool>());
  EXPECT_FALSE(f10->tensor()[1][2].item<bool>());
}

TEST_F(DenseTensorEncoderTest, embeddingDictionaryElements) {
  // Dictionary-encoded ARRAY *elements* (not the array or the outer row):
  // element access must go through the index mapping, so the bulk copy is not
  // applicable and the gather path handles it.
  auto elements = makeFlatVector<float>({1.0f, 2.0f, 3.0f, 4.0f});
  auto elementIndices = makeIndices({3, 2, 1, 0});
  auto dictElements =
      velox::BaseVector::wrapInDictionary(nullptr, elementIndices, 4, elements);
  auto arrays = makeArrayVector({0, 2}, dictElements);
  auto row = makeRowVector({"10"}, {arrays});

  auto meta =
      DenseFeature().embedding().listOutput().noMask().featureIds({10}).build();
  auto result = encode(row, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 1);
  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  // Reversed by the dictionary: [4, 3] then [2, 1].
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 1.0f);
}

// ---------------------------------------------------------------------------
// EMBEDDING from a MAP input: entries are partitioned per feature, and a row
// missing a feature's key becomes a zero row for that feature.
// ---------------------------------------------------------------------------

TEST_F(DenseTensorEncoderTest, embeddingMap) {
  // MAP<int, ARRAY<float>>: two rows, each holding features 10 and 20.
  auto keys = makeFlatVector<int32_t>({10, 20, 10, 20});
  auto values = makeArrayVector<float>(
      {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}, {7.0f, 8.0f}});
  auto maps = makeMapVector({0, 2}, keys, values);

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .noMask()
                  .featureIds({10, 20})
                  .build();
  auto result = encode(maps, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 2);

  const auto* f10 = as<const DenseTensor>(list->at(0).get());
  EXPECT_EQ(f10->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_FLOAT_EQ(f10->tensor()[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[0][1].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(f10->tensor()[1][1].item<float>(), 6.0f);

  const auto* f20 = as<const DenseTensor>(list->at(1).get());
  EXPECT_FLOAT_EQ(f20->tensor()[0][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1][1].item<float>(), 8.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingMapMissingKeyIsZeroRow) {
  // Row 1 has no entry for feature 20, so feature 20's row 1 is a zero gap.
  auto keys = makeFlatVector<int32_t>({10, 20, 10});
  auto values =
      makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}});
  auto maps = makeMapVector({0, 2}, keys, values);

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .noMask()
                  .featureIds({10, 20})
                  .build();
  auto result = encode(maps, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 2);
  const auto* f20 = as<const DenseTensor>(list->at(1).get());
  EXPECT_EQ(f20->tensor().sizes(), (std::vector<int64_t>{2, 2}));
  EXPECT_FLOAT_EQ(f20->tensor()[0][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[0][1].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1][0].item<float>(), 0.0f);
  EXPECT_FLOAT_EQ(f20->tensor()[1][1].item<float>(), 0.0f);
}

TEST_F(DenseTensorEncoderTest, embeddingMapDuplicateKeyThrows) {
  // Row 0 has feature 10 twice; dense EMBEDDING rejects a repeated key.
  auto keys = makeFlatVector<int32_t>({10, 20, 10});
  auto values =
      makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}});
  auto maps = makeMapVector({0}, keys, values);

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .noMask()
                  .featureIds({10, 20})
                  .build();
  EXPECT_THROW(encode(maps, &meta), std::exception);
}

TEST_F(DenseTensorEncoderTest, embeddingMapFeatureWithNoEntriesIsZeroWide) {
  // No map has key 30, so feature 30 is a [2, 0] tensor.
  auto keys = makeFlatVector<int32_t>({10, 10});
  auto values = makeArrayVector<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  auto maps = makeMapVector({0, 1}, keys, values);

  auto meta = DenseFeature()
                  .embedding()
                  .listOutput()
                  .noMask()
                  .featureIds({10, 30})
                  .build();
  auto result = encode(maps, &meta);

  const auto* list = as<const ListTensor>(result.get());
  ASSERT_EQ(list->size(), 2);
  const auto* f30 = as<const DenseTensor>(list->at(1).get());
  EXPECT_EQ(f30->tensor().sizes(), (std::vector<int64_t>{2, 0}));
  EXPECT_EQ(f30->tensor().scalar_type(), at::kFloat);
}

// Feature IDs select a subset and reorder: ROW children named "10", "20", "30"
// but featureIds requests {30, 10} -- COMBINED tensor columns follow that
// order.
TEST_F(DenseTensorEncoderTest, featureIdReorder) {
  auto vector = makeRowVector(
      {"10", "20", "30"},
      {makeFlatVector<float>({1.0f, 2.0f}),
       makeFlatVector<float>({3.0f, 4.0f}),
       makeFlatVector<float>({5.0f, 6.0f})});
  auto meta = DenseFeature().combinedOutput().featureIds({30, 10}).build();
  auto result = encode(vector, &meta);
  const auto* dense = as<const DenseMaskedTensor>(result.get());
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 2);
  EXPECT_EQ(dense->tensor().size(1), 2);
  EXPECT_FLOAT_EQ(dense->tensor()[0][0].item<float>(), 5.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][0].item<float>(), 6.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[0][1].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(dense->tensor()[1][1].item<float>(), 2.0f);
}

// Top-level null ROW: a11 propagates encoding-level nulls into the mask.
TEST_F(DenseTensorEncoderTest, nullRow) {
  auto child1 = makeNullableFlatVector<int32_t>({1, 2, 3});
  auto child2 = makeNullableFlatVector<int32_t>({4, 5, 6});
  auto vector = makeRowVector({"1", "2"}, {child1, child2});
  vector->setNull(1, true);

  auto meta = DenseFeature().combinedOutput().featureIds({1, 2}).build();
  auto result = encode(vector, &meta);
  const auto* dense = as<const DenseMaskedTensor>(result.get());
  ASSERT_NE(dense, nullptr);
  EXPECT_EQ(dense->tensor().size(0), 3);
  EXPECT_EQ(dense->tensor().size(1), 2);
  EXPECT_FALSE(dense->mask()[1][0].item<bool>());
  EXPECT_FALSE(dense->mask()[1][1].item<bool>());
}

// ---------------------------------------------------------------------------
// Output-buffer contiguity checks (encode*Into family)
//
// The "Into" encoders write through raw data pointers and narrowed views that
// assume the caller's output buffer is contiguous. These tests confirm each
// entry point rejects a non-contiguous output buffer, and that a contiguous
// column-major buffer is still accepted (the encoder narrows non-contiguous
// views internally, which must not trip the check).
// ---------------------------------------------------------------------------

TEST_F(
    DenseTensorEncoderTest,
    encodeDenseIntoRejectsNonContiguousPrimitiveData) {
  auto vector = makeFlatVector<int32_t>({1, 2, 3});
  auto column = DenseFeature().build();
  const auto& enc = *column.encoding();
  const auto& dense = *enc.dense();

  // 1D view with stride 2 over a [3, 2] buffer -> non-contiguous.
  auto data = at::zeros({3, 2}, at::kInt).select(1, 0);
  ASSERT_FALSE(data.is_contiguous());

  EXPECT_THROW(
      detail::encodeDenseInto(
          vector, dense, FeatureSelection{}, data, nullptr, 0, 3, 0, 0),
      a11::Error);
}

TEST_F(
    DenseTensorEncoderTest,
    encodeDenseIntoRejectsNonContiguousPrimitiveMask) {
  auto vector = makeFlatVector<int32_t>({1, 2, 3});
  auto column = DenseFeature().addMask().build();
  const auto& enc = *column.encoding();
  const auto& dense = *enc.dense();

  auto data = at::zeros({3}, at::kInt);
  auto mask = at::zeros({3, 2}, at::kBool).select(1, 0);
  ASSERT_TRUE(data.is_contiguous());
  ASSERT_FALSE(mask.is_contiguous());

  EXPECT_THROW(
      detail::encodeDenseInto(
          vector, dense, FeatureSelection{}, data, &mask, 0, 3, 0, 0),
      a11::Error);
}

TEST_F(DenseTensorEncoderTest, encodeDenseIntoRejectsNonContiguousRowData) {
  auto vector = makeRowVector(
      {"a", "b"},
      {makeFlatVector<float>({1.0f, 2.0f}),
       makeFlatVector<float>({3.0f, 4.0f})});
  auto column = DenseFeature().combinedOutput().build();
  const auto& enc = *column.encoding();
  const auto& dense = *enc.dense();

  // [2, 2] transposed -> non-contiguous.
  auto data = at::zeros({2, 2}, at::kFloat).transpose(0, 1);
  ASSERT_FALSE(data.is_contiguous());

  EXPECT_THROW(
      detail::encodeDenseInto(
          vector, dense, FeatureSelection{}, data, nullptr, 0, 2, 0, 0),
      a11::Error);
}

TEST_F(DenseTensorEncoderTest, encodeDenseIntoRejectsNonContiguousMapData) {
  auto vector = makeMapVector<int32_t, float>(
      {{{10, 1.0f}, {20, 2.0f}}, {{10, 3.0f}, {20, 4.0f}}});
  auto column = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  const auto& enc = *column.encoding();
  const auto& dense = *enc.dense();
  auto featureIds = FeatureSelection::fromColumn(column);

  auto data = at::zeros({2, 2}, at::kFloat).transpose(0, 1);
  ASSERT_FALSE(data.is_contiguous());

  EXPECT_THROW(
      detail::encodeDenseInto(
          vector, dense, featureIds, data, nullptr, 0, 2, 0, 0),
      a11::Error);
}

TEST_F(DenseTensorEncoderTest, encodeDenseIntoRejectsValueType) {
  // A SCALAR leaf writes its input's type, so the pre-allocated entry point
  // refuses a declared valueType as encode() does, for a caller that reaches
  // it directly.
  auto vector = makeFlatVector<float>({1.0f, 2.0f});
  auto column = DenseFeature().noMask().valueType(TensorDtype::FLOAT64).build();
  auto data = at::empty({2}, at::kFloat);

  try {
    detail::encodeDenseInto(
        vector,
        *column.encoding()->dense(),
        FeatureSelection{},
        data,
        nullptr,
        0,
        2,
        0,
        0);
    ADD_FAILURE() << "expected the declared valueType to be refused";
  } catch (const a11::Error& error) {
    EXPECT_NE(
        std::string_view(error.what())
            .find("valueType=FLOAT64 is not supported on dense SCALAR"),
        std::string_view::npos)
        << "message was: " << error.what();
  }
}

TEST_F(DenseTensorEncoderTest, encodeDenseMapIntoRejectsNonContiguousData) {
  // Directly exercises the multi-range detail::encodeDenseMapInto overload,
  // which FeatureGroupEncoder calls without going through the public entry
  // point.
  auto vector = makeMapVector<int32_t, float>(
      {{{10, 1.0f}, {20, 2.0f}}, {{10, 3.0f}, {20, 4.0f}}});
  auto column = DenseFeature().combinedOutput().featureIds({10, 20}).build();
  const auto& enc = *column.encoding();
  const auto& dense = *enc.dense();
  auto featureIds = FeatureSelection::fromColumn(column);

  detail::MapInputStream mapInputStream(*vector);
  auto data = at::zeros({2, 2}, at::kFloat).transpose(0, 1);
  ASSERT_FALSE(data.is_contiguous());
  detail::VectorRange range{0, 2};

  EXPECT_THROW(
      detail::encodeDenseMapInto(
          mapInputStream,
          dense,
          featureIds,
          data,
          nullptr,
          std::span<const detail::VectorRange>{&range, 1},
          /*batchDimension=*/0),
      a11::Error);
}

TEST_F(DenseTensorEncoderTest, encodeDenseIntoAcceptsContiguousColumnMajorMap) {
  // Column-major encoding narrows non-contiguous views from the (contiguous)
  // original buffer; the check must accept the original and not fire on the
  // internal slices.
  auto vector = makeMapVector<int32_t, float>(
      {{{10, 1.0f}, {20, 2.0f}}, {{10, 3.0f}, {20, 4.0f}}});
  auto column = DenseFeature()
                    .combinedOutput()
                    .featureIds({10, 20})
                    .columnMajor()
                    .build();
  const auto& enc = *column.encoding();
  const auto& dense = *enc.dense();
  auto featureIds = FeatureSelection::fromColumn(column);

  // Column-major layout is [F, N] = [2, 2]; a fresh buffer is contiguous.
  auto data = at::zeros({2, 2}, at::kFloat);
  ASSERT_TRUE(data.is_contiguous());

  detail::encodeDenseInto(
      vector,
      dense,
      featureIds,
      data,
      /*mask=*/nullptr,
      /*inputOffset=*/0,
      /*inputLength=*/2,
      /*outputOffset=*/0,
      /*batchDimension=*/1);

  // Feature 10 -> row 0: [1.0, 3.0]; feature 20 -> row 1: [2.0, 4.0].
  EXPECT_FLOAT_EQ(data[0][0].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(data[0][1].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(data[1][0].item<float>(), 2.0f);
  EXPECT_FLOAT_EQ(data[1][1].item<float>(), 4.0f);
}

TEST_F(DenseTensorEncoderTest, densePrimitiveRejectsRangesPastInput) {
  // The kernel reads only as far as the ranges reach, so ranges that pass the
  // input are rejected up front rather than read out of bounds. The output
  // takes one row per position the ranges cover, so it cannot fall short.
  auto vector = makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4});
  velox::DecodedVector decoded(*vector);
  const auto encodeRanges = [&](std::vector<detail::VectorRange> ranges) {
    return detail::encodeDensePrimitive(
        NullHandling::ADD_MASK,
        decoded,
        detail::RowRangesView::implicitOutputRows(ranges));
  };

  // Overlapping ranges in any order are fine.
  auto tensor = encodeRanges({{2, 2}, {0, 3}});
  const auto* dense = as<const DenseMaskedTensor>(tensor.get());
  EXPECT_TRUE(dense->tensor().equal(at::tensor({3, 4, 1, 0, 3}, at::kLong)));
  EXPECT_TRUE(dense->mask().equal(
      at::tensor({1, 1, 1, 0, 1}, at::kLong).to(at::kBool)));

  EXPECT_THROW(encodeRanges({{3, 2}}), Error);
}

// SKIP would compact nulls away, which only the jagged encoder can do since
// the boundaries move with the values; the primitive encoder keeps every slot.
TEST_F(DenseTensorEncoderTest, densePrimitiveRejectsSkip) {
  auto vector = makeNullableFlatVector<int64_t>({1, std::nullopt, 3});
  velox::DecodedVector decoded(*vector);
  const std::vector<detail::VectorRange> ranges{{0, 3}};

  EXPECT_THROW(
      detail::encodeDensePrimitive(
          NullHandling::SKIP,
          decoded,
          detail::RowRangesView::implicitOutputRows(ranges)),
      Error);
}

// The streaming writer places explicit rows with absent ones the same way the
// one-shot encoder does, at its output offset and nowhere else.
TEST_F(DenseTensorEncoderTest, densePrimitiveIntoMatchesOneShotWithAbsentRows) {
  auto vector = makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4});
  detail::RowRanges rows;
  rows.reset(5);
  rows.push_back(0, {0, 1});
  rows.push_back(1, {1, 1});
  rows.push_back(3, {3, 1});

  velox::DecodedVector decoded(*vector);
  const auto oneShot =
      detail::encodeDensePrimitive(NullHandling::ADD_MASK, decoded, rows);
  const auto* expected = as<const DenseMaskedTensor>(oneShot.get());

  // Positions outside [2, 7) keep their sentinel.
  auto data = at::full({8}, -1, at::kLong);
  auto mask = at::ones({8}, at::kBool);
  detail::InputStream inputStream;
  inputStream.reset(vector.get());
  detail::encodeDensePrimitiveInto(inputStream, data, &mask, rows, 2);

  EXPECT_TRUE(data.slice(0, 2, 7).equal(expected->tensor()));
  EXPECT_TRUE(mask.slice(0, 2, 7).equal(expected->mask()));
  EXPECT_TRUE(data.slice(0, 0, 2).equal(at::full({2}, -1, at::kLong)));
  EXPECT_TRUE(data.slice(0, 7, 8).equal(at::full({1}, -1, at::kLong)));
}

TEST_F(DenseTensorEncoderTest, encodeDenseIntoResolvesDescriptorNames) {
  // detail::encodeDenseInto() reaches encodeDenseRowInto(), the pre-allocated
  // dense path, which selects ROW children by feature id -- so it too must
  // resolve descriptor-named children through featureNameToId rather than
  // parsing the name as an integer.
  auto vector = makeRowVector(
      {std::string(kDescWidget), std::string(kDescGadget)},
      {
          makeFlatVector<float>({1.0f, 2.0f}),
          makeFlatVector<float>({3.0f, 4.0f}),
      });
  auto column = DenseFeature()
                    .combinedOutput()
                    .noMask()
                    .featureIds({7002, 7001})
                    .featureNameToId({{kDescWidget, 7001}, {kDescGadget, 7002}})
                    .build();
  const auto& dense = *column.encoding()->dense();
  auto featureIds = FeatureSelection::fromColumn(column);

  auto data = at::zeros({2, 2}, at::kFloat);
  detail::encodeDenseInto(
      vector,
      dense,
      featureIds,
      data,
      /*mask=*/nullptr,
      /*inputOffset=*/0,
      /*inputLength=*/2,
      /*outputOffset=*/0,
      /*batchDimension=*/0);

  // featureIds drives column order: column 0 = 7002 (gadget), 1 = 7001.
  EXPECT_FLOAT_EQ(data[0][0].item<float>(), 3.0f);
  EXPECT_FLOAT_EQ(data[0][1].item<float>(), 1.0f);
  EXPECT_FLOAT_EQ(data[1][0].item<float>(), 4.0f);
  EXPECT_FLOAT_EQ(data[1][1].item<float>(), 2.0f);
}

// The tiled row-major path only engages above a size floor (>= 64 output
// columns, >= 128 rows), which every other test in this file is far below --
// the fuzzers use at most 5 children and 64 rows. Without a case this large,
// the tiled kernel is never executed and a green suite says nothing about it.
// The tiled row-major path only engages above a size floor (>= 64 output
// columns, >= 128 rows). Every other test in this file is far below it -- the
// fuzzers use at most 5 children and 64 rows -- so without these cases the
// tiled kernel never executes and a green suite says nothing about it.
//
// The shape matrix is deliberate rather than fuzzed: the interesting values
// are the gate boundary and the tile edges (exact multiples vs one-off), which
// random sampling would reach only by luck. `cols`/`rows` here are exact,
// since featureIds carries no unmatched entry that would shift the column
// count off the boundary being tested.
TEST_F(DenseTensorEncoderTest, tiledPathShapeMatrix) {
  // Mixes the three column shapes the staging path branches on: clean,
  // all-null (memset), and sparsely null (memcpy + patch).
  auto isNull = [](int64_t c, int64_t r) {
    if (c % 3 == 1) {
      return true;
    }
    if (c % 3 == 2) {
      return (r % 7) == 0;
    }
    return false;
  };

  auto runShape = [&](auto sample,
                      int64_t numCols,
                      int64_t numRows,
                      bool withMask) {
    using T = decltype(sample);
    SCOPED_TRACE(
        fmt::format(
            "cols={} rows={} mask={} dtype={}",
            numCols,
            numRows,
            withMask,
            sizeof(T) == 4 && std::is_same_v<T, float> ? "float" : "int32"));

    std::vector<std::string> names;
    std::vector<velox::VectorPtr> children;
    std::vector<int64_t> ids;
    for (int64_t c = 0; c < numCols; ++c) {
      names.push_back(std::to_string(c));
      ids.push_back(c);
      children.push_back(
          makeFlatVector<T>(
              numRows,
              [c](auto r) { return static_cast<T>(c * 1000 + r); },
              [c, &isNull](auto r) { return isNull(c, r); }));
    }

    auto vector = makeRowVector(names, children);
    auto builder = DenseFeature().combinedOutput().featureIds(ids);
    // The default is ADD_MASK, so the unmasked case needs an explicit
    // noMask() rather than just omitting addMask().
    if (withMask) {
      builder.addMask();
    } else {
      builder.noMask();
    }
    auto meta = builder.build();
    auto result = encode(vector, &meta);

    at::Tensor data;
    at::Tensor mask;
    if (withMask) {
      auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
      ASSERT_NE(dense, nullptr);
      data = dense->tensor();
      mask = dense->mask();
    } else {
      auto dense = std::dynamic_pointer_cast<const DenseTensor>(result);
      ASSERT_NE(dense, nullptr);
      data = dense->tensor();
    }
    ASSERT_EQ(data.size(0), numRows);
    ASSERT_EQ(data.size(1), numCols);

    auto dataAcc = data.accessor<T, 2>();
    int64_t dataMismatches = 0;
    int64_t maskMismatches = 0;
    for (int64_t r = 0; r < numRows; ++r) {
      for (int64_t c = 0; c < numCols; ++c) {
        const bool wantNull = isNull(c, r);
        const T want = wantNull ? T{0} : static_cast<T>(c * 1000 + r);
        if (dataAcc[r][c] != want) {
          ++dataMismatches;
        }
      }
    }
    if (withMask) {
      auto maskAcc = mask.accessor<bool, 2>();
      for (int64_t r = 0; r < numRows; ++r) {
        for (int64_t c = 0; c < numCols; ++c) {
          if (maskAcc[r][c] != !isNull(c, r)) {
            ++maskMismatches;
          }
        }
      }
    }
    EXPECT_EQ(dataMismatches, 0);
    EXPECT_EQ(maskMismatches, 0);
  };

  // 63 is just under the column floor (fallback); 64 is exactly one tile
  // block; 65 leaves a 1-wide ragged edge; 129 spans two blocks plus one.
  // Rows likewise straddle the 128-row floor and a two-block shape.
  for (int64_t numCols : {63, 64, 65, 129}) {
    for (int64_t numRows : {127, 128, 129, 257}) {
      for (bool withMask : {true, false}) {
        runShape(float{}, numCols, numRows, withMask);
        runShape(int32_t{}, numCols, numRows, withMask);
      }
    }
  }
}

// A requested feature with no matching child, at a tiled size, so the
// "no source column" path is staged as an all-null column rather than
// inherited from a zeroed allocation.
TEST_F(DenseTensorEncoderTest, tiledPathUnsourcedFeature) {
  constexpr int64_t kRows = 200;
  constexpr int64_t kCols = 100;

  std::vector<std::string> names;
  std::vector<velox::VectorPtr> children;
  std::vector<int64_t> ids;
  for (int64_t c = 0; c < kCols; ++c) {
    names.push_back(std::to_string(c));
    ids.push_back(c);
    children.push_back(makeFlatVector<float>(kRows, [c](auto r) {
      return static_cast<float>(c * 1000 + r);
    }));
  }
  ids.push_back(999);

  auto vector = makeRowVector(names, children);
  auto meta = DenseFeature().combinedOutput().featureIds(ids).addMask().build();
  auto result = encode(vector, &meta);

  auto dense = std::dynamic_pointer_cast<const DenseMaskedTensor>(result);
  ASSERT_NE(dense, nullptr);
  ASSERT_EQ(dense->tensor().size(1), kCols + 1);

  auto data = dense->tensor().accessor<float, 2>();
  auto maskAcc = dense->mask().accessor<bool, 2>();
  int64_t mismatches = 0;
  for (int64_t r = 0; r < kRows; ++r) {
    if (data[r][kCols] != 0.0f || maskAcc[r][kCols]) {
      ++mismatches;
    }
    if (data[r][0] != static_cast<float>(r)) {
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0);
}

} // namespace facebook::a11::encoder
