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

#include <memory>
#include <span>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/StartEndOffsetTensor.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

const auto kShape = JAGGED(DENSE_MASKED(1, 0));

TensorPtr makeDenseValues(at::Tensor tensor) {
  auto mask = at::ones_like(tensor, at::kBool);
  return std::make_shared<DenseMaskedTensor>(
      std::move(tensor), std::move(mask), 0);
}

TEST(JaggedTensorTest, construction) {
  auto rawValues = at::tensor({10, 20, 30, 40, 50}, at::kLong);
  auto values = makeDenseValues(rawValues);
  auto offsets = at::tensor({0, 2}, at::kInt);
  JaggedTensor jagged(kShape, values, offsets);

  EXPECT_EQ(jagged.values(), values);
  EXPECT_TRUE(jagged.offsets().equal(offsets));
}

TEST(JaggedTensorTest, shapeIsJaggedShape) {
  auto valuesShape = DENSE_MASKED(1, 0);
  auto shape = JAGGED(valuesShape);
  auto values = makeDenseValues(at::tensor({1.0f, 2.0f, 3.0f}));
  auto offsets = at::tensor({0, 1}, at::kInt);
  JaggedTensor jagged(shape, values, offsets);

  const auto* jaggedShape = as<const JaggedShape>(jagged.shape().get());
  EXPECT_EQ(jaggedShape->childAt(0), valuesShape);
}

TEST(JaggedTensorTest, differentDtypes) {
  auto offsets = at::tensor({0}, at::kInt);

  auto intValues = makeDenseValues(at::tensor({1, 2, 3}, at::kInt));
  JaggedTensor intJagged(kShape, intValues, offsets);
  const auto* intDense = as<const DenseMaskedTensor>(intJagged.values().get());
  EXPECT_EQ(intDense->tensor().scalar_type(), at::kInt);

  auto floatValues = makeDenseValues(at::tensor({1.0f, 2.0f, 3.0f}));
  JaggedTensor floatJagged(kShape, floatValues, offsets);
  const auto* floatDense =
      as<const DenseMaskedTensor>(floatJagged.values().get());
  EXPECT_EQ(floatDense->tensor().scalar_type(), at::kFloat);

  auto longValues = makeDenseValues(at::tensor({1L, 2L, 3L}, at::kLong));
  JaggedTensor longJagged(kShape, longValues, offsets);
  const auto* longDense =
      as<const DenseMaskedTensor>(longJagged.values().get());
  EXPECT_EQ(longDense->tensor().scalar_type(), at::kLong);
}

TEST(JaggedTensorTest, cat) {
  auto values1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto offsets1 = at::tensor({0, 1}, at::kInt);
  auto jagged1 = std::make_shared<JaggedTensor>(kShape, values1, offsets1);

  auto values2 = makeDenseValues(at::tensor({40, 50}, at::kLong));
  auto offsets2 = at::tensor({0, 0}, at::kInt);
  auto jagged2 = std::make_shared<JaggedTensor>(kShape, values2, offsets2);

  auto result = jagged1->cat(jagged2);
  const auto* resultJagged = as<const JaggedTensor>(result.get());

  const auto* resultValues =
      as<const DenseMaskedTensor>(resultJagged->values().get());

  auto expectedValues = at::tensor({10, 20, 30, 40, 50}, at::kLong);
  auto expectedOffsets = at::tensor({0, 1, 3, 3}, at::kInt);
  EXPECT_TRUE(resultValues->tensor().equal(expectedValues));
  EXPECT_TRUE(resultJagged->offsets().equal(expectedOffsets));
}

TEST(JaggedTensorTest, acceptsInt64Offsets) {
  auto values = makeDenseValues(at::tensor({1.0f, 2.0f, 3.0f}));
  auto offsets = at::tensor({0}, at::kLong);

  EXPECT_NO_THROW(JaggedTensor(kShape, values, offsets));
}

TEST(JaggedTensorTest, rejectsNonIntegerOffsets) {
  auto values = makeDenseValues(at::tensor({1.0f, 2.0f, 3.0f}));
  auto offsets = at::tensor({0.0f}, at::kFloat);

  EXPECT_THROW(JaggedTensor(kShape, values, offsets), a11::Error);
}

TEST(JaggedTensorTest, emptyOffsetsIsEmptyBatch) {
  auto values = makeDenseValues(at::zeros({0}, at::kFloat));
  auto offsets = at::zeros({0}, at::kInt);

  JaggedTensor jagged(kShape, values, offsets);
  EXPECT_EQ(jagged.offsets().size(0), 0);
}

TEST(JaggedTensorTest, nullValuesThrows) {
  auto offsets = at::tensor({0}, at::kInt);

  EXPECT_THROW(JaggedTensor(kShape, nullptr, offsets), a11::Error);
}

// A tensor the encoder built as Lengths (a column whose metadata carries
// BoundaryRepr::LENGTHS_*) reports that representation and hands the buffer
// back from offsets_to_lengths() untouched.  APIs that specifically require
// offsets still reject it, while slice() uses the lengths directly.
TEST(JaggedTensorTest, lengthsReprSupportsSliceWithoutExposingOffsets) {
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 2}, at::kLong);
  JaggedTensor jagged(values, lengths, JaggedRepr::Lengths);

  EXPECT_EQ(jagged.repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(jagged.boundaries().equal(lengths));

  // Already lengths: returned as-is, sharing storage -- no conversion pass and
  // no allocation.
  const auto asLengths = jagged.offsets_to_lengths();
  EXPECT_TRUE(asLengths.equal(lengths));
  EXPECT_EQ(asLengths.data_ptr(), jagged.boundaries().data_ptr());

  EXPECT_THROW(jagged.offsets(), a11::Error);

  const auto sliced = jagged.slice(1, 2);
  const auto* slicedJagged = as<const JaggedTensor>(sliced.get());
  EXPECT_EQ(slicedJagged->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(slicedJagged->lengths().equal(at::tensor({1, 2}, at::kLong)));
  const auto* slicedValues =
      as<const DenseMaskedTensor>(slicedJagged->values().get());
  EXPECT_TRUE(
      slicedValues->tensor().equal(at::tensor({30, 40, 50}, at::kLong)));

  // cat() is not an offset consumer: it only requires every input to agree, so
  // two lengths tensors concatenate (per-row counts, no shift).
  TensorPtr other =
      std::make_shared<JaggedTensor>(values, lengths, JaggedRepr::Lengths);
  auto catted = jagged.cat(other);
  EXPECT_EQ(as<const JaggedTensor>(catted.get())->repr(), JaggedRepr::Lengths);
}

// materializeTensorWithOptions() builds a placement copy (pinned memory, in
// production) as `slice(0, 0)->cat(*this)`. That has to work for a lengths
// column too, which means the empty slice must be permitted AND must carry the
// representation forward -- cat() rejects inputs whose reprs disagree.
TEST(JaggedTensorTest, emptySliceOfLengthsRoundTripsThroughCat) {
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 1, 2}, at::kInt);
  auto jagged =
      std::make_shared<JaggedTensor>(values, lengths, JaggedRepr::Lengths);

  auto empty = jagged->slice(0, 0);
  const auto* emptyJagged = as<const JaggedTensor>(empty.get());
  ASSERT_NE(emptyJagged, nullptr);
  EXPECT_EQ(emptyJagged->repr(), JaggedRepr::Lengths);
  EXPECT_EQ(emptyJagged->batchSize(), 0);

  // The cat() the placement copy performs: reprs agree, so it is accepted and
  // the lengths survive unchanged.
  auto materialized = empty->cat(jagged);
  const auto* result = as<const JaggedTensor>(materialized.get());
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(result->offsets_to_lengths().equal(lengths));

  auto sliced = jagged->slice(0, 2);
  const auto* slicedJagged = as<const JaggedTensor>(sliced.get());
  EXPECT_EQ(slicedJagged->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(slicedJagged->lengths().equal(at::tensor({2, 1}, at::kInt)));
  const auto* slicedValues =
      as<const DenseMaskedTensor>(slicedJagged->values().get());
  EXPECT_TRUE(
      slicedValues->tensor().equal(at::tensor({10, 20, 30}, at::kLong)));
}

TEST(JaggedTensorTest, constructionInferredShape) {
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 2}, at::kInt);
  JaggedTensor jagged(values, offsets);

  EXPECT_EQ(jagged.values(), values);
  EXPECT_TRUE(jagged.offsets().equal(offsets));

  const auto* jaggedShape = as<const JaggedShape>(jagged.shape().get());

  const auto* denseChild =
      as<const DenseMaskedShape>(jaggedShape->childAt(0).get());
  EXPECT_EQ(denseChild->numDimensions(), 1);
  EXPECT_EQ(denseChild->batchDimension(), 0);
}

TEST(JaggedTensorTest, emptyBatch) {
  auto values = makeDenseValues(at::zeros({0}, at::kLong));
  auto offsets = at::zeros({0}, at::kInt);
  JaggedTensor jagged(kShape, values, offsets);

  const auto* denseValues = as<const DenseMaskedTensor>(jagged.values().get());
  EXPECT_EQ(denseValues->tensor().size(0), 0);
  EXPECT_EQ(jagged.offsets().size(0), 0);
}

// offsets_to_lengths() has two paths.  When the producer encoded lengths --
// a column whose metadata carries BoundaryRepr::LENGTHS_* -- it hands the
// stored buffer straight back, which is the optimization; these first tests
// pin that no-op across buffer shapes.  Otherwise it derives, covered by the
// offsets_to_lengthsDerives* tests below.  The encoder's own in-place writer
// is checked end-to-end, at every nesting level, by
// SequenceFeatureEncoderTest.encodeSequenceEventMapAsLengths.

TEST(JaggedTensorTest, offsets_to_lengths) {
  // 3 rows: row 0 has 2 values, row 1 has 3, row 2 has 0.
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 3, 0}, at::kInt);
  JaggedTensor jagged(values, lengths, JaggedRepr::Lengths);

  EXPECT_TRUE(jagged.offsets_to_lengths().equal(lengths));
}

TEST(JaggedTensorTest, offsets_to_lengths2D) {
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({2, 3, 0}, at::kInt).reshape({1, 3});
  JaggedTensor jagged(values, lengths, JaggedRepr::Lengths);

  const auto& actual = jagged.offsets_to_lengths();
  EXPECT_EQ(actual.dim(), 2);
  EXPECT_TRUE(actual.equal(lengths));
}

TEST(JaggedTensorTest, offsets_to_lengthsSingleRow) {
  auto values = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  auto lengths = at::tensor({3}, at::kInt);
  JaggedTensor jagged(values, lengths, JaggedRepr::Lengths);

  EXPECT_TRUE(jagged.offsets_to_lengths().equal(lengths));
}

TEST(JaggedTensorTest, offsets_to_lengthsEmptyBatch) {
  auto values = makeDenseValues(at::zeros({0}, at::kLong));
  auto lengths = at::zeros({0}, at::kInt);
  JaggedTensor jagged(kShape, values, lengths, JaggedRepr::Lengths);

  EXPECT_EQ(jagged.offsets_to_lengths().size(0), 0);
}

TEST(JaggedTensorTest, offsets_to_lengthsAllEmpty) {
  // 3 rows, all with 0 values.
  auto values = makeDenseValues(at::zeros({0}, at::kLong));
  auto lengths = at::tensor({0, 0, 0}, at::kInt);
  JaggedTensor jagged(kShape, values, lengths, JaggedRepr::Lengths);

  EXPECT_TRUE(jagged.offsets_to_lengths().equal(lengths));
}

// The Offsets path: nothing was encoded as lengths, so offsets_to_lengths()
// derives them.  The derivation writes a FRESH buffer -- offsets_ keeps its
// values and repr() keeps reporting Offsets -- which is what makes it safe for
// a consumer to call on a tensor it does not own.
TEST(JaggedTensorTest, offsets_to_lengthsDerivesFromOffsets) {
  // 3 rows over 5 values: row 0 has 2, row 1 has 3, row 2 has 0.
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 2, 5}, at::kInt);
  JaggedTensor jagged(values, offsets);

  EXPECT_EQ(jagged.repr(), JaggedRepr::Offsets);
  EXPECT_TRUE(
      jagged.offsets_to_lengths().equal(at::tensor({2, 3, 0}, at::kInt)));
  // Derived into a new buffer; the offsets are untouched.
  EXPECT_TRUE(jagged.offsets().equal(offsets));
  EXPECT_NE(
      jagged.offsets_to_lengths().data_ptr(), jagged.offsets().data_ptr());
}

TEST(JaggedTensorTest, offsets_to_lengthsDerives2D) {
  // 2 features x 3 rows. Feature 0 closes against feature 1's first offset,
  // feature 1 against the total value count.
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 1, 2, 3, 3, 4}, at::kInt).reshape({2, 3});
  JaggedTensor jagged(kShape, values, offsets);

  auto expected = at::tensor({1, 1, 1, 0, 1, 1}, at::kInt).reshape({2, 3});
  EXPECT_TRUE(jagged.offsets_to_lengths().equal(expected));
}

TEST(JaggedTensorTest, offsets_to_lengthsDerivesSingleRow) {
  auto values = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  JaggedTensor jagged(values, at::tensor({0}, at::kInt));

  EXPECT_TRUE(jagged.offsets_to_lengths().equal(at::tensor({3}, at::kInt)));
}

TEST(JaggedTensorTest, offsets_to_lengthsDerivesEmptyBatch) {
  auto values = makeDenseValues(at::zeros({0}, at::kLong));
  JaggedTensor jagged(kShape, values, at::zeros({0}, at::kInt));

  EXPECT_EQ(jagged.offsets_to_lengths().size(0), 0);
}

TEST(JaggedTensorTest, offsets_to_lengthsDerivesAllEmpty) {
  // 3 rows, every one empty.
  auto values = makeDenseValues(at::zeros({0}, at::kLong));
  JaggedTensor jagged(kShape, values, at::zeros({3}, at::kInt));

  EXPECT_TRUE(
      jagged.offsets_to_lengths().equal(at::tensor({0, 0, 0}, at::kInt)));
}

TEST(JaggedTensorTest, reprIsFixedAtConstruction) {
  // The producer chooses the representation; nothing converts afterwards.
  const auto vals = at::tensor({10, 20, 30, 40, 50}, at::kLong);
  const auto boundaries = at::tensor({0, 2, 5}, at::kInt);

  JaggedTensor offsetsTensor(makeDenseValues(vals.clone()), boundaries.clone());
  EXPECT_EQ(offsetsTensor.repr(), JaggedRepr::Offsets);
  EXPECT_TRUE(offsetsTensor.offsets().equal(boundaries));
  EXPECT_TRUE(offsetsTensor.boundaries().equal(boundaries));

  const auto lengths = at::tensor({2, 3, 0}, at::kInt);
  JaggedTensor lengthsTensor(
      makeDenseValues(vals.clone()), lengths.clone(), JaggedRepr::Lengths);
  EXPECT_EQ(lengthsTensor.repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(lengthsTensor.offsets_to_lengths().equal(lengths));
  EXPECT_TRUE(lengthsTensor.boundaries().equal(lengths));
}

TEST(JaggedTensorTest, catRequiresMatchingBoundaries) {
  auto makeJagged = [](const std::vector<int32_t>& bounds,
                       const std::vector<int64_t>& values,
                       JaggedRepr repr) {
    return std::make_shared<JaggedTensor>(
        makeDenseValues(at::tensor(values, at::kLong)),
        at::tensor(bounds, at::kInt),
        repr);
  };

  // Lengths concatenate as-is -- no shift, since they are per-row counts.
  auto lhs = makeJagged({2, 1}, {1, 2, 3}, JaggedRepr::Lengths);
  auto rhs = makeJagged({3}, {4, 5, 6}, JaggedRepr::Lengths);
  std::vector<TensorPtr> rest{rhs};
  auto catted = lhs->cat(std::span<const TensorPtr>(rest));
  const auto* jagged = as<const JaggedTensor>(catted.get());
  EXPECT_EQ(jagged->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(
      jagged->offsets_to_lengths().equal(at::tensor({2, 1, 3}, at::kInt)));

  // Mixing representations is rejected rather than silently concatenated.
  auto offsetsRhs = makeJagged({0}, {4, 5, 6}, JaggedRepr::Offsets);
  std::vector<TensorPtr> mixed{offsetsRhs};
  EXPECT_THROW((void)lhs->cat(std::span<const TensorPtr>(mixed)), a11::Error);
}

TEST(JaggedTensorTest, catSpan) {
  auto v1 = makeDenseValues(at::tensor({10, 20}, at::kLong));
  auto s1 =
      std::make_shared<JaggedTensor>(kShape, v1, at::tensor({0}, at::kInt));

  auto v2 = makeDenseValues(at::tensor({30}, at::kLong));
  auto s2 =
      std::make_shared<JaggedTensor>(kShape, v2, at::tensor({0}, at::kInt));

  auto v3 = makeDenseValues(at::tensor({40, 50}, at::kLong));
  auto s3 =
      std::make_shared<JaggedTensor>(kShape, v3, at::tensor({0, 1}, at::kInt));

  std::vector<TensorPtr> others = {s2, s3};
  auto result = s1->cat(std::span<const TensorPtr>(others));
  const auto* rs = as<const JaggedTensor>(result.get());
  EXPECT_EQ(rs->batchSize(), 4);

  const auto* rv = as<const DenseMaskedTensor>(rs->values().get());
  EXPECT_TRUE(rv->tensor().equal(at::tensor({10, 20, 30, 40, 50}, at::kLong)));
}

// 2D offsets tests.

TEST(JaggedTensorTest, construction2D) {
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 2, 5}, at::kInt).reshape({1, 3});
  JaggedTensor jagged(values, offsets);

  EXPECT_EQ(jagged.batchSize(), 3);
  EXPECT_EQ(jagged.numFeatures(), 1);
  // 2D in -> 2D out
  EXPECT_EQ(jagged.offsets().dim(), 2);
  EXPECT_TRUE(jagged.offsets().equal(offsets));
}

TEST(JaggedTensorTest, zeroFeature2DPreservesBatchThroughCatAndSlice) {
  auto values1 = std::make_shared<DenseTensor>(at::empty({0}, at::kLong), 0);
  auto jagged1 =
      std::make_shared<JaggedTensor>(values1, at::zeros({0, 3}, at::kInt));

  EXPECT_EQ(jagged1->numFeatures(), 0);
  EXPECT_EQ(jagged1->batchSize(), 3);
  auto lengths = jagged1->offsets_to_lengths();
  EXPECT_EQ(lengths.size(0), 0);
  EXPECT_EQ(lengths.size(1), 3);

  auto values2 = std::make_shared<DenseTensor>(at::empty({0}, at::kLong), 0);
  auto jagged2 =
      std::make_shared<JaggedTensor>(values2, at::zeros({0, 2}, at::kInt));
  auto catted = jagged1->cat(jagged2);
  const auto* cattedJagged = as<const JaggedTensor>(catted.get());
  EXPECT_EQ(cattedJagged->numFeatures(), 0);
  EXPECT_EQ(cattedJagged->batchSize(), 5);
  EXPECT_EQ(cattedJagged->offsets().size(0), 0);
  EXPECT_EQ(cattedJagged->offsets().size(1), 5);
  EXPECT_EQ(
      as<const DenseTensor>(cattedJagged->values().get())->tensor().numel(), 0);

  auto sliced = cattedJagged->slice(1, 3);
  const auto* slicedJagged = as<const JaggedTensor>(sliced.get());
  EXPECT_EQ(slicedJagged->numFeatures(), 0);
  EXPECT_EQ(slicedJagged->batchSize(), 3);
  EXPECT_EQ(slicedJagged->offsets().size(0), 0);
  EXPECT_EQ(slicedJagged->offsets().size(1), 3);
}
TEST(JaggedTensorTest, construction1DPreservesDimensionality) {
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 2, 5}, at::kInt);
  JaggedTensor jagged(values, offsets);

  // 1D in -> 1D out
  EXPECT_EQ(jagged.offsets().dim(), 1);
  EXPECT_TRUE(jagged.offsets().equal(offsets));
}

TEST(JaggedTensorTest, multiFeature2D) {
  // 2 features, 3 batch elements
  // Feature 0: values at flat positions [0,3), offsets [0, 1, 2]
  // Feature 1: values at flat positions [3,5), offsets [3, 3, 4]
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 1, 2, 3, 3, 4}, at::kInt).reshape({2, 3});
  JaggedTensor jagged(kShape, values, offsets);

  EXPECT_EQ(jagged.batchSize(), 3);
  EXPECT_EQ(jagged.numFeatures(), 2);
  EXPECT_EQ(jagged.offsets().dim(), 2);
  EXPECT_TRUE(jagged.offsets().equal(offsets));
}

TEST(JaggedTensorTest, slice2DMultiFeature) {
  // 2 features, 3 batch elements
  // Feature 0: values [10, 20, 30] at flat positions [0,3), offsets [0, 1, 2]
  // Feature 1: values [40, 50] at flat positions [3,5), offsets [3, 3, 4]
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 1, 2, 3, 3, 4}, at::kInt).reshape({2, 3});
  auto jagged = std::make_shared<JaggedTensor>(kShape, values, offsets);

  // Slice batch elements [1, 2) -> single batch element at index 1
  auto result = jagged->slice(1, 2);
  const auto* rs = as<const JaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 2);
  EXPECT_EQ(rs->numFeatures(), 2);
  EXPECT_EQ(rs->offsets().dim(), 2);

  // Feature 0: batch[1] offset=1, batch[2] offset=2, end=3 -> values [20, 30]
  // Feature 1: batch[1] offset=3, batch[2] offset=4, end=5 -> values [40, 50]
  // Repacked: feature 0 values [20, 30], feature 1 values [40, 50]
  const auto* rv = as<const DenseMaskedTensor>(rs->values().get());
  auto expectedValues = at::tensor({20, 30, 40, 50}, at::kLong);
  EXPECT_TRUE(rv->tensor().equal(expectedValues));

  // Repacked offsets: feature 0 [0, 1], feature 1 [2, 3]
  auto expectedOffsets = at::tensor({0, 1, 2, 3}, at::kInt).reshape({2, 2});
  EXPECT_TRUE(rs->offsets().equal(expectedOffsets));
}

TEST(JaggedTensorTest, cat2DMultiFeature) {
  // 2 features, 2 batch elements each
  // jagged1: Feature 0 values [10, 20], Feature 1 values [30]
  auto values1 = makeDenseValues(at::tensor({10, 20, 30}, at::kLong));
  auto offsets1 = at::tensor({0, 1, 2, 2}, at::kInt).reshape({2, 2});
  auto jagged1 = std::make_shared<JaggedTensor>(kShape, values1, offsets1);

  // jagged2: Feature 0 values [40], Feature 1 values [50, 60]
  auto values2 = makeDenseValues(at::tensor({40, 50, 60}, at::kLong));
  auto offsets2 = at::tensor({0, 1, 1, 1}, at::kInt).reshape({2, 2});
  auto jagged2 = std::make_shared<JaggedTensor>(kShape, values2, offsets2);

  auto result = jagged1->cat(jagged2);
  const auto* rs = as<const JaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 4);
  EXPECT_EQ(rs->numFeatures(), 2);
  EXPECT_EQ(rs->offsets().dim(), 2);

  // Catted values: feature 0 [10, 20, 40], feature 1 [30, 50, 60]
  const auto* rv = as<const DenseMaskedTensor>(rs->values().get());
  auto expectedValues = at::tensor({10, 20, 40, 30, 50, 60}, at::kLong);
  EXPECT_TRUE(rv->tensor().equal(expectedValues));

  // Catted offsets: feature 0 [0, 1, 2, 3], feature 1 [3, 3, 4, 4]
  auto expectedOffsets =
      at::tensor({0, 1, 2, 3, 3, 3, 4, 4}, at::kInt).reshape({2, 4});
  EXPECT_TRUE(rs->offsets().equal(expectedOffsets));
}

TEST(JaggedTensorTest, sliceAndCat2DMultiFeatureLengths) {
  // Feature 0 has row lengths [1, 2, 0] and values [10, 20, 30].  Feature 1
  // has row lengths [0, 1, 1] and values [40, 50].
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto lengths = at::tensor({1, 2, 0, 0, 1, 1}, at::kInt).reshape({2, 3});
  auto jagged = std::make_shared<JaggedTensor>(
      kShape, values, lengths, JaggedRepr::Lengths);

  auto firstRow = jagged->slice(0, 1);
  auto remainingRows = jagged->slice(1, 2);
  const auto* remainingJagged = as<const JaggedTensor>(remainingRows.get());
  EXPECT_EQ(remainingJagged->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(remainingJagged->lengths().equal(
      at::tensor({2, 0, 1, 1}, at::kInt).reshape({2, 2})));
  const auto* remainingValues =
      as<const DenseMaskedTensor>(remainingJagged->values().get());
  EXPECT_TRUE(
      remainingValues->tensor().equal(at::tensor({20, 30, 40, 50}, at::kLong)));

  auto result = firstRow->cat(remainingRows);
  const auto* resultJagged = as<const JaggedTensor>(result.get());
  EXPECT_EQ(resultJagged->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(resultJagged->lengths().equal(lengths));
  const auto* resultValues =
      as<const DenseMaskedTensor>(resultJagged->values().get());
  EXPECT_TRUE(resultValues->tensor().equal(
      at::tensor({10, 20, 30, 40, 50}, at::kLong)));
}

TEST(JaggedTensorTest, slice2DFullRange) {
  // 2 features, 3 batch elements — slice the full range.
  // Feature 0: values [10, 20, 30] at [0,3), offsets [0, 1, 2]
  // Feature 1: values [40, 50] at [3,5), offsets [3, 3, 4]
  auto values = makeDenseValues(at::tensor({10, 20, 30, 40, 50}, at::kLong));
  auto offsets = at::tensor({0, 1, 2, 3, 3, 4}, at::kInt).reshape({2, 3});
  auto jagged = std::make_shared<JaggedTensor>(kShape, values, offsets);

  auto result = jagged->slice(0, 3);
  const auto* rs = as<const JaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 3);
  EXPECT_EQ(rs->numFeatures(), 2);

  const auto* rv = as<const DenseMaskedTensor>(rs->values().get());
  auto expectedValues = at::tensor({10, 20, 30, 40, 50}, at::kLong);
  EXPECT_TRUE(rv->tensor().equal(expectedValues));

  auto expectedOffsets =
      at::tensor({0, 1, 2, 3, 3, 4}, at::kInt).reshape({2, 3});
  EXPECT_TRUE(rs->offsets().equal(expectedOffsets));
}

// --- DictTensor(JaggedTensor) cat/slice tests --------------------------------
// Tests for the composition produced by EVENT + DICT encoding (embedding
// candidates).
// Each feature is a JaggedTensor wrapping a dense embedding tensor, all sharing
// the same offsets.

TEST(JaggedTensorTest, catDictOfJagged) {
  auto offsets0 = at::tensor({0L, 2L});
  auto dict0 = std::make_shared<DictTensor<int64_t>>(
      std::vector<DictTensor<int64_t>::TEntry>{
          {1,
           std::make_shared<JaggedTensor>(
               std::make_shared<DenseTensor>(
                   at::zeros({2, 3}, at::kFloat) + 1.0f, 0),
               offsets0)},
          {2,
           std::make_shared<JaggedTensor>(
               std::make_shared<DenseTensor>(
                   at::zeros({2, 2}, at::kFloat) + 10.0f, 0),
               offsets0)},
      });

  auto offsets1 = at::tensor({0L});
  auto dict1 = std::make_shared<DictTensor<int64_t>>(
      std::vector<DictTensor<int64_t>::TEntry>{
          {1,
           std::make_shared<JaggedTensor>(
               std::make_shared<DenseTensor>(
                   at::zeros({1, 3}, at::kFloat) + 7.0f, 0),
               offsets1)},
          {2,
           std::make_shared<JaggedTensor>(
               std::make_shared<DenseTensor>(
                   at::zeros({1, 2}, at::kFloat) + 50.0f, 0),
               offsets1)},
      });

  auto catResult = dict0->cat(TensorPtr(dict1));
  const auto* catDict = as<const DictTensor<int64_t>>(catResult.get());
  EXPECT_EQ(catDict->size(), 2);

  const auto* s1 = as<const JaggedTensor>(catDict->get(1).get());
  EXPECT_EQ(s1->batchSize(), 3);
  const auto* f1 = as<const DenseTensor>(s1->values().get());
  EXPECT_EQ(f1->tensor().sizes(), (std::vector<int64_t>{3, 3}));
  EXPECT_FLOAT_EQ(f1->tensor()[2][0].item<float>(), 7.0f);

  const auto* s2 = as<const JaggedTensor>(catDict->get(2).get());
  const auto* f2 = as<const DenseTensor>(s2->values().get());
  EXPECT_EQ(f2->tensor().sizes(), (std::vector<int64_t>{3, 2}));
  EXPECT_FLOAT_EQ(f2->tensor()[2][0].item<float>(), 50.0f);
}

TEST(JaggedTensorTest, sliceDictOfJagged) {
  auto offsets = at::tensor({0L, 2L, 3L});
  auto dict = std::make_shared<DictTensor<int64_t>>(
      std::vector<DictTensor<int64_t>::TEntry>{
          {1,
           std::make_shared<JaggedTensor>(
               std::make_shared<DenseTensor>(
                   at::arange(4, at::kFloat).reshape({4, 1}), 0),
               offsets)},
      });

  EXPECT_EQ(dict->batchSize(), 3);

  auto sliced = dict->slice(1, 1);
  const auto* slicedDict = as<const DictTensor<int64_t>>(sliced.get());
  const auto* s1 = as<const JaggedTensor>(slicedDict->get(1).get());
  EXPECT_EQ(s1->batchSize(), 1);
  const auto* f1 = as<const DenseTensor>(s1->values().get());
  EXPECT_EQ(f1->tensor().sizes(), (std::vector<int64_t>{1, 1}));
  EXPECT_FLOAT_EQ(f1->tensor()[0][0].item<float>(), 2.0f);
}

// --- JaggedTensor(KeyedJaggedTensor) cat/slice tests -------------------------

TEST(JaggedTensorTest, catWithKeyedJaggedTensorInner) {
  // Two JaggedTensor(KJT) batches — simulates what EVENT + COMBINED
  // encoding produces (candidate jagged features).
  //
  // Batch 0: 1 row with 2 candidates.
  auto kjt0 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"a"},
      at::tensor({1L, 2L}).reshape({1, 2}),
      std::make_shared<DenseTensor>(at::tensor({10L, 20L, 30L}), 0));
  auto jagged0 =
      std::make_shared<JaggedTensor>(std::move(kjt0), at::tensor({0L}));

  // Batch 1: 1 row with 1 candidate.
  auto kjt1 = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"a"},
      at::tensor({3L}).reshape({1, 1}),
      std::make_shared<DenseTensor>(at::tensor({40L, 50L, 60L}), 0));
  auto jagged1 =
      std::make_shared<JaggedTensor>(std::move(kjt1), at::tensor({0L}));

  auto catResult = jagged0->cat(TensorPtr(jagged1));
  const auto* catJagged = as<const JaggedTensor>(catResult.get());
  EXPECT_EQ(catJagged->batchSize(), 2);

  const auto* catKjt = as<const KeyedJaggedTensor>(catJagged->values().get());
  EXPECT_EQ(catKjt->numKeys(), 1);
  EXPECT_EQ(catKjt->lengths().sizes(), (std::vector<int64_t>{1, 3}));

  const auto* vals = as<const DenseTensor>(catKjt->values().get());
  EXPECT_EQ(vals->tensor().size(0), 6);
  EXPECT_EQ(vals->tensor()[0].item<int64_t>(), 10);
  EXPECT_EQ(vals->tensor()[5].item<int64_t>(), 60);
}

TEST(JaggedTensorTest, sliceWithKeyedJaggedTensorInner) {
  auto kjt = std::make_shared<KeyedJaggedTensor>(
      std::vector<std::string>{"a"},
      at::tensor({2L, 1L, 3L}).reshape({1, 3}),
      std::make_shared<DenseTensor>(
          at::tensor({10L, 20L, 30L, 40L, 50L, 60L}), 0));
  // offsets: [0, 2] → row0=2 candidates, row1=1 candidate.
  auto jagged =
      std::make_shared<JaggedTensor>(std::move(kjt), at::tensor({0L, 2L}));

  EXPECT_EQ(jagged->batchSize(), 2);

  auto sliced = jagged->slice(1, 1);
  const auto* slicedJagged = as<const JaggedTensor>(sliced.get());
  EXPECT_EQ(slicedJagged->batchSize(), 1);

  const auto* slicedKjt =
      as<const KeyedJaggedTensor>(slicedJagged->values().get());
  EXPECT_EQ(slicedKjt->lengths().sizes(), (std::vector<int64_t>{1, 1}));
  EXPECT_EQ(slicedKjt->lengths()[0][0].item<int64_t>(), 3);

  const auto* vals = as<const DenseTensor>(slicedKjt->values().get());
  EXPECT_EQ(vals->tensor().size(0), 3);
  EXPECT_EQ(vals->tensor()[0].item<int64_t>(), 40);
  EXPECT_EQ(vals->tensor()[2].item<int64_t>(), 60);
}

// --- catMany memcpy fast path tests ------------------------------------------
// These use DenseTensor (1D contiguous CPU) to exercise the optimized
// memcpy gather path in catMany, which is not reached by the existing
// cat2DMultiFeature test (that uses DenseMaskedTensor with mask).

TEST(JaggedTensorTest, cat2DMultiFeatureDenseNoMask) {
  auto noMaskShape = JAGGED(DENSE(1, 0));
  // 2 features, 2 batch elements each
  // jagged1: Feature 0 values [10, 20], Feature 1 values [30]
  auto values1 =
      std::make_shared<DenseTensor>(at::tensor({10, 20, 30}, at::kLong), 0);
  auto offsets1 = at::tensor({0, 1, 2, 2}, at::kInt).reshape({2, 2});
  auto jagged1 = std::make_shared<JaggedTensor>(noMaskShape, values1, offsets1);

  // jagged2: Feature 0 values [40], Feature 1 values [50, 60]
  auto values2 =
      std::make_shared<DenseTensor>(at::tensor({40, 50, 60}, at::kLong), 0);
  auto offsets2 = at::tensor({0, 1, 1, 1}, at::kInt).reshape({2, 2});
  auto jagged2 = std::make_shared<JaggedTensor>(noMaskShape, values2, offsets2);

  auto result = jagged1->cat(jagged2);
  const auto* rs = as<const JaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 4);
  EXPECT_EQ(rs->numFeatures(), 2);

  const auto* rv = as<const DenseTensor>(rs->values().get());
  auto expectedValues = at::tensor({10, 20, 40, 30, 50, 60}, at::kLong);
  EXPECT_TRUE(rv->tensor().equal(expectedValues));

  auto expectedOffsets =
      at::tensor({0, 1, 2, 3, 3, 3, 4, 4}, at::kInt).reshape({2, 4});
  EXPECT_TRUE(rs->offsets().equal(expectedOffsets));
}

TEST(JaggedTensorTest, cat2DMultiFeatureDenseNoMaskWithEmptySlices) {
  auto noMaskShape = JAGGED(DENSE(1, 0));
  // 3 features, 2 batch elements. Feature 1 is entirely empty in both batches.
  // jagged1: F0=[10], F1=[], F2=[20, 30]
  auto values1 =
      std::make_shared<DenseTensor>(at::tensor({10, 20, 30}, at::kLong), 0);
  auto offsets1 = at::tensor({0, 1, 1, 1, 1, 1}, at::kInt).reshape({3, 2});
  auto jagged1 = std::make_shared<JaggedTensor>(noMaskShape, values1, offsets1);

  // jagged2: F0=[40, 50], F1=[], F2=[60]
  auto values2 =
      std::make_shared<DenseTensor>(at::tensor({40, 50, 60}, at::kLong), 0);
  auto offsets2 = at::tensor({0, 1, 2, 2, 2, 2}, at::kInt).reshape({3, 2});
  auto jagged2 = std::make_shared<JaggedTensor>(noMaskShape, values2, offsets2);

  auto result = jagged1->cat(jagged2);
  const auto* rs = as<const JaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 4);
  EXPECT_EQ(rs->numFeatures(), 3);

  // Feature-major order: F0=[10,40,50], F1=[], F2=[20,30,60]
  const auto* rv = as<const DenseTensor>(rs->values().get());
  auto expectedValues = at::tensor({10, 40, 50, 20, 30, 60}, at::kLong);
  EXPECT_TRUE(rv->tensor().equal(expectedValues));
}

TEST(JaggedTensorTest, cat2DMultiFeatureDenseNoMaskNWay) {
  auto noMaskShape = JAGGED(DENSE(1, 0));
  // 3-way cat via span, 2 features x 2 batch each.
  // s1: F0=[10,20], F1=[30]
  auto v1 =
      std::make_shared<DenseTensor>(at::tensor({10, 20, 30}, at::kLong), 0);
  auto o1 = at::tensor({0, 1, 2, 2}, at::kInt).reshape({2, 2});
  auto s1 = std::make_shared<JaggedTensor>(noMaskShape, v1, o1);

  // s2: F0=[40], F1=[50,60]
  auto v2 =
      std::make_shared<DenseTensor>(at::tensor({40, 50, 60}, at::kLong), 0);
  auto o2 = at::tensor({0, 1, 1, 1}, at::kInt).reshape({2, 2});
  auto s2 = std::make_shared<JaggedTensor>(noMaskShape, v2, o2);

  // s3: F0=[70], F1=[]
  auto v3 = std::make_shared<DenseTensor>(at::tensor({70}, at::kLong), 0);
  auto o3 = at::tensor({0, 0, 1, 1}, at::kInt).reshape({2, 2});
  auto s3 = std::make_shared<JaggedTensor>(noMaskShape, v3, o3);

  std::vector<TensorPtr> others = {s2, s3};
  auto result = s1->cat(std::span<const TensorPtr>(others));
  const auto* rs = as<const JaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 6);
  EXPECT_EQ(rs->numFeatures(), 2);

  // Feature-major: F0=[10,20,40,70], F1=[30,50,60]
  const auto* rv = as<const DenseTensor>(rs->values().get());
  auto expectedValues = at::tensor({10, 20, 40, 70, 30, 50, 60}, at::kLong);
  EXPECT_TRUE(rv->tensor().equal(expectedValues));
}

TEST(JaggedTensorTest, cat2DMultiFeatureDenseNoMaskAllEmpty) {
  auto noMaskShape = JAGGED(DENSE(1, 0));
  // Both batches have zero values across all features.
  auto v1 = std::make_shared<DenseTensor>(at::empty({0}, at::kFloat), 0);
  auto o1 = at::zeros({2, 3}, at::kInt);
  auto s1 = std::make_shared<JaggedTensor>(noMaskShape, v1, o1);

  auto v2 = std::make_shared<DenseTensor>(at::empty({0}, at::kFloat), 0);
  auto o2 = at::zeros({2, 3}, at::kInt);
  auto s2 = std::make_shared<JaggedTensor>(noMaskShape, v2, o2);

  auto result = s1->cat(s2);
  const auto* rs = as<const JaggedTensor>(result.get());

  EXPECT_EQ(rs->batchSize(), 6);
  EXPECT_EQ(rs->numFeatures(), 2);
  EXPECT_EQ(rs->values()->batchSize(), 0);
}

// --- validate() parity tests ------------------------------------------------
// These pin validate()'s 2D per-feature monotonicity accept/reject behavior
// (and the precise error message) against the vectorized-comparison rewrite.

// validate(): a valid, monotonic 2D offsets layout must be accepted.
TEST(JaggedTensorParityTest, validateAcceptsMonotonic2D) {
  // 3 features, 2 batch elements. Each feature's first offset is >= the
  // previous feature's last offset, so the packed layout is contiguous.
  auto values = makeDenseValues(at::tensor({1, 2, 3, 4, 5, 6}, at::kLong));
  auto offsets = at::tensor({0, 1, 2, 3, 4, 5}, at::kInt).reshape({3, 2});
  EXPECT_NO_THROW(JaggedTensor(kShape, values, offsets));
}

// validate(): a non-monotonic 2D offsets layout (feature 1 starts before
// feature 0's values end) must be rejected. The accessor swap must NOT lose
// this check.
TEST(JaggedTensorParityTest, validateRejectsNonMonotonic2D) {
  auto values = makeDenseValues(at::tensor({1, 2, 3, 4, 5}, at::kLong));
  // Feature 0 spans flat range up to offsets[1][0]=2, but its last batch
  // offset is 4 (> 2) — feature 0's values overflow into feature 1's region.
  auto offsets = at::tensor({0, 4, 2, 3}, at::kInt).reshape({2, 2});
  EXPECT_THROW(JaggedTensor(kShape, values, offsets), a11::Error);
}

// validate(): non-monotonicity must also be rejected with int64 offsets.
TEST(JaggedTensorParityTest, validateRejectsNonMonotonic2DInt64) {
  auto values = makeDenseValues(at::tensor({1, 2, 3, 4, 5}, at::kLong));
  auto offsets = at::tensor({0L, 4L, 2L, 3L}).reshape({2, 2});
  EXPECT_THROW(JaggedTensor(kShape, values, offsets), a11::Error);
}

// validate(): with >2 features, a violation at a MIDDLE boundary must be
// rejected AND the error must name the correct offending feature pair (not
// feature 0). This pins the slow-path accessor scan's per-feature indexing.
TEST(JaggedTensorParityTest, validateRejectsNonMonotonicMiddleBoundary) {
  auto values = makeDenseValues(at::tensor({1, 2, 3, 4, 5, 6}, at::kLong));
  // feat0 [0,1], feat1 [1,5], feat2 [3,4]: boundary 0->1 is valid (1 >= 1) but
  // boundary 1->2 is violated (feature 1 end 5 > feature 2 start 3).
  auto offsets = at::tensor({0, 1, 1, 5, 3, 4}, at::kInt).reshape({3, 2});
  try {
    JaggedTensor(kShape, values, offsets);
    FAIL() << "expected a11::Error for middle-boundary violation";
  } catch (const a11::Error& e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("feature 1 end (5)"), std::string::npos) << msg;
    EXPECT_NE(msg.find("feature 2 start (3)"), std::string::npos) << msg;
  }
}

// validate(): the boundary case where feature f+1 starts exactly at feature f's
// end is monotonic and must be accepted.
TEST(JaggedTensorParityTest, validateAcceptsTouchingBoundary2D) {
  auto values = makeDenseValues(at::tensor({1, 2, 3}, at::kLong));
  // Feature 0: offsets [0, 2], last batch offset = 2. Feature 1 starts at 2.
  auto offsets = at::tensor({0, 2, 2, 2}, at::kInt).reshape({2, 2});
  EXPECT_NO_THROW(JaggedTensor(kShape, values, offsets));
}

TEST(JaggedTensorTest, slice2DSingleAndEmptyWindow) {
  auto singleLengths = at::zeros({4, 3}, at::kInt);
  singleLengths[2][1] = 2;
  auto values =
      std::make_shared<DenseTensor>(at::tensor({10L, 20L}, at::kLong), 0);
  auto jt = std::make_shared<JaggedTensor>(
      values, singleLengths, JaggedRepr::Lengths);

  auto nonEmptySlice = jt->slice(1, 1);
  EXPECT_TRUE(
      as<const DenseTensor>(
          as<const JaggedTensor>(nonEmptySlice.get())->values().get())
          ->tensor()
          .equal(at::tensor({10L, 20L}, at::kLong)));

  auto emptySlice = jt->slice(0, 1);
  EXPECT_EQ(as<const JaggedTensor>(emptySlice.get())->values()->batchSize(), 0);
}

TEST(JaggedTensorTest, slice2DManyFeaturesOffsetsAndLengths) {
  constexpr int64_t kNumFeatures = 256;
  constexpr int64_t kBatchSize = 8;
  constexpr int64_t kSliceStart = 2;
  constexpr int64_t kSliceLen = 4;

  // Build deterministic lengths [F, B] where some features are empty in the
  // sliced window and others vary in length.
  std::vector<int32_t> lengthsData(kNumFeatures * kBatchSize);
  std::vector<int32_t> offsetsData(kNumFeatures * kBatchSize);
  std::vector<int64_t> valuesData;
  std::vector<int64_t> expectedSlicedValues;
  int32_t runningOffset = 0;
  for (int64_t f = 0; f < kNumFeatures; ++f) {
    for (int64_t b = 0; b < kBatchSize; ++b) {
      const int32_t len = (f % 7 == 0) ? 0 : static_cast<int32_t>((f + b) % 4);
      lengthsData[f * kBatchSize + b] = len;
      offsetsData[f * kBatchSize + b] = runningOffset;
      for (int32_t k = 0; k < len; ++k) {
        const int64_t val = f * 1000 + b * 10 + k;
        valuesData.push_back(val);
        if (b >= kSliceStart && b < kSliceStart + kSliceLen) {
          expectedSlicedValues.push_back(val);
        }
      }
      runningOffset += len;
    }
  }

  const auto expectedValues = at::tensor(expectedSlicedValues, at::kLong);
  const auto lengthsInt32 =
      at::tensor(lengthsData, at::kInt).reshape({kNumFeatures, kBatchSize});
  const auto offsetsInt32 =
      at::tensor(offsetsData, at::kInt).reshape({kNumFeatures, kBatchSize});

  // 1) 1D DenseTensor values (including a non-zero storage_offset view) with
  // both Offsets and Lengths (int32 & int64).
  {
    auto padded = at::cat({at::tensor({-1L, -2L}), at::tensor(valuesData)});
    auto denseValues = std::make_shared<DenseTensor>(
        padded.narrow(0, 2, valuesData.size()), 0);
    ASSERT_GT(denseValues->tensor().storage_offset(), 0);

    for (auto repr : {JaggedRepr::Offsets, JaggedRepr::Lengths}) {
      for (auto dtype : {at::kInt, at::kLong}) {
        auto bounds =
            (repr == JaggedRepr::Offsets ? offsetsInt32 : lengthsInt32)
                .to(dtype);
        auto jt = std::make_shared<JaggedTensor>(denseValues, bounds, repr);
        auto sliced = jt->slice(kSliceStart, kSliceLen);
        const auto* slicedJt = as<const JaggedTensor>(sliced.get());
        EXPECT_EQ(slicedJt->batchSize(), kSliceLen);
        EXPECT_EQ(slicedJt->numFeatures(), kNumFeatures);
        EXPECT_EQ(slicedJt->repr(), repr);
        EXPECT_TRUE(
            as<const DenseTensor>(slicedJt->values().get())
                ->tensor()
                .equal(expectedValues));
        EXPECT_TRUE(slicedJt->offsets_to_lengths().equal(
            lengthsInt32.narrow(1, kSliceStart, kSliceLen).to(dtype)));
      }
    }
  }

  // 2) 2D [V, 3] embedding DenseTensor values (memcpy gather with trailing
  // dim).
  {
    auto emb2D = at::tensor(valuesData, at::kLong).unsqueeze(1).repeat({1, 3});
    auto expectedEmb2D = expectedValues.unsqueeze(1).repeat({1, 3});
    auto jt = std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(emb2D, 0),
        lengthsInt32,
        JaggedRepr::Lengths);
    auto sliced = jt->slice(kSliceStart, kSliceLen);
    const auto* slicedJt = as<const JaggedTensor>(sliced.get());
    EXPECT_TRUE(
        as<const DenseTensor>(slicedJt->values().get())
            ->tensor()
            .equal(expectedEmb2D));
  }

  // 3) DenseMaskedTensor values (single flat N-way cat fallback).
  {
    auto maskedValues = makeDenseValues(at::tensor(valuesData, at::kLong));
    auto jt = std::make_shared<JaggedTensor>(
        maskedValues, offsetsInt32, JaggedRepr::Offsets);
    auto sliced = jt->slice(kSliceStart, kSliceLen);
    const auto* slicedJt = as<const JaggedTensor>(sliced.get());
    const auto* slicedMasked =
        as<const DenseMaskedTensor>(slicedJt->values().get());
    EXPECT_TRUE(slicedMasked->tensor().equal(expectedValues));
    EXPECT_TRUE(slicedMasked->mask().equal(
        at::ones(
            {static_cast<int64_t>(expectedSlicedValues.size())}, at::kBool)));
  }
}

TEST(JaggedTensorTest, slice2DRejectsNegativeFeatureRanges) {
  // validate() checks neither lengths nor the order of offsets within a
  // feature, so both tensors construct.
  auto values = std::make_shared<DenseTensor>(
      at::tensor({10L, 20L, 30L, 40L}, at::kLong), 0);
  JaggedTensor negativeLength(
      values,
      at::tensor({2, -1, 1, 1, 1, 0}, at::kInt).reshape({2, 3}),
      JaggedRepr::Lengths);
  EXPECT_THROW(negativeLength.slice(0, 2), a11::Error);

  JaggedTensor decreasingOffsets(
      values,
      at::tensor({0, 1, 2, 2, 4, 3}, at::kInt).reshape({2, 3}),
      JaggedRepr::Offsets);
  EXPECT_THROW(decreasingOffsets.slice(1, 1), a11::Error);
}

TEST(JaggedTensorTest, catMany2DGathersSlicedDenseValues) {
  // 2D int32 Lengths across 3 inputs whose values are views with
  // storage_offset() > 0.
  auto makeBatch = [](const std::vector<int64_t>& vals,
                      const std::vector<int32_t>& lens,
                      int64_t batchSize) {
    auto padded =
        at::cat({at::tensor({-99L, -98L}), at::tensor(vals, at::kLong)});
    auto sliced = padded.narrow(0, 2, static_cast<int64_t>(vals.size()));
    EXPECT_GT(sliced.storage_offset(), 0);
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(sliced, 0),
        at::tensor(lens, at::kInt).reshape({3, batchSize}),
        JaggedRepr::Lengths);
  };

  // F0: [10,20] | [30] | []      -> [10, 20, 30]
  // F1: []      | [40,50] | [60] -> [40, 50, 60]
  // F2: [70]    | [80] | [90,91] -> [70, 80, 90, 91]
  auto b1 = makeBatch({10, 20, 70}, {1, 1, 0, 0, 1, 0}, 2);
  auto b2 = makeBatch({30, 40, 50, 80}, {1, 2, 1}, 1);
  auto b3 = makeBatch({60, 90, 91}, {0, 0, 1, 0, 1, 1}, 2);

  std::vector<TensorPtr> rest = {b2, b3};
  auto cat = b1->cat(std::span<const TensorPtr>(rest));
  const auto* jt = as<const JaggedTensor>(cat.get());
  EXPECT_EQ(jt->repr(), JaggedRepr::Lengths);
  EXPECT_EQ(jt->batchSize(), 5);
  EXPECT_EQ(jt->numFeatures(), 3);
  EXPECT_EQ(jt->lengths().scalar_type(), at::kInt);
  EXPECT_TRUE(
      as<const DenseTensor>(jt->values().get())
          ->tensor()
          .equal(
              at::tensor({10, 20, 30, 40, 50, 60, 70, 80, 90, 91}, at::kLong)));
  EXPECT_TRUE(jt->lengths().equal(
      at::tensor({1, 1, 1, 0, 0, 0, 0, 2, 1, 0, 1, 0, 1, 1, 1}, at::kInt)
          .reshape({3, 5})));
}

TEST(JaggedTensorTest, catMany2DGathersEmbeddingRows) {
  // [V, 4] values. The strided second input is the first 4 columns of a [4, 8]
  // tensor, so its rows are not adjacent in memory.
  const auto first = at::arange(0, 12, at::kFloat).reshape({3, 4});
  const auto contiguous = at::arange(100, 116, at::kFloat).reshape({4, 4});
  const auto strided =
      at::arange(100, 132, at::kFloat).reshape({4, 8}).narrow(1, 0, 4);
  ASSERT_FALSE(strided.is_contiguous());

  for (const auto& second : {contiguous, strided}) {
    SCOPED_TRACE(second.is_contiguous() ? "contiguous" : "strided");
    auto b1 = std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(first, 0),
        at::tensor({2, 0, 1, 0}, at::kLong).reshape({2, 2}),
        JaggedRepr::Lengths);
    auto b2 = std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(second, 0),
        at::tensor({1, 1, 2, 0}, at::kLong).reshape({2, 2}),
        JaggedRepr::Lengths);

    auto cat = b1->cat(b2);
    const auto* jt = as<const JaggedTensor>(cat.get());
    auto expected = at::cat(
        {first.narrow(0, 0, 2),
         second.narrow(0, 0, 2),
         first.narrow(0, 2, 1),
         second.narrow(0, 2, 2)},
        0);
    EXPECT_TRUE(
        as<const DenseTensor>(jt->values().get())->tensor().equal(expected));
  }
}

TEST(JaggedTensorTest, catMany2DBatchDim1ValuesCatAlongColumns) {
  // Contiguous [3, 2] values with batchDimension 1, so each value is a column.
  // canGatherContiguousCpuDenseSlices() accepts these shapes, but it gathers
  // rows.
  const auto first = at::arange(6, at::kFloat).reshape({3, 2});
  const auto second = at::arange(100, 106, at::kFloat).reshape({3, 2});
  auto makeBatch = [](const at::Tensor& vals) {
    // F=2, B=1: one value per feature.
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(vals, 1),
        at::tensor({1, 1}, at::kInt).reshape({2, 1}),
        JaggedRepr::Lengths);
  };

  auto result = makeBatch(first)->cat(makeBatch(second));
  const auto* jt = as<const JaggedTensor>(result.get());
  auto expected = at::cat(
      {first.narrow(1, 0, 1),
       second.narrow(1, 0, 1),
       first.narrow(1, 1, 1),
       second.narrow(1, 1, 1)},
      1);
  EXPECT_TRUE(
      as<const DenseTensor>(jt->values().get())->tensor().equal(expected));
}

TEST(JaggedTensorTest, catMany2DMaskedValuesWithCatOptions) {
  // Single flat N-way cat for DenseMaskedTensor values and explicit
  // TensorCatOptions (including mixed boundary dtype conversion).
  auto emptyFirst = std::make_shared<JaggedTensor>(
      makeDenseValues(at::empty({0}, at::kLong)),
      at::zeros({2, 0}, at::kInt),
      JaggedRepr::Lengths);
  auto second = std::make_shared<JaggedTensor>(
      makeDenseValues(at::tensor({1L, 2L, 3L}, at::kLong)),
      at::tensor({1L, 1L, 1L, 0L}, at::kLong).reshape({2, 2}),
      JaggedRepr::Lengths);
  auto third = std::make_shared<JaggedTensor>(
      makeDenseValues(at::tensor({4L, 5L}, at::kLong)),
      at::tensor({0L, 1L, 1L, 0L}, at::kLong).reshape({2, 2}),
      JaggedRepr::Lengths);

  TensorCatOptions opts;
  opts.tensorOptions = at::TensorOptions();
  std::vector<TensorPtr> rest = {second, third};
  auto cat = emptyFirst->cat(std::span<const TensorPtr>(rest), opts);
  const auto* jt = as<const JaggedTensor>(cat.get());
  EXPECT_EQ(jt->lengths().scalar_type(), at::kInt);
  EXPECT_TRUE(jt->lengths().equal(
      at::tensor({1, 1, 0, 1, 1, 0, 1, 0}, at::kInt).reshape({2, 4})));
  EXPECT_EQ(jt->batchSize(), 4);
  const auto* masked = as<const DenseMaskedTensor>(jt->values().get());
  EXPECT_TRUE(
      masked->tensor().equal(at::tensor({1L, 2L, 4L, 3L, 5L}, at::kLong)));
  EXPECT_TRUE(masked->mask().equal(at::ones({5}, at::kBool)));
}

TEST(JaggedTensorTest, catMany2DMixedBoundaryDtypes) {
  const std::vector<int64_t> firstLens = {1, 2, 0, 3};
  const std::vector<int64_t> secondLens = {2, 0, 1, 1, 1, 2};
  const auto expectedLengths =
      at::tensor({1, 2, 2, 0, 1, 0, 3, 1, 1, 2}, at::kLong).reshape({2, 5});
  const auto expectedValues = at::tensor(
      {0, 1, 2, 100, 101, 102, 3, 4, 5, 103, 104, 105, 106}, at::kLong);

  auto makeFragment = [](const std::vector<int64_t>& lens,
                         int64_t batchSize,
                         int64_t baseValue,
                         at::ScalarType dtype,
                         JaggedRepr repr) {
    std::vector<int64_t> offs(lens.size());
    int64_t pos = 0;
    for (size_t i = 0; i < lens.size(); ++i) {
      offs[i] = pos;
      pos += lens[i];
    }
    auto values = std::make_shared<DenseTensor>(
        at::arange(baseValue, baseValue + pos, at::kLong), 0);
    auto bounds = (repr == JaggedRepr::Lengths ? at::tensor(lens, at::kLong)
                                               : at::tensor(offs, at::kLong))
                      .reshape({2, batchSize})
                      .to(dtype);
    return std::make_shared<JaggedTensor>(values, bounds, repr);
  };

  for (auto repr : {JaggedRepr::Lengths, JaggedRepr::Offsets}) {
    for (auto firstDtype : {at::kLong, at::kInt}) {
      const auto secondDtype = firstDtype == at::kLong ? at::kInt : at::kLong;
      auto first = makeFragment(firstLens, 2, 0, firstDtype, repr);
      auto second = makeFragment(secondLens, 3, 100, secondDtype, repr);
      for (bool withOpts : {false, true}) {
        TensorCatOptions opts;
        if (withOpts) {
          opts.tensorOptions = at::TensorOptions();
        }
        auto result = first->cat(second, opts);
        const auto* jt = as<const JaggedTensor>(result.get());
        EXPECT_EQ(jt->boundaries().scalar_type(), firstDtype);
        EXPECT_TRUE(
            jt->offsets_to_lengths().to(at::kLong).equal(expectedLengths));
        EXPECT_TRUE(
            as<const DenseTensor>(jt->values().get())
                ->tensor()
                .equal(expectedValues));
      }

      // An empty first input sets the result dtype without contributing a
      // boundary part, and another empty input sits between the fragments. The
      // running offsets for `second` then include the lengths of `first`, whose
      // dtype differs from the result's.
      const std::vector<TensorPtr> rest = {
          first, makeFragment({}, 0, 0, firstDtype, repr), second};
      auto nWayResult = makeFragment({}, 0, 0, secondDtype, repr)
                            ->cat(std::span<const TensorPtr>(rest));
      const auto* nWayJt = as<const JaggedTensor>(nWayResult.get());
      EXPECT_EQ(nWayJt->boundaries().scalar_type(), secondDtype);
      EXPECT_TRUE(
          nWayJt->offsets_to_lengths().to(at::kLong).equal(expectedLengths));
      EXPECT_TRUE(
          as<const DenseTensor>(nWayJt->values().get())
              ->tensor()
              .equal(expectedValues));
    }
  }
}

TEST(JaggedTensorTest, cat2DLengthsRejectsNegativeLength) {
  // validate() does not check lengths, so both tensors construct. The
  // negative-length input's per-feature sums (1 and 2) still fit its values.
  auto values = std::make_shared<DenseTensor>(
      at::tensor({10L, 20L, 30L, 40L}, at::kLong), 0);
  auto valid = std::make_shared<JaggedTensor>(
      values,
      at::tensor({1, 1, 1, 1}, at::kInt).reshape({2, 2}),
      JaggedRepr::Lengths);
  auto negativeLength = std::make_shared<JaggedTensor>(
      values,
      at::tensor({2, -1, 1, 1}, at::kInt).reshape({2, 2}),
      JaggedRepr::Lengths);
  EXPECT_THROW(valid->cat(negativeLength), a11::Error);
}

TEST(JaggedTensorTest, catMany2DPaddingAndMismatchedNonBatchDims) {
  auto makeFragment = [](int64_t numFeat, int64_t width, float base) {
    // B=2 rows per feature, 1 element per row -> V = 2 * numFeat.
    const int64_t totalVals = 2 * numFeat;
    auto vals = (at::arange(totalVals * width, at::kFloat) + base)
                    .reshape({totalVals, width})
                    .contiguous();
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(vals, 0),
        at::ones({numFeat, 2}, at::kInt),
        JaggedRepr::Lengths);
  };

  // 1) padZeroWidthNonBatchDims: widths 3 vs 0 and 0 vs 3 for F=1 and F=2.
  {
    TensorCatOptions zeroWidthOpts;
    zeroWidthOpts.padZeroWidthNonBatchDims = true;
    for (int64_t numFeat : {int64_t{1}, int64_t{2}}) {
      auto nonZero = makeFragment(numFeat, 3, 1.0f);
      auto zero = makeFragment(numFeat, 0, 100.0f);

      auto abResult = nonZero->cat(zero, zeroWidthOpts);
      const auto* ab = as<const JaggedTensor>(abResult.get());
      auto expectedAB = at::zeros({4 * numFeat, 3}, at::kFloat);
      for (int64_t f = 0; f < numFeat; ++f) {
        expectedAB.narrow(0, f * 4, 2)
            .copy_(
                as<const DenseTensor>(nonZero->values().get())
                    ->tensor()
                    .narrow(0, f * 2, 2));
      }
      EXPECT_TRUE(
          as<const DenseTensor>(ab->values().get())
              ->tensor()
              .equal(expectedAB));

      auto baResult = zero->cat(nonZero, zeroWidthOpts);
      const auto* ba = as<const JaggedTensor>(baResult.get());
      auto expectedBA = at::zeros({4 * numFeat, 3}, at::kFloat);
      for (int64_t f = 0; f < numFeat; ++f) {
        expectedBA.narrow(0, f * 4 + 2, 2)
            .copy_(
                as<const DenseTensor>(nonZero->values().get())
                    ->tensor()
                    .narrow(0, f * 2, 2));
      }
      EXPECT_TRUE(
          as<const DenseTensor>(ba->values().get())
              ->tensor()
              .equal(expectedBA));
    }
  }

  // 2) padNonBatchDims: widths 3, 5, 1 across 3 fragments for F=1 and F=2.
  {
    TensorCatOptions padOpts;
    padOpts.padNonBatchDims = true;
    for (int64_t numFeat : {int64_t{1}, int64_t{2}}) {
      auto a = makeFragment(numFeat, 3, 0.0f);
      auto b = makeFragment(numFeat, 5, 100.0f);
      auto c = makeFragment(numFeat, 1, 200.0f);
      std::vector<TensorPtr> rest = {b, c};

      auto result = a->cat(std::span<const TensorPtr>(rest), padOpts);
      const auto* jt = as<const JaggedTensor>(result.get());
      auto expected = at::zeros({6 * numFeat, 5}, at::kFloat);
      const auto& aRaw = as<const DenseTensor>(a->values().get())->tensor();
      const auto& bRaw = as<const DenseTensor>(b->values().get())->tensor();
      const auto& cRaw = as<const DenseTensor>(c->values().get())->tensor();
      for (int64_t f = 0; f < numFeat; ++f) {
        expected.narrow(0, f * 6, 2)
            .narrow(1, 0, 3)
            .copy_(aRaw.narrow(0, f * 2, 2));
        expected.narrow(0, f * 6 + 2, 2).copy_(bRaw.narrow(0, f * 2, 2));
        expected.narrow(0, f * 6 + 4, 2)
            .narrow(1, 0, 1)
            .copy_(cRaw.narrow(0, f * 2, 2));
      }
      EXPECT_TRUE(
          as<const DenseTensor>(jt->values().get())->tensor().equal(expected));

      // Without padding flags, mismatched widths must throw rather than
      // silently reinterpreting bytes when total byte counts match (3+5+1 ==
      // 3*3).
      EXPECT_THROW(a->cat(std::span<const TensorPtr>(rest)), a11::Error);
    }
  }
}

TEST(JaggedTensorTest, catMany2DRejectsMismatchedValueRank) {
  auto makeFragment = [](at::Tensor vals) {
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(std::move(vals), 0),
        at::ones({1, 2}, at::kInt),
        JaggedRepr::Lengths);
  };
  // [2] and [2, 1] values hold the same bytes, so a raw byte copy would accept
  // them in either order.
  auto flat = makeFragment(at::arange(2, at::kFloat));
  auto column = makeFragment(at::arange(2, at::kFloat).reshape({2, 1}));
  EXPECT_THROW(flat->cat(column), a11::Error);

  TensorCatOptions padOpts;
  padOpts.padNonBatchDims = true;
  EXPECT_THROW(column->cat(flat, padOpts), a11::Error);
}

TEST(JaggedTensorTest, catMany2DPadsBatchDim1Values) {
  // [width, V] values with batchDimension 1. Both inputs have V == 2, so only
  // the non-batch dimension 0 differs.
  auto makeFragment = [](int64_t width, float base) {
    auto vals = (at::arange(width * 2, at::kFloat) + base).reshape({width, 2});
    return std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(vals, 1),
        at::tensor({0, 1}, at::kInt).reshape({1, 2}),
        JaggedRepr::Offsets);
  };
  auto width3 = makeFragment(3, 0.0f);
  auto width5 = makeFragment(5, 100.0f);

  TensorCatOptions padOpts;
  padOpts.padNonBatchDims = true;
  auto result = width3->cat(width5, padOpts);

  auto expected = at::zeros({5, 4}, at::kFloat);
  expected.narrow(1, 0, 2).narrow(0, 0, 3).copy_(
      as<const DenseTensor>(width3->values().get())->tensor());
  expected.narrow(1, 2, 2).copy_(
      as<const DenseTensor>(width5->values().get())->tensor());
  const auto* jt = as<const JaggedTensor>(result.get());
  EXPECT_TRUE(
      as<const DenseTensor>(jt->values().get())->tensor().equal(expected));
}

TEST(JaggedTensorTest, catMany2DIgnoresValueShapeOfEmptyInputs) {
  // Feature 0 holds two rows of width 3; feature 1 has no values in any input.
  auto populatedVals = at::arange(6, at::kFloat).reshape({2, 3});
  const auto populatedLengths =
      at::tensor({1, 1, 0, 0}, at::kInt).reshape({2, 2});
  auto populated = std::make_shared<JaggedTensor>(
      std::make_shared<DenseTensor>(populatedVals, 0),
      populatedLengths,
      JaggedRepr::Lengths);

  // An empty batch may carry placeholder values of another shape: a zero-width
  // embedding sentinel or a 1D empty tensor. With no rows to concatenate, an
  // unpadded cat() accepts them.
  for (const auto& placeholder :
       {at::empty({0, 0}, at::kFloat), at::empty({0}, at::kFloat)}) {
    auto emptyBatch = std::make_shared<JaggedTensor>(
        std::make_shared<DenseTensor>(placeholder, 0),
        at::zeros({2, 0}, at::kInt),
        JaggedRepr::Lengths);
    auto result = emptyBatch->cat(populated);
    const auto* jt = as<const JaggedTensor>(result.get());
    EXPECT_TRUE(jt->lengths().equal(populatedLengths));
    EXPECT_TRUE(
        as<const DenseTensor>(jt->values().get())
            ->tensor()
            .equal(populatedVals));
  }
}

TEST(JaggedTensorTest, sliceAndCat2DStartEndOffsetTensor) {
  auto makePairs = [](const std::vector<int64_t>& flat) {
    return std::make_shared<StartEndOffsetTensor>(
        at::tensor(flat, at::kLong)
            .reshape({static_cast<int64_t>(flat.size() / 2), 2}));
  };

  // F=2, B=2 each.
  // a: F0=[1, 1], F1=[0, 2] -> 4 pairs.
  // b: F0=[1, 0], F1=[1, 1] -> 3 pairs.
  auto aVals = makePairs({0, 2, 2, 5, 5, 7, 7, 10});
  auto bVals = makePairs({0, 3, 3, 4, 4, 8});
  auto a = std::make_shared<JaggedTensor>(
      aVals,
      at::tensor({1, 1, 0, 2}, at::kInt).reshape({2, 2}),
      JaggedRepr::Lengths);
  auto b = std::make_shared<JaggedTensor>(
      bVals,
      at::tensor({1, 0, 1, 1}, at::kInt).reshape({2, 2}),
      JaggedRepr::Lengths);

  // 2D slice(): shifted StartEndOffsetTensor in feature order.
  auto sliced = a->slice(1, 1);
  const auto* slicedJt = as<const JaggedTensor>(sliced.get());
  EXPECT_EQ(slicedJt->values()->serializationTag(), kStartEndOffsetTag);
  const auto* slicedSeo =
      try_as<const StartEndOffsetTensor>(slicedJt->values().get());
  ASSERT_NE(slicedSeo, nullptr);
  auto expectedSliceVals = aVals->slice(1, 1)->cat(aVals->slice(2, 2));
  EXPECT_TRUE(slicedSeo->tensor().equal(
      as<const StartEndOffsetTensor>(expectedSliceVals.get())->tensor()));

  // 2D cat(): shifted StartEndOffsetTensor in (feature, input) order.
  auto catted = a->cat(b);
  const auto* catJt = as<const JaggedTensor>(catted.get());
  EXPECT_EQ(catJt->values()->serializationTag(), kStartEndOffsetTag);
  const auto* catSeo =
      try_as<const StartEndOffsetTensor>(catJt->values().get());
  ASSERT_NE(catSeo, nullptr);
  std::vector<TensorPtr> catPieces = {
      bVals->slice(0, 1), aVals->slice(2, 2), bVals->slice(1, 2)};
  auto expectedCatVals =
      aVals->slice(0, 2)->cat(std::span<const TensorPtr>(catPieces));
  EXPECT_TRUE(catSeo->tensor().equal(
      as<const StartEndOffsetTensor>(expectedCatVals.get())->tensor()));

  // 2D cat() whose only non-empty slice comes from one input.
  auto onePairVals = makePairs({5, 7});
  auto onePair = std::make_shared<JaggedTensor>(
      onePairVals,
      at::tensor({1, 0}, at::kInt).reshape({2, 1}),
      JaggedRepr::Lengths);
  auto noPairs = std::make_shared<JaggedTensor>(
      makePairs({}), at::zeros({2, 1}, at::kInt), JaggedRepr::Lengths);
  auto singleCat = noPairs->cat(onePair);
  const auto* singleSeo = try_as<const StartEndOffsetTensor>(
      as<const JaggedTensor>(singleCat.get())->values().get());
  ASSERT_NE(singleSeo, nullptr);
  EXPECT_TRUE(singleSeo->tensor().equal(onePairVals->tensor()));
}

} // namespace
} // namespace facebook::a11
