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

#include "a11/encoder/TensorSchema.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"

namespace facebook::a11::detail {
namespace {

// A dynamic size.
constexpr std::optional<int64_t> kDynamic = std::nullopt;

// A [rows] dense schema of `valueType`, with no companion.
TensorSchemaPtr denseRows(at::ScalarType valueType) {
  return std::make_shared<DenseSchema>(
      valueType, DenseSchema::Companion::kNone, std::vector{kDynamic}, 0);
}

// A [rows] dense tensor of `valueType`.
TensorPtr denseRowsTensor(at::ScalarType valueType, int64_t rows = 3) {
  return std::make_shared<DenseTensor>(at::zeros({rows}, valueType), 0);
}

// Expects `schema` to match `tensor` and its shape to be `tensor`'s.
void expectMatches(const TensorSchema& schema, const TensorBase& tensor) {
  EXPECT_TRUE(schema.matches(tensor))
      << schema.toString() << " vs " << tensor.toString();
  EXPECT_TRUE(schema.shape()->equals(*tensor.shape()))
      << schema.shape()->toString() << " vs " << tensor.shape()->toString();
}

TEST(TensorSchemaTest, denseMatchesItsValueTypeAndCompanion) {
  // A [rows, 4] float tensor with a mask, batch dimension 0.
  const DenseSchema schema(
      at::kFloat, DenseSchema::Companion::kMask, {kDynamic, 4}, 0);
  expectMatches(
      schema,
      DenseMaskedTensor(
          at::zeros({5, 4}, at::kFloat), at::ones({5, 4}, at::kBool), 0));

  // Another value type, no mask, another width, or another batch dimension.
  EXPECT_FALSE(schema.matches(DenseMaskedTensor(
      at::zeros({5, 4}, at::kDouble), at::ones({5, 4}, at::kBool), 0)));
  EXPECT_FALSE(schema.matches(DenseTensor(at::zeros({5, 4}, at::kFloat), 0)));
  EXPECT_FALSE(schema.matches(DenseMaskedTensor(
      at::zeros({5, 3}, at::kFloat), at::ones({5, 3}, at::kBool), 0)));
  EXPECT_FALSE(schema.matches(DenseMaskedTensor(
      at::zeros({4, 5}, at::kFloat), at::ones({4, 5}, at::kBool), 1)));
}

TEST(TensorSchemaTest, denseDynamicSizesMatchAnySize) {
  // An embedding: [rows, D], D varying.
  const DenseSchema schema(
      at::kFloat, DenseSchema::Companion::kNone, {kDynamic, kDynamic}, 0);
  expectMatches(schema, DenseTensor(at::zeros({2, 8}, at::kFloat), 0));
  expectMatches(schema, DenseTensor(at::zeros({7, 64}, at::kFloat), 0));
  EXPECT_FALSE(schema.matches(DenseTensor(at::zeros({7}, at::kFloat), 0)));
}

TEST(TensorSchemaTest, denseWeightedMatchesItsWeightType) {
  const DenseSchema schema(
      at::kLong,
      DenseSchema::Companion::kWeights,
      {kDynamic},
      0,
      /*weightType=*/at::kFloat);
  expectMatches(
      schema,
      DenseWeightedTensor(
          at::zeros({3}, at::kLong), at::zeros({3}, at::kFloat), 0));
  EXPECT_FALSE(schema.matches(DenseWeightedTensor(
      at::zeros({3}, at::kLong), at::zeros({3}, at::kDouble), 0)));
}

TEST(TensorSchemaTest, denseRejectsAFixedBatchSizeOrStrayWeightType) {
  EXPECT_THROW(
      DenseSchema(at::kFloat, DenseSchema::Companion::kNone, {3}, 0), Error);
  EXPECT_THROW(
      DenseSchema(
          at::kFloat,
          DenseSchema::Companion::kNone,
          {kDynamic},
          0,
          /*weightType=*/at::kFloat),
      Error);
  EXPECT_THROW(
      DenseSchema(at::kFloat, DenseSchema::Companion::kWeights, {kDynamic}, 0),
      Error);
}

TEST(TensorSchemaTest, jaggedMatchesItsBoundariesAndValues) {
  const JaggedSchema schema(denseRows(at::kLong), JaggedRepr::Lengths);
  expectMatches(
      schema,
      JaggedTensor(
          denseRowsTensor(at::kLong, 3),
          at::tensor({1, 2}, at::kLong),
          JaggedRepr::Lengths));

  // Offsets instead, int32 boundaries, or float values.
  EXPECT_FALSE(schema.matches(JaggedTensor(
      denseRowsTensor(at::kLong, 3),
      at::tensor({0, 1}, at::kLong),
      JaggedRepr::Offsets)));
  EXPECT_FALSE(schema.matches(JaggedTensor(
      denseRowsTensor(at::kLong, 3),
      at::tensor({1, 2}, at::kInt),
      JaggedRepr::Lengths)));
  EXPECT_FALSE(schema.matches(JaggedTensor(
      denseRowsTensor(at::kFloat, 3),
      at::tensor({1, 2}, at::kLong),
      JaggedRepr::Lengths)));
}

TEST(TensorSchemaTest, keyedJaggedMatchesItsKeysAndIndexType) {
  const KeyedJaggedSchema schema({"a", "b"}, at::kInt, denseRows(at::kLong));
  expectMatches(
      schema,
      KeyedJaggedTensor(
          {"a", "b"},
          at::tensor({1, 0, 1, 1}, at::kInt).reshape({2, 2}),
          denseRowsTensor(at::kLong, 3)));

  // Other keys, or int64 lengths.
  EXPECT_FALSE(schema.matches(KeyedJaggedTensor(
      {"b", "a"},
      at::tensor({1, 0, 1, 1}, at::kInt).reshape({2, 2}),
      denseRowsTensor(at::kLong, 3))));
  EXPECT_FALSE(schema.matches(KeyedJaggedTensor(
      {"a", "b"},
      at::tensor({1, 0, 1, 1}, at::kLong).reshape({2, 2}),
      denseRowsTensor(at::kLong, 3))));
}

TEST(TensorSchemaTest, dictMatchesItsKeysInOrder) {
  const DictSchema<int64_t> schema(
      {{10, denseRows(at::kFloat)}, {20, denseRows(at::kLong)}});
  expectMatches(
      schema,
      DictTensor<int64_t>(
          {{10, denseRowsTensor(at::kFloat)},
           {20, denseRowsTensor(at::kLong)}}));

  // The keys swapped, a value of another type, or a key missing.
  EXPECT_FALSE(schema.matches(
      DictTensor<int64_t>(
          {{20, denseRowsTensor(at::kLong)},
           {10, denseRowsTensor(at::kFloat)}})));
  EXPECT_FALSE(schema.matches(
      DictTensor<int64_t>(
          {{10, denseRowsTensor(at::kFloat)},
           {20, denseRowsTensor(at::kFloat)}})));
  EXPECT_FALSE(
      schema.matches(DictTensor<int64_t>({{10, denseRowsTensor(at::kFloat)}})));

  // String keys are another dict kind.
  EXPECT_FALSE(schema.matches(
      DictTensor<std::string>(
          {{"10", denseRowsTensor(at::kFloat)},
           {"20", denseRowsTensor(at::kLong)}})));
  const DictSchema<std::string> stringSchema({{"x", denseRows(at::kFloat)}});
  expectMatches(
      stringSchema,
      DictTensor<std::string>({{"x", denseRowsTensor(at::kFloat)}}));
}

TEST(TensorSchemaTest, listMatchesEachElement) {
  const ListSchema schema({denseRows(at::kFloat), denseRows(at::kLong)});
  expectMatches(
      schema,
      ListTensor({denseRowsTensor(at::kFloat), denseRowsTensor(at::kLong)}));
  EXPECT_FALSE(schema.matches(ListTensor({denseRowsTensor(at::kFloat)})));
  EXPECT_FALSE(schema.matches(
      ListTensor({denseRowsTensor(at::kLong), denseRowsTensor(at::kFloat)})));
}

TEST(TensorSchemaTest, dedupMatchesItsValues) {
  const DedupSchema schema(denseRows(at::kFloat));
  expectMatches(
      schema,
      DedupTensor(
          denseRowsTensor(at::kFloat, 2), at::tensor({0, 1, 0}, at::kLong)));
  EXPECT_FALSE(schema.matches(DedupTensor(
      denseRowsTensor(at::kLong, 2), at::tensor({0, 1, 0}, at::kLong))));
}

TEST(TensorSchemaTest, kindsMatchOnlyTheirOwnTensors) {
  // Each schema rejects every other kind of tensor.
  const GenericNonTensorSchema generic;
  expectMatches(generic, GenericNonTensor({c10::IValue(1)}));
  EXPECT_FALSE(generic.matches(*denseRowsTensor(at::kFloat)));
  EXPECT_FALSE(
      denseRows(at::kFloat)->matches(GenericNonTensor({c10::IValue(1)})));
  EXPECT_FALSE(
      ListSchema({denseRows(at::kFloat)})
          .matches(DictTensor<int64_t>({{0, denseRowsTensor(at::kFloat)}})));
}

TEST(TensorSchemaTest, toStringNamesTypesAndSizes) {
  EXPECT_EQ(
      JaggedSchema(
          std::make_shared<DenseSchema>(
              at::kFloat,
              DenseSchema::Companion::kMask,
              std::vector{kDynamic, std::optional<int64_t>{4}},
              0),
          JaggedRepr::Offsets)
          .toString(),
      "JAGGED(DENSE_MASKED(Float[?, 4], batchDim=0), OFFSETS Long)");
}

} // namespace
} // namespace facebook::a11::detail
