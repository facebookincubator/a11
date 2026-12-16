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
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/StartEndOffsetTensor.h"

namespace facebook::a11 {
namespace {

TensorPtr makeDense(at::Tensor tensor) {
  return std::make_shared<DenseTensor>(std::move(tensor), 0);
}

TEST(DebugRowTest, denseUsesDeclaredBatchDimension) {
  DenseTensor tensor(
      at::tensor({1, 2, 3, 4, 5, 6}, at::kLong).reshape({2, 3}), 1);

  EXPECT_EQ(tensor.debugRow(0), "[1, 4]");
  EXPECT_EQ(tensor.debugRow(1), "[2, 5]");
  EXPECT_EQ(tensor.debugRow(2), "[3, 6]");
  EXPECT_THROW(tensor.debugRow(-1), Error);
  EXPECT_THROW(tensor.debugRow(3), Error);
}

TEST(DebugRowTest, denseNamesUnsupportedScalarTypes) {
  DenseTensor tensor(at::empty({1}, at::kComplexFloat), 0);

  EXPECT_NE(tensor.debugRow(0).find("<unsupported dtype="), std::string::npos);
}

TEST(DebugRowTest, floatingPointPrecisionIsConfigurable) {
  DenseTensor floatTensor(at::tensor({1.23456789F}, at::kFloat), 0);
  DenseTensor doubleTensor(at::tensor({1.23456789}, at::kDouble), 0);
  GenericNonTensor generic({c10::IValue(1.23456789)});
  const TensorDebugOptions options{.floatingPointPrecision = 4};

  EXPECT_EQ(doubleTensor.debugRow(0), "1.23457");
  EXPECT_EQ(floatTensor.debugRow(0, options), "1.235");
  EXPECT_EQ(doubleTensor.debugRow(0, options), "1.235");
  EXPECT_EQ(generic.debugRow(0, options), "1.235");
}

TEST(DebugRowTest, denseVariantsIncludeCompanionValues) {
  DenseMaskedTensor masked(
      at::tensor({1, 2, 3, 4}, at::kLong).reshape({2, 2}),
      at::tensor({1, 1, 0, 0}, at::kInt).to(at::kBool).reshape({2, 2}),
      1);
  DenseWeightedTensor weighted(
      at::tensor({1, 2, 3, 4}, at::kLong).reshape({2, 2}),
      at::tensor({0.1F, 0.2F, 0.3F, 0.4F}).reshape({2, 2}),
      1);
  StartEndOffsetTensor offsets(
      at::tensor({0, 2, 2, 5}, at::kLong).reshape({2, 2}));

  EXPECT_EQ(masked.debugRow(0), "[1, 3] mask=[true, false]");
  EXPECT_EQ(weighted.debugRow(1), "[2, 4] weights=[0.2, 0.4]");
  EXPECT_EQ(offsets.debugRow(1), "[2, 5]");
}

TEST(DebugRowTest, jaggedSupportsOffsetsAndLengths) {
  const auto values = makeDense(at::tensor({10, 11, 20, 21, 22}, at::kLong));
  JaggedTensor offsets(values, at::tensor({0, 2, 2}, at::kLong));
  JaggedTensor lengths(
      values, at::tensor({2, 0, 3}, at::kLong), JaggedRepr::Lengths);

  for (const auto* tensor : {&offsets, &lengths}) {
    EXPECT_EQ(tensor->debugRow(0), "[10, 11]");
    EXPECT_EQ(tensor->debugRow(1), "[]");
    EXPECT_EQ(tensor->debugRow(2), "[20, 21, 22]");
    EXPECT_THROW(tensor->debugRow(3), Error);
  }
}

TEST(DebugRowTest, singleFeatureJaggedHonorsMaxChildren) {
  const auto values = makeDense(at::tensor({10, 11}, at::kLong));
  JaggedTensor offsets(values, at::tensor({0}, at::kLong));
  JaggedTensor lengths(values, at::tensor({2}, at::kLong), JaggedRepr::Lengths);

  for (const auto* tensor : {&offsets, &lengths}) {
    EXPECT_EQ(
        tensor->debugRow(0, TensorDebugOptions{.maxChildren = 0}),
        "[...(1 features)]");
  }
}

TEST(DebugRowTest, multiFeatureJaggedPreservesFeaturePositions) {
  const auto values =
      makeDense(at::tensor({10, 11, 12, 20, 21, 22}, at::kLong));
  JaggedTensor offsets(
      values, at::tensor({0, 2, 3, 4}, at::kLong).reshape({2, 2}));
  JaggedTensor lengths(
      values,
      at::tensor({2, 1, 1, 2}, at::kLong).reshape({2, 2}),
      JaggedRepr::Lengths);
  const auto nonContiguousLengths =
      at::tensor({2, 1, 1, 2}, at::kInt).reshape({2, 2}).transpose(0, 1);
  ASSERT_FALSE(nonContiguousLengths.is_contiguous());
  JaggedTensor int32Lengths(values, nonContiguousLengths, JaggedRepr::Lengths);

  for (const auto* tensor : {&offsets, &lengths, &int32Lengths}) {
    EXPECT_EQ(tensor->debugRow(0), "[[10, 11], [20]]");
    EXPECT_EQ(tensor->debugRow(1), "[[12], [21, 22]]");
  }
}

TEST(DebugRowTest, zeroFeatureJaggedRetainsItsLogicalRows) {
  JaggedTensor tensor(
      makeDense(at::empty({0}, at::kLong)), at::zeros({0, 2}, at::kLong));

  EXPECT_EQ(tensor.batchSize(), 2);
  EXPECT_EQ(tensor.debugRow(0), "[]");
  EXPECT_EQ(tensor.debugRow(1), "[]");
}

TEST(DebugRowTest, dedupUsesTheReferencedValueRow) {
  DedupTensor tensor(
      makeDense(at::tensor({10, 20, 30}, at::kLong)),
      at::tensor({2, 0, 1}, at::kLong));

  EXPECT_EQ(tensor.debugRow(0), "dedup(idx=2, 30)");
  EXPECT_EQ(tensor.debugRow(1), "dedup(idx=0, 10)");
  EXPECT_EQ(tensor.debugRow(2), "dedup(idx=1, 20)");
}

TEST(DebugRowTest, keyedJaggedUsesFeatureMajorLengths) {
  const auto lengths =
      at::tensor({2, 1, 0, 2, 1, 0}, at::kInt).reshape({3, 2}).transpose(0, 1);
  ASSERT_FALSE(lengths.is_contiguous());
  KeyedJaggedTensor tensor(
      {"f0", "f1"},
      lengths,
      makeDense(at::tensor({10, 11, 12, 20, 21, 22}, at::kLong)));

  EXPECT_EQ(tensor.debugRow(0), R"({"f0":[10, 11], "f1":[20]})");
  EXPECT_EQ(tensor.debugRow(1), R"({"f0":[], "f1":[21, 22]})");
  EXPECT_EQ(tensor.debugRow(2), R"({"f0":[12], "f1":[]})");
  EXPECT_EQ(
      tensor.debugRow(0, TensorDebugOptions{.maxChildren = 1}),
      R"({"f0":[10, 11], ...(2 keys)})");
}

TEST(DebugRowTest, containersAndGenericValuesRecurseByRow) {
  std::vector<DictStringTensor::TEntry> entries;
  entries.emplace_back("a", makeDense(at::tensor({10, 11}, at::kLong)));
  entries.emplace_back("b", makeDense(at::tensor({20, 21}, at::kLong)));
  DictStringTensor dict(std::move(entries));
  ListTensor list(
      {makeDense(at::tensor({10, 11}, at::kLong)),
       makeDense(at::tensor({20}, at::kLong))},
      2);
  GenericNonTensor generic(
      {c10::IValue(7), c10::IValue(std::string{"hello"}), c10::IValue()});

  EXPECT_EQ(dict.debugRow(1), R"({"a":11, "b":21})");
  EXPECT_EQ(list.debugRow(0), "[10, 20]");
  EXPECT_EQ(list.debugRow(1), "[11, N/A]");
  EXPECT_EQ(generic.debugRow(0), "7");
  EXPECT_EQ(generic.debugRow(1), "\"hello\"");
  EXPECT_EQ(generic.debugRow(2), "None");
}

TEST(DebugRowTest, genericFormatsNamedTupleRows) {
  const std::vector<std::string> fieldNames{"id", "value"};
  const std::vector<c10::TypePtr> fieldTypes{
      c10::IntType::get(), c10::StringType::get()};
  const auto rowType = c10::TupleType::createNamed(
      c10::QualifiedName{"DebugRow"}, fieldNames, fieldTypes);
  auto row = c10::ivalue::Tuple::createNamed(
      {c10::IValue(7), c10::IValue(std::string{"hello"})}, rowType);
  GenericNonTensor tensor(std::vector<c10::IValue>{c10::IValue(row)}, rowType);

  EXPECT_EQ(tensor.debugRow(0), "(7, \"hello\")");
}

TEST(DebugRowTest, stringTruncationPreservesUtf8CodePoints) {
  GenericNonTensor tensor({c10::IValue(
      std::string{"ab\xF0\x9F\x8D\x80"
                  "z"})});

  EXPECT_EQ(
      tensor.debugRow(0, TensorDebugOptions{.maxStringLength = 4}),
      "\"ab...(7 bytes)\"");
  EXPECT_EQ(
      tensor.debugRow(0, TensorDebugOptions{.maxStringLength = 6}),
      "\"ab\xF0\x9F\x8D\x80...(7 bytes)\"");
}

TEST(DebugRowTest, optionsBoundLargeRowsAndContainers) {
  DenseTensor dense(at::tensor({1, 2, 3, 4}, at::kLong).reshape({1, 4}), 0);
  ListTensor list(
      {makeDense(at::tensor({10}, at::kLong)),
       makeDense(at::tensor({20}, at::kLong)),
       makeDense(at::tensor({30}, at::kLong))});
  GenericNonTensor generic({c10::IValue(std::string{"hello"})});
  const TensorDebugOptions options{.maxValues = 2, .maxChildren = 2};

  EXPECT_EQ(dense.debugRow(0, options), "[1, 2, ...(4 total)]");
  EXPECT_EQ(list.debugRow(0, options), "[10, 20, ...(3 items)]");
  EXPECT_EQ(
      list.debugRow(0, TensorDebugOptions{.maxDepth = 0}),
      "[<max depth>, <max depth>, <max depth>]");
  EXPECT_EQ(
      generic.debugRow(
          0, TensorDebugOptions{.maxStringLength = 3, .maxDepth = 8}),
      "\"hel...(5 bytes)\"");

  DenseTensor scalar(at::tensor({1}, at::kLong), 0);
  EXPECT_EQ(
      scalar.debugRow(0, TensorDebugOptions{.maxValues = 0}), "...(1 total)");
}

} // namespace
} // namespace facebook::a11
