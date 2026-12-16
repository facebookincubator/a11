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
#include <utility>
#include <vector>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/encoder/JaggedSinks.h"
#include "a11/encoder/MetadataBuilder.h"

namespace facebook::a11::detail {
namespace {

// These exercise the sinks through their own API rather than through an
// encode.  ValidatingOpaqueSink in particular is reachable from production
// only behind a registered OPAQUE payload, and a payload can misbehave in one
// way at a time -- so driving the sink by hand is the only way to reach every
// rule it enforces, and to say which rule rejected a given drive.

// EXPECT_THROW only proves that something threw, and these checks sit next to
// each other. The message is what distinguishes them.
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

// ---------------------------------------------------------------------------
// TensorSink
// ---------------------------------------------------------------------------

// Drives `sink` as a leaf holding one value per row: row N gets value N * 10.
void driveLeaf(TensorSink& sink, int64_t numRows) {
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(numRows, base);
  for (int64_t row = 0; row < numRows; ++row) {
    boundaries[row] = sink.boundaryRepr() == JaggedRepr::Lengths ? 1 : row;
  }
  auto* values =
      reinterpret_cast<int64_t*>(sink.reserveValues(numRows, at::kLong));
  for (int64_t row = 0; row < numRows; ++row) {
    values[row] = row * 10;
  }
  sink.commit(numRows);
  sink.commitOffsets(numRows);
}

TEST(TensorSinkTest, wrapsPlainValuesInAJaggedTensor) {
  TensorSink sink(JaggedRepr::Offsets);
  driveLeaf(sink, 3);

  const auto result = std::move(sink).takeResult();
  const auto* jagged = as<const JaggedTensor>(result.get());
  EXPECT_TRUE(at::equal(jagged->offsets(), at::tensor({0L, 1L, 2L})));
  EXPECT_TRUE(
      at::equal(
          as<const DenseTensor>(jagged->values().get())->tensor(),
          at::tensor({0L, 10L, 20L})));
}

TEST(TensorSinkTest, reservingWeightsYieldsAWeightedLeaf) {
  TensorSink sink(JaggedRepr::Offsets);
  int64_t base = -1;
  sink.reserveOffsets(2, base)[0] = 0;
  sink.reserveValues(2, at::kLong);
  sink.reserveWeights(2, at::kFloat);
  sink.commit(2);
  sink.commitOffsets(2);

  const auto result = std::move(sink).takeResult();
  EXPECT_TRUE(
      is<const DenseWeightedTensor>(
          as<const JaggedTensor>(result.get())->values().get()));
}

TEST(TensorSinkTest, reservingAMaskYieldsAMaskedLeaf) {
  TensorSink sink(JaggedRepr::Offsets);
  int64_t base = -1;
  sink.reserveOffsets(2, base)[0] = 0;
  sink.reserveValues(2, at::kLong);
  sink.reserveMask(2);
  sink.commit(2);
  sink.commitOffsets(2);

  const auto result = std::move(sink).takeResult();
  EXPECT_TRUE(
      is<const DenseMaskedTensor>(
          as<const JaggedTensor>(result.get())->values().get()));
}

// The one-shot contract: a single fragment, so offsets are stored verbatim
// and the encoder is never asked to rebase them.
TEST(TensorSinkTest, alwaysHandsOutBaseZero) {
  TensorSink sink(JaggedRepr::Offsets);
  int64_t base = -1;
  sink.reserveOffsets(4, base);
  EXPECT_EQ(base, 0);
}

TEST(TensorSinkTest, reportsTheReprItWasBuiltWith) {
  EXPECT_EQ(
      TensorSink(JaggedRepr::Lengths).boundaryRepr(), JaggedRepr::Lengths);
}

// A nested chain inherits the column's repr at EVERY level: the legacy form
// wants lengths all the way down, not just on the outermost.
TEST(TensorSinkTest, innerLevelInheritsTheColumnRepr) {
  TensorSink sink(JaggedRepr::Lengths);
  EXPECT_EQ(sink.nestedInner()->boundaryRepr(), JaggedRepr::Lengths);
}

TEST(TensorSinkTest, nestedInnerIsStableAcrossCalls) {
  TensorSink sink(JaggedRepr::Offsets);
  EXPECT_EQ(sink.nestedInner(), sink.nestedInner());
}

TEST(TensorSinkTest, nestsTheInnerResultUnderTheOuterBoundaries) {
  TensorSink sink(JaggedRepr::Offsets);
  int64_t base = -1;
  auto* outer = sink.reserveOffsets(2, base);
  outer[0] = 0;
  outer[1] = 1;
  driveLeaf(*as<TensorSink>(sink.nestedInner()), 3);
  sink.commitOffsets(2);
  sink.commitNestedRows(3);

  const auto result = std::move(sink).takeResult();
  const auto* outerJagged = as<const JaggedTensor>(result.get());
  EXPECT_TRUE(at::equal(outerJagged->offsets(), at::tensor({0L, 1L})));
  EXPECT_TRUE(is<const JaggedTensor>(outerJagged->values().get()));
}

// JaggedTensor's ctor reads values->shape() before it can check for null, so
// an inner sink nobody drove has to be caught here rather than crashing.
TEST(TensorSinkTest, undrivenInnerYieldsNullRatherThanCrashing) {
  TensorSink sink(JaggedRepr::Offsets);
  int64_t base = -1;
  sink.reserveOffsets(1, base);
  sink.nestedInner();

  EXPECT_EQ(std::move(sink).takeResult(), nullptr);
}

TEST(TensorSinkTest, undrivenSinkYieldsNull) {
  EXPECT_EQ(std::move(TensorSink(JaggedRepr::Offsets)).takeResult(), nullptr);
}

// ---------------------------------------------------------------------------
// ValidatingOpaqueSink
// ---------------------------------------------------------------------------

// The types the sinks' encoder declares: int64 values, float weights.
constexpr encoder::OpaqueValueTypes kDeclaredTypes{
    .values = at::kLong,
    .weights = at::kFloat};

struct StubOptions {
  JaggedRepr repr{JaggedRepr::Offsets};
  // What the sink reports as the running count a streaming encoder must
  // rebase its offsets onto. Nonzero models a mid-batch slice.
  int64_t base{0};
  bool nullOffsets{false};
  bool refusesInner{false};
};

// Hands out writable storage and remembers nothing else: the validator is the
// subject here, so the wrapped sink stays out of the way.
class StubSink : public JaggedFeatureSink {
 public:
  explicit StubSink(StubOptions options = {}) : options_{options} {}

  [[nodiscard]] JaggedRepr boundaryRepr() const override {
    return options_.repr;
  }

  char* reserveValues(int64_t count, at::ScalarType /*dtype*/) override {
    values_.resize(static_cast<size_t>(count) * sizeof(int64_t));
    return values_.data();
  }

  char* reserveWeights(int64_t count, at::ScalarType /*dtype*/) override {
    weights_.resize(static_cast<size_t>(count) * sizeof(float));
    return weights_.data();
  }

  bool* reserveMask(int64_t count) override {
    mask_ = std::make_unique<bool[]>(static_cast<size_t>(count));
    return mask_.get();
  }

  int64_t* reserveOffsets(int64_t numRows, int64_t& outBase) override {
    outBase = options_.base;
    boundaries_.assign(static_cast<size_t>(numRows), 0);
    return options_.nullOffsets ? nullptr : boundaries_.data();
  }

  void commit(int64_t /*numValues*/) override {}

  void commitOffsets(int64_t /*numRows*/) override {}

  void commitNestedRows(int64_t /*numInnerRows*/) override {}

  JaggedFeatureSink* nestedInner() override {
    if (options_.refusesInner) {
      return nullptr;
    }
    if (inner_ == nullptr) {
      inner_ = std::make_unique<StubSink>(options_);
    }
    return inner_.get();
  }

 private:
  const StubOptions options_;
  std::vector<char> values_;
  std::vector<char> weights_;
  // std::vector<bool> is a bitfield and cannot hand out a bool*.
  std::unique_ptr<bool[]> mask_;
  std::vector<int64_t> boundaries_;
  std::unique_ptr<StubSink> inner_;
};

encoder::JaggedFeatureMetadata metaOf(encoder::JaggedFeature jagged) {
  auto column = jagged.build();
  return *(*column.encoding()).jagged();
}

encoder::JaggedFeatureMetadata denseMeta(
    encoder::DenseFeature dense = encoder::DenseFeature().skipNulls()) {
  return metaOf(encoder::JaggedFeature().valueEncoding(std::move(dense)));
}

encoder::JaggedFeatureMetadata lengthsDenseMeta() {
  return metaOf(
      encoder::JaggedFeature().lengths().valueEncoding(
          encoder::DenseFeature().skipNulls()));
}

encoder::JaggedFeatureMetadata nestedMeta() {
  return metaOf(
      encoder::JaggedFeature().valueEncoding(
          encoder::JaggedFeature().valueEncoding(
              encoder::DenseFeature().skipNulls())));
}

// Spreads `numValues` across `numRows` in whichever representation the sink
// asked for, writing what a well-behaved encoder would.
void writeBoundaries(
    JaggedRepr repr,
    int64_t* boundaries,
    int64_t base,
    int64_t numRows,
    int64_t numValues) {
  for (int64_t row = 0; row < numRows; ++row) {
    boundaries[row] = repr == JaggedRepr::Lengths
        ? (numValues * (row + 1)) / numRows - (numValues * row) / numRows
        : base + (numValues * row) / numRows;
  }
}

struct DrivePlan {
  int64_t numRows{2};
  int64_t numValues{2};
  bool weights{false};
  bool mask{false};
};

// A drive that satisfies every rule, so a test only has to perturb the one
// thing it is about.
void driveWellFormed(ValidatingOpaqueSink& sink, DrivePlan plan = {}) {
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(plan.numRows, base);
  writeBoundaries(
      sink.boundaryRepr(), boundaries, base, plan.numRows, plan.numValues);
  sink.reserveValues(plan.numValues, at::kLong);
  if (plan.weights) {
    sink.reserveWeights(plan.numValues, at::kFloat);
  }
  if (plan.mask) {
    sink.reserveMask(plan.numValues);
  }
  sink.commit(plan.numValues);
  sink.commitOffsets(plan.numRows);
}

TEST(ValidatingOpaqueSinkTest, acceptsAWellFormedDenseDrive) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.numRows = 3, .numValues = 5});

  EXPECT_NO_THROW(sink.validate(3, denseMeta()));
}

TEST(ValidatingOpaqueSinkTest, acceptsALengthsDrive) {
  StubSink stub({.repr = JaggedRepr::Lengths});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.numRows = 3, .numValues = 5});

  EXPECT_NO_THROW(sink.validate(3, lengthsDenseMeta()));
}

TEST(ValidatingOpaqueSinkTest, acceptsValidatedBoundarySummary) {
  StubSink stub({.repr = JaggedRepr::Lengths});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(3, base);
  writeBoundaries(sink.boundaryRepr(), boundaries, base, 3, 5);
  sink.reserveValues(5, at::kLong);
  sink.commit(5);
  sink.commitValidatedOffsets(3, 5);

  EXPECT_NO_THROW(sink.validate(3, lengthsDenseMeta()));
}

TEST(ValidatingOpaqueSinkTest, rejectsMismatchedBoundarySummary) {
  StubSink stub({.repr = JaggedRepr::Lengths});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(3, base);
  writeBoundaries(sink.boundaryRepr(), boundaries, base, 3, 5);
  sink.reserveValues(5, at::kLong);
  sink.commit(5);
  sink.commitValidatedOffsets(3, 4);

  expectThrowsWith(
      [&] { sink.validate(3, lengthsDenseMeta()); },
      "opaque encoder boundary summary does not cover feature 7 values");
}

// A streaming slice starts partway through the batch, so its offsets are
// rebased onto the running count rather than starting at zero.
TEST(ValidatingOpaqueSinkTest, acceptsOffsetsRebasedOntoANonZeroBase) {
  StubSink stub({.base = 100});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.numRows = 3, .numValues = 5});

  EXPECT_NO_THROW(sink.validate(3, denseMeta()));
}

TEST(ValidatingOpaqueSinkTest, acceptsAnEmptyDrive) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.numRows = 0, .numValues = 0});

  EXPECT_NO_THROW(sink.validate(0, denseMeta()));
}

TEST(ValidatingOpaqueSinkTest, acceptsDeclaredWeights) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.weights = true});

  EXPECT_NO_THROW(
      sink.validate(2, denseMeta(encoder::DenseFeature().weighted())));
}

TEST(ValidatingOpaqueSinkTest, acceptsADeclaredMask) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.mask = true});

  EXPECT_NO_THROW(
      sink.validate(2, denseMeta(encoder::DenseFeature().addMask())));
}

TEST(ValidatingOpaqueSinkTest, acceptsANestedDrive) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* outer = sink.reserveOffsets(2, base);
  writeBoundaries(sink.boundaryRepr(), outer, base, 2, 3);
  sink.commitOffsets(2);
  auto* inner = as<ValidatingOpaqueSink>(sink.nestedInner());
  driveWellFormed(*inner, {.numRows = 3, .numValues = 6});
  sink.commitNestedRows(3);

  EXPECT_NO_THROW(sink.validate(2, nestedMeta()));
}

// A flat drive of a declared nested level is a missing level.
TEST(ValidatingOpaqueSinkTest, rejectsAFlatDriveOfANestedLevel) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink);

  expectThrowsWith(
      [&] { sink.validate(2, nestedMeta()); },
      "opaque encoder omitted a declared nested level for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsValuesCommittedForZeroRows) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  sink.reserveOffsets(0, base);
  sink.commitOffsets(0);
  sink.reserveValues(4, at::kLong);
  sink.commit(4);

  expectThrowsWith(
      [&] { sink.validate(0, denseMeta()); },
      "opaque encoder wrote values for zero rows of feature 7");
}

// --- reserve/commit called more than once ---

TEST(ValidatingOpaqueSinkTest, rejectsReservingValuesTwice) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  sink.reserveValues(2, at::kLong);

  expectThrowsWith(
      [&] { sink.reserveValues(2, at::kLong); },
      "feature 7 reserved values twice");
}

TEST(ValidatingOpaqueSinkTest, rejectsReservingWeightsTwice) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  sink.reserveWeights(2, at::kFloat);

  expectThrowsWith(
      [&] { sink.reserveWeights(2, at::kFloat); },
      "feature 7 reserved weights twice");
}

// --- buffers of a type other than the declared one ---

TEST(ValidatingOpaqueSinkTest, rejectsValuesOfAnUndeclaredType) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  expectThrowsWith(
      [&] { sink.reserveValues(2, at::kInt); },
      "feature 7 reserved values of a type other than its declared one");
}

TEST(ValidatingOpaqueSinkTest, rejectsWeightsOfAnUndeclaredType) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  expectThrowsWith(
      [&] { sink.reserveWeights(2, at::kDouble); },
      "feature 7 reserved weights of a type other than its declared one");
}

TEST(ValidatingOpaqueSinkTest, nestedLevelKeepsTheDeclaredTypes) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  auto* inner = sink.nestedInner();
  ASSERT_NE(inner, nullptr);
  expectThrowsWith(
      [&] { inner->reserveValues(2, at::kInt); },
      "feature 7 reserved values of a type other than its declared one");
}

TEST(ValidatingOpaqueSinkTest, rejectsReservingAMaskTwice) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  sink.reserveMask(2);

  expectThrowsWith(
      [&] { sink.reserveMask(2); }, "feature 7 reserved a mask twice");
}

TEST(ValidatingOpaqueSinkTest, rejectsReservingOffsetsTwice) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  sink.reserveOffsets(2, base);

  expectThrowsWith(
      [&] { sink.reserveOffsets(2, base); },
      "feature 7 reserved offsets twice");
}

TEST(ValidatingOpaqueSinkTest, rejectsCommittingValuesTwice) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  sink.commit(2);

  expectThrowsWith([&] { sink.commit(2); }, "feature 7 committed values twice");
}

TEST(ValidatingOpaqueSinkTest, rejectsCommittingOffsetsTwice) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink);

  expectThrowsWith(
      [&] { sink.commitOffsets(2); }, "feature 7 committed offsets twice");
}

TEST(ValidatingOpaqueSinkTest, rejectsCommittingNestedRowsTwice) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  sink.commitNestedRows(2);

  expectThrowsWith(
      [&] { sink.commitNestedRows(2); },
      "feature 7 committed nested rows twice");
}

// --- boundaries, checked as the rows are committed ---

TEST(ValidatingOpaqueSinkTest, rejectsCommittingADifferentRowCount) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  sink.reserveOffsets(2, base);

  expectThrowsWith(
      [&] { sink.commitOffsets(3); },
      "feature 7 reserved and committed different row counts");
}

TEST(ValidatingOpaqueSinkTest, rejectsNullOffsets) {
  StubSink stub({.nullOffsets = true});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  sink.reserveOffsets(2, base);

  expectThrowsWith(
      [&] { sink.commitOffsets(2); }, "feature 7 reserved null offsets");
}

TEST(ValidatingOpaqueSinkTest, rejectsOffsetsThatIgnoreTheSinkBase) {
  StubSink stub({.base = 100});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(2, base);
  boundaries[0] = 0;
  boundaries[1] = 1;

  expectThrowsWith(
      [&] { sink.commitOffsets(2); },
      "opaque encoder did not start feature 7 at the sink base");
}

TEST(ValidatingOpaqueSinkTest, rejectsDecreasingOffsets) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(3, base);
  boundaries[0] = base;
  boundaries[1] = base + 2;
  boundaries[2] = base + 1;

  expectThrowsWith(
      [&] { sink.commitOffsets(3); },
      "opaque encoder wrote decreasing offsets for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsANegativeLength) {
  StubSink stub({.repr = JaggedRepr::Lengths});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(2, base);
  boundaries[0] = 1;
  boundaries[1] = -1;

  expectThrowsWith(
      [&] { sink.commitOffsets(2); },
      "opaque encoder wrote a negative length for feature 7");
}

// --- totals, checked once the drive is over ---

TEST(ValidatingOpaqueSinkTest, rejectsOffsetsRunningPastTheValues) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(2, base);
  boundaries[0] = base;
  boundaries[1] = base + 9;
  sink.reserveValues(2, at::kLong);
  sink.commit(2);
  sink.commitOffsets(2);

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta()); },
      "opaque encoder wrote an offset past feature 7 values");
}

TEST(ValidatingOpaqueSinkTest, rejectsLengthsThatDoNotCoverTheValues) {
  StubSink stub({.repr = JaggedRepr::Lengths});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(2, base);
  boundaries[0] = 1;
  boundaries[1] = 1;
  sink.reserveValues(5, at::kLong);
  sink.commit(5);
  sink.commitOffsets(2);

  expectThrowsWith(
      [&] { sink.validate(2, lengthsDenseMeta()); },
      "opaque encoder lengths do not cover feature 7 values");
}

TEST(ValidatingOpaqueSinkTest, rejectsADriveThatNeverWroteBoundaries) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  sink.reserveValues(2, at::kLong);
  sink.commit(2);

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta()); },
      "opaque encoder did not write boundaries for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsTheWrongNumberOfRows) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.numRows = 2, .numValues = 2});

  expectThrowsWith(
      [&] { sink.validate(3, denseMeta()); },
      "opaque encoder drove the wrong number of rows for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsADriveThatNeverWroteValues) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(2, base);
  writeBoundaries(sink.boundaryRepr(), boundaries, base, 2, 2);
  sink.commitOffsets(2);

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta()); },
      "opaque encoder did not write values for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsCommittingADifferentValueCount) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(2, base);
  writeBoundaries(sink.boundaryRepr(), boundaries, base, 2, 2);
  sink.reserveValues(5, at::kLong);
  sink.commit(2);
  sink.commitOffsets(2);

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta()); },
      "opaque encoder reserved and committed different value counts for "
      "feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsMissingWeights) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink);

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta(encoder::DenseFeature().weighted())); },
      "opaque encoder did not write matching weights for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsWeightsSizedToADifferentValueCount) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* boundaries = sink.reserveOffsets(2, base);
  writeBoundaries(sink.boundaryRepr(), boundaries, base, 2, 2);
  sink.reserveValues(2, at::kLong);
  sink.reserveWeights(5, at::kFloat);
  sink.commit(2);
  sink.commitOffsets(2);

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta(encoder::DenseFeature().weighted())); },
      "opaque encoder did not write matching weights for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsAMissingMask) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink);

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta(encoder::DenseFeature().addMask())); },
      "opaque encoder did not write a matching mask for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsUndeclaredWeights) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.weights = true});

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta()); },
      "opaque encoder wrote undeclared weights or mask for feature 7");
}

TEST(ValidatingOpaqueSinkTest, rejectsAnUndeclaredMask) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink, {.mask = true});

  expectThrowsWith(
      [&] { sink.validate(2, denseMeta()); },
      "opaque encoder wrote undeclared weights or mask for feature 7");
}

// A nested outer level carries boundaries only, so values written there are
// not part of any declared shape.
TEST(ValidatingOpaqueSinkTest, rejectsOuterValuesOnANestedDrive) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* outer = sink.reserveOffsets(2, base);
  writeBoundaries(sink.boundaryRepr(), outer, base, 2, 3);
  sink.commitOffsets(2);
  sink.reserveValues(3, at::kLong);
  sink.commit(3);
  driveWellFormed(
      *as<ValidatingOpaqueSink>(sink.nestedInner()),
      {.numRows = 3, .numValues = 6});
  sink.commitNestedRows(3);

  expectThrowsWith(
      [&] { sink.validate(2, nestedMeta()); },
      "opaque encoder wrote values at the outer level of feature 7");
}

// Half a nested drive: the inner sink was taken but its rows never committed,
// so the outer boundaries index a level that was never closed.
TEST(ValidatingOpaqueSinkTest, rejectsAHalfDrivenNestedLevel) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* outer = sink.reserveOffsets(2, base);
  writeBoundaries(sink.boundaryRepr(), outer, base, 2, 3);
  sink.commitOffsets(2);
  driveWellFormed(
      *as<ValidatingOpaqueSink>(sink.nestedInner()),
      {.numRows = 3, .numValues = 6});

  expectThrowsWith(
      [&] { sink.validate(2, nestedMeta()); },
      "opaque encoder did not write the nested values for feature 7");
}

// The nested level answers for itself, so a violation down there names the
// same feature but comes out of the inner validator.
TEST(ValidatingOpaqueSinkTest, checksTheNestedLevelToo) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  int64_t base = -1;
  auto* outer = sink.reserveOffsets(2, base);
  writeBoundaries(sink.boundaryRepr(), outer, base, 2, 3);
  sink.commitOffsets(2);
  driveWellFormed(
      *as<ValidatingOpaqueSink>(sink.nestedInner()),
      {.numRows = 3, .numValues = 6, .weights = true});
  sink.commitNestedRows(3);

  expectThrowsWith(
      [&] { sink.validate(2, nestedMeta()); },
      "opaque encoder wrote undeclared weights or mask for feature 7");
}

// A sink with no inner level cannot be nested into; the validator has to pass
// that refusal through rather than wrapping a null.
TEST(ValidatingOpaqueSinkTest, passesThroughASinkThatRefusesToNest) {
  StubSink stub({.refusesInner = true});
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);

  EXPECT_EQ(sink.nestedInner(), nullptr);
}

TEST(ValidatingOpaqueSinkTest, nestedInnerIsStableAcrossCalls) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  EXPECT_EQ(sink.nestedInner(), sink.nestedInner());
}

TEST(ValidatingOpaqueSinkTest, rejectsAnEncodingWithNoValueEncoding) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink);

  // No builder can produce this, and nothing downstream could interpret it --
  // which is why the validator is the thing that has to say so.
  auto metadata = denseMeta();
  metadata.valueEncoding().reset();

  expectThrowsWith(
      [&] { sink.validate(2, metadata); },
      "opaque encoding for feature 7 has no value encoding");
}

// The validator accepts dense and jagged value encodings only.
TEST(
    ValidatingOpaqueSinkTest,
    rejectsAValueEncodingThatIsNeitherDenseNorJagged) {
  StubSink stub;
  ValidatingOpaqueSink sink(stub, /*featureId=*/7, kDeclaredTypes);
  driveWellFormed(sink);

  auto metadata = denseMeta();
  metadata.valueEncoding() = encoder::FeatureValueEncoding{};

  expectThrowsWith(
      [&] { sink.validate(2, metadata); },
      "opaque encoder only supports dense or jagged values for feature 7");
}

} // namespace
} // namespace facebook::a11::detail
