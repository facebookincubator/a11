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

#include "a11/encoder/JaggedSinks.h"

#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/encoder/MetadataView.h"

namespace facebook::a11::detail {

JaggedRepr TensorSink::boundaryRepr() const {
  return repr_;
}

char* TensorSink::reserveValues(int64_t count, at::ScalarType dtype) {
  values_ = at::empty({count}, dtype);
  return static_cast<char*>(values_.data_ptr());
}

char* TensorSink::reserveWeights(int64_t count, at::ScalarType dtype) {
  weights_ = at::empty({count}, dtype);
  return static_cast<char*>(weights_.data_ptr());
}

bool* TensorSink::reserveMask(int64_t count) {
  mask_ = at::empty({count}, at::kBool);
  return mask_.data_ptr<bool>();
}

// One-shot: a single slice, so base = 0 (0-based offsets stored verbatim).
// Allocates the exact-size offsets tensor the builder writes into directly.
int64_t* TensorSink::reserveOffsets(int64_t numRows, int64_t& outBase) {
  outBase = 0;
  boundaries_ = at::empty({numRows}, at::kLong);
  return boundaries_.data_ptr<int64_t>();
}

void TensorSink::commitOffsets(int64_t /*numRows*/) {}

void TensorSink::commit(int64_t /*numValues*/) {
  TensorPtr values;
  if (weights_.defined()) {
    values = std::make_shared<DenseWeightedTensor>(
        std::move(values_), std::move(weights_), /*batchDimension=*/0);
  } else if (mask_.defined()) {
    values = std::make_shared<DenseMaskedTensor>(
        std::move(values_), std::move(mask_), /*batchDimension=*/0);
  } else {
    values =
        std::make_shared<DenseTensor>(std::move(values_), /*batchDimension=*/0);
  }
  result_ = std::make_shared<JaggedTensor>(
      std::move(values), std::move(boundaries_), repr_);
}

// One-shot: a single slice, so the running inner-row count is always 0 and
// outer offsets are built with base = 0 by reserveOffsets() (no rebasing).
// The inner level inherits the column's repr: the legacy form wants lengths
// at EVERY level of a nested chain, not just the outermost.
JaggedFeatureSink* TensorSink::nestedInner() {
  if (inner_ == nullptr) {
    inner_ = std::make_unique<TensorSink>(repr_);
  }
  return inner_.get();
}

void TensorSink::commitNestedRows(int64_t /*numInnerRows*/) {}

TensorPtr TensorSink::takeResult() && {
  if (inner_ != nullptr) {
    // An inner sink that was never driven yields a null tensor, and
    // JaggedTensor's ctor reads values->shape() in its TensorBase
    // initializer -- before validate() gets to check for null. Catch it here
    // and report the undriven sink instead of dereferencing null.
    auto innerResult = std::move(*inner_).takeResult();
    if (innerResult == nullptr) {
      return nullptr;
    }
    return std::make_shared<JaggedTensor>(
        std::move(innerResult), std::move(boundaries_), repr_);
  }
  return std::move(result_);
}

char* ValidatingOpaqueSink::reserveValues(int64_t count, at::ScalarType dtype) {
  A11_CHECK(!valuesReserved_, "feature {} reserved values twice", featureId_);
  A11_CHECK_EQ(
      dtype,
      valueTypes_.values,
      "feature {} reserved values of a type other than its declared one",
      featureId_);
  valuesReserved_ = true;
  reservedValues_ = count;
  return sink_.reserveValues(count, dtype);
}

char* ValidatingOpaqueSink::reserveWeights(
    int64_t count,
    at::ScalarType dtype) {
  A11_CHECK(!weightsReserved_, "feature {} reserved weights twice", featureId_);
  A11_CHECK_EQ(
      dtype,
      valueTypes_.weights,
      "feature {} reserved weights of a type other than its declared one",
      featureId_);
  weightsReserved_ = true;
  reservedWeights_ = count;
  return sink_.reserveWeights(count, dtype);
}

bool* ValidatingOpaqueSink::reserveMask(int64_t count) {
  A11_CHECK(!maskReserved_, "feature {} reserved a mask twice", featureId_);
  maskReserved_ = true;
  reservedMask_ = count;
  return sink_.reserveMask(count);
}

int64_t* ValidatingOpaqueSink::reserveOffsets(
    int64_t numRows,
    int64_t& outBase) {
  A11_CHECK(!offsetsReserved_, "feature {} reserved offsets twice", featureId_);
  offsetsReserved_ = true;
  reservedRows_ = numRows;
  reservedBoundaries_ = sink_.reserveOffsets(numRows, outBase);
  boundaryBase_ = outBase;
  return reservedBoundaries_;
}

void ValidatingOpaqueSink::commit(int64_t numValues) {
  A11_CHECK(!valuesCommitted_, "feature {} committed values twice", featureId_);
  valuesCommitted_ = true;
  committedValues_ = numValues;
  sink_.commit(numValues);
}

void ValidatingOpaqueSink::commitOffsets(int64_t numRows) {
  commitOffsetsImpl(numRows, std::nullopt);
}

void ValidatingOpaqueSink::commitValidatedOffsets(
    int64_t numRows,
    int64_t childCount) {
  A11_CHECK_GE(childCount, 0);
  commitOffsetsImpl(numRows, childCount);
}

void ValidatingOpaqueSink::commitOffsetsImpl(
    int64_t numRows,
    std::optional<int64_t> validatedChildCount) {
  A11_CHECK(
      !offsetsCommitted_, "feature {} committed offsets twice", featureId_);
  A11_CHECK_EQ(
      numRows,
      reservedRows_,
      "feature {} reserved and committed different row counts",
      featureId_);
  if (numRows > 0) {
    A11_CHECK(
        reservedBoundaries_ != nullptr,
        "feature {} reserved null offsets",
        featureId_);
    if (validatedChildCount) {
      validatedChildCount_ = *validatedChildCount;
    } else {
      // Checked in place while the encoder's buffer is still live. Everything
      // validate() needs afterwards reduces to a couple of scalars.
      scanBoundaries(reservedBoundaries_, numRows);
    }
  } else if (validatedChildCount) {
    validatedChildCount_ = *validatedChildCount;
  }
  offsetsCommitted_ = true;
  committedRows_ = numRows;
  sink_.commitOffsets(numRows);
  reservedBoundaries_ = nullptr;
}

JaggedFeatureSink* FOLLY_NULLABLE ValidatingOpaqueSink::nestedInner() {
  auto* inner = sink_.nestedInner();
  if (inner == nullptr) {
    return nullptr;
  }
  if (inner_ == nullptr) {
    inner_ =
        std::make_unique<ValidatingOpaqueSink>(*inner, featureId_, valueTypes_);
  }
  return inner_.get();
}

void ValidatingOpaqueSink::commitNestedRows(int64_t numInnerRows) {
  A11_CHECK(
      !nestedRowsCommitted_,
      "feature {} committed nested rows twice",
      featureId_);
  nestedRowsCommitted_ = true;
  committedNestedRows_ = numInnerRows;
  sink_.commitNestedRows(numInnerRows);
}

JaggedRepr ValidatingOpaqueSink::boundaryRepr() const {
  return sink_.boundaryRepr();
}

void ValidatingOpaqueSink::validate(
    int64_t expectedRows,
    const encoder::JaggedFeatureMetadata& metadata) const {
  A11_CHECK(
      offsetsReserved_ && offsetsCommitted_,
      "opaque encoder did not write boundaries for feature {}",
      featureId_);
  A11_CHECK_EQ(
      committedRows_,
      expectedRows,
      "opaque encoder drove the wrong number of rows for feature {}",
      featureId_);
  A11_CHECK(
      metadata.valueEncoding().has_value(),
      "opaque encoding for feature {} has no value encoding",
      featureId_);

  const encoder::MetadataView values{*metadata.valueEncoding()};

  // A nested level the encoder drove.
  if (inner_ != nullptr || nestedRowsCommitted_) {
    A11_CHECK(
        nestedRowsCommitted_ && inner_ != nullptr,
        "opaque encoder did not write the nested values for feature {}",
        featureId_);
    A11_CHECK(
        values.isJagged(),
        "opaque encoder wrote an undeclared nested level for feature {}",
        featureId_);
    // A nested outer level carries boundaries only -- the values live one
    // level down. Without this the leaf rules below are skipped by the early
    // return, so anything written up here would go unexamined.
    A11_CHECK(
        !valuesReserved_ && !weightsReserved_ && !maskReserved_,
        "opaque encoder wrote values at the outer level of feature {}",
        featureId_);
    validateBoundaries(committedNestedRows_);
    inner_->validate(committedNestedRows_, values.asJagged());
    return;
  }

  A11_CHECK(
      !values.isJagged(),
      "opaque encoder omitted a declared nested level for feature {}",
      featureId_);
  A11_CHECK(
      values.isDense(),
      "opaque encoder only supports dense or jagged values for feature {}",
      featureId_);
  A11_CHECK(
      valuesReserved_ && valuesCommitted_,
      "opaque encoder did not write values for feature {}",
      featureId_);
  A11_CHECK_EQ(
      reservedValues_,
      committedValues_,
      "opaque encoder reserved and committed different value counts for "
      "feature {}",
      featureId_);
  validateBoundaries(committedValues_);

  if (values.isWeighted()) {
    A11_CHECK(
        weightsReserved_ && reservedWeights_ == committedValues_,
        "opaque encoder did not write matching weights for feature {}",
        featureId_);
  } else if (values.addsMask()) {
    A11_CHECK(
        maskReserved_ && reservedMask_ == committedValues_,
        "opaque encoder did not write a matching mask for feature {}",
        featureId_);
  } else {
    A11_CHECK(
        !weightsReserved_ && !maskReserved_,
        "opaque encoder wrote undeclared weights or mask for feature {}",
        featureId_);
  }
}

// The per-row rules are checked as the rows are committed; only the totals
// depend on the value count, which is not known until then.
void ValidatingOpaqueSink::validateBoundaries(int64_t childCount) const {
  if (validatedChildCount_) {
    A11_CHECK_EQ(
        *validatedChildCount_,
        childCount,
        "opaque encoder boundary summary does not cover feature {} values",
        featureId_);
  }
  if (committedRows_ == 0) {
    A11_CHECK_EQ(
        childCount,
        0,
        "opaque encoder wrote values for zero rows of feature {}",
        featureId_);
    return;
  }
  if (validatedChildCount_) {
    return;
  }
  if (boundaryRepr() == JaggedRepr::Lengths) {
    A11_CHECK_EQ(
        boundaryTotal_,
        childCount,
        "opaque encoder lengths do not cover feature {} values",
        featureId_);
    return;
  }
  A11_CHECK_LE(
      lastBoundary_,
      boundaryBase_ + childCount,
      "opaque encoder wrote an offset past feature {} values",
      featureId_);
}

void ValidatingOpaqueSink::scanBoundaries(
    const int64_t* FOLLY_NONNULL boundaries,
    int64_t numRows) {
  if (boundaryRepr() == JaggedRepr::Lengths) {
    boundaryTotal_ = 0;
    for (int64_t row = 0; row < numRows; ++row) {
      A11_CHECK_GE(
          boundaries[row],
          0,
          "opaque encoder wrote a negative length for feature {}",
          featureId_);
      boundaryTotal_ += boundaries[row];
    }
    return;
  }
  A11_CHECK_EQ(
      boundaries[0],
      boundaryBase_,
      "opaque encoder did not start feature {} at the sink base",
      featureId_);
  for (int64_t row = 1; row < numRows; ++row) {
    A11_CHECK_LE(
        boundaries[row - 1],
        boundaries[row],
        "opaque encoder wrote decreasing offsets for feature {}",
        featureId_);
  }
  lastBoundary_ = boundaries[numRows - 1];
}

void emitEmptyEvents(
    encoder::MetadataView items,
    int32_t numRows,
    at::ScalarType valueType,
    JaggedFeatureSink& sink) {
  // No events in any row.
  int64_t outerBase = 0;
  auto* outerOffsets = sink.reserveOffsets(numRows, outerBase);
  std::fill_n(
      outerOffsets,
      numRows,
      sink.boundaryRepr() == JaggedRepr::Offsets ? outerBase : 0);
  sink.commitOffsets(numRows);
  sink.commitNestedRows(0);

  // No items, with the weights or mask the items declare. A missing child has
  // no physical source type to infer from, so preserve the declared leaf kind.
  // Materialized EVENT arrays reject WEIGHTED, while an OPAQUE payload can
  // supply the matching weights when the feature appears.
  auto* inner = sink.nestedInner();
  A11_CHECK(inner != nullptr, "nested jagged encoding requires a nested sink");
  int64_t innerBase = 0;
  inner->reserveOffsets(0, innerBase);
  inner->reserveValues(0, valueType);
  if (items.isWeighted()) {
    inner->reserveWeights(0, at::kFloat);
  } else if (items.addsMask()) {
    inner->reserveMask(0);
  }
  inner->commit(0);
  inner->commitOffsets(0);
}

} // namespace facebook::a11::detail
