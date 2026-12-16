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

#pragma once

#include "a11/TensorBase.h"
#include "a11/TensorShape.h"
#include "a11/fuzzer/TensorGenerator.h"

namespace facebook::a11 {

// Verifies algebraic invariants of A11 tensor operations using randomly
// generated tensors. Each verify* method generates tensors via the provided
// TensorGenerator and checks a specific invariant.
class TensorFuzzerInvariants {
 public:
  explicit TensorFuzzerInvariants(TensorGenerator& generator)
      : generator_(generator) {}

  // Slice a tensor into random consecutive parts, cat them back together,
  // and verify the result equals the original.
  void verifySliceCatRoundTrip(const TensorShapePtr& shape, int64_t batchSize);

  // Verify that cat is associative: a.cat(b).cat(c) == a.cat(b.cat(c)).
  void verifyCatAssociativity(const TensorShapePtr& shape);

  // Verify that toIValue() -> tensorFromIValue() produces an equal tensor.
  void verifySerializationRoundTrip(
      const TensorShapePtr& shape,
      int64_t batchSize);

  // Verify slice boundary conditions: full slice, single-element slices.
  void verifySliceBoundary(const TensorShapePtr& shape, int64_t batchSize);

  // Verify batchSize consistency across cat and slice operations.
  void verifyBatchSizeConsistency(
      const TensorShapePtr& shape,
      int64_t batchSize);

  // Verify N-way 2D JaggedTensor::cat() across Lengths/Offsets, same and mixed
  // int32/int64 boundary dtypes, empty fragments, explicit TensorCatOptions
  // (including padding options with nothing to pad), and Dense (1D, sliced,
  // strided, multi-dim, batchDim=1), Masked, Weighted, and StartEndOffsetTensor
  // values against an independent ground-truth oracle.
  void verifyJagged2DCatMany();

  // Verify 2D JaggedTensor::cat() with variable-width DenseTensor and
  // DenseMaskedTensor values under padNonBatchDims and
  // padZeroWidthNonBatchDims against values padded without cat(), and
  // optionally that unpadded cat rejects mismatched widths.
  void verifyJagged2DPaddingCatMany(bool verifyUnpaddedThrows = true);

 private:
  TensorGenerator& generator_;
};

} // namespace facebook::a11
