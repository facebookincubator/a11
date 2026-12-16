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

#include <random>
#include <vector>

#include <ATen/core/TensorBody.h>

#include "a11/DenseTensor.h"
#include "velox/vector/BaseVector.h"

namespace facebook::a11 {

// Extracts unique integer keys from a potentially encoded MapVector.  Handles
// DICTIONARY/CONSTANT wrapping at both the top level and on map keys via
// DecodedVector.  Returns the deduplicated keys as a sorted vector.
std::vector<int64_t> extractMapKeys(const velox::VectorPtr& vector);

// Extracts unique integer keys from a MapVector, takes a random subset,
// and optionally adds a non-existent key (999999) for missing-feature
// coverage.  Always returns at least one ID.
std::vector<int64_t> extractRandomFeatureIds(
    const velox::VectorPtr& vector,
    std::mt19937& rng);

// Compares dense encoding results between legacy (data + mask tensors) and a11
// (DenseMaskedTensor).  The a11 encoder propagates encoding-level nulls that
// the legacy converter does not.  This function:
//   1. Verifies a11 mask is a subset of legacy mask.
//   2. Verifies each extra null in a11 is traceable to either a ROW-level null
//      or a child encoding null (DICTIONARY/CONSTANT) on the input vector.
//   3. Compares data values only at commonly-valid positions.
void compareDenseWithLegacy(
    const at::Tensor& legacyData,
    const at::Tensor& legacyMask,
    const DenseMaskedTensor& a11Result,
    const velox::BaseVector& inputVector);

// Allocates an all-valid null buffer (mayHaveNulls() == true, zero nulls set)
// on the innermost leaf elements of `vector`, recursing through ROW / ARRAY /
// MAP (MAP flags both keys and values). Reproduces the production reader shape
// where a leaf carries a null buffer but no nulls -- forcing the SkipNulls
// encode path over null-free data. Assumes FLAT leaves; other (wrapper) leaf
// encodings fail.
void flagLeafElementsAllValid(const velox::VectorPtr& vector);

} // namespace facebook::a11
