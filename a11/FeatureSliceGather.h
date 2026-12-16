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

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <ATen/ATen.h>

#include "a11/TensorBase.h"

namespace facebook::a11 {

// Computes per-feature (start, length) ranges into a feature-major flat values
// tensor for slicing batch rows [start, start + length) from a 2D [F, B]
// int32 or int64 lengths tensor. Throws if the window is not within [0, B], if
// a length is negative or above INT64_MAX / B, or if the lengths total more
// than INT64_MAX.
void computeFeatureSliceRanges(
    const at::Tensor& lengths,
    int64_t start,
    int64_t length,
    std::vector<int64_t>& starts,
    std::vector<int64_t>& lens);

// Gathers per-feature value slices [starts[f], starts[f] + lens[f]) into a
// single values tensor. Uses zero-copy when <= 1 feature is non-empty, direct
// memcpy for contiguous CPU DenseTensor values (batchDim == 0, kDenseTag), and
// a single flat N-way cat() fallback otherwise.
TensorPtr gatherFeatureSlices(
    const TensorPtr& values,
    std::span<const int64_t> starts,
    std::span<const int64_t> lens);

// Whether gatherContiguousCpuDenseSlices() can copy the rows of rawTensors:
// each is a contiguous CPU tensor with dim() >= 1 and the dtype and non-batch
// sizes of rawTensors[0]. A view with a storage offset qualifies.
bool canGatherContiguousCpuDenseSlices(std::span<const at::Tensor> rawTensors);

// Gathers rows [startsPerTensor[t][f], startsPerTensor[t][f] +
// lensPerTensor[t][f]) of N tensors (batchDim == 0) in feature-major (f, t)
// order into a new tensor of shape {totalLen, d1, d2, ...}, allocated with
// resolveAllocOptions(rawTensors[0], allocOptions). Throws unless
// canGatherContiguousCpuDenseSlices(rawTensors), every range is within its
// tensor's rows, and the ranges total totalLen rows.
at::Tensor gatherContiguousCpuDenseSlices(
    std::span<const at::Tensor> rawTensors,
    int64_t numFeatures,
    int64_t totalLen,
    std::span<const std::vector<int64_t>> startsPerTensor,
    std::span<const std::vector<int64_t>> lensPerTensor,
    const std::optional<at::TensorOptions>& allocOptions);

} // namespace facebook::a11
