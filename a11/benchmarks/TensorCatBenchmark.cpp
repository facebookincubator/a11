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

// Microbenchmarks for TensorPtr cat() with and without padNonBatchDims.
//
// Three scenarios per tensor type:
//   sameDims_noPad:  all fragments have equal non-batch dims, padding disabled
//   sameDims_pad:    all fragments have equal non-batch dims, padding enabled
//   diffDims_pad:    fragments have varying non-batch dims, padding enabled
//
// Run:
//   buck run @mode/opt //a11/benchmarks:tensor_cat_benchmark

#include "a11/Cat.h"
#include "a11/DenseTensor.h"
#include "folly/Benchmark.h"
#include "folly/init/Init.h"

DEFINE_uint32(num_fragments, 10, "Number of tensor fragments to cat");
DEFINE_uint32(batch_size, 512, "Batch size per fragment");
DEFINE_uint32(non_batch_dim, 128, "Non-batch dimension size");

namespace facebook::a11 {
namespace {

std::vector<TensorPtr> makeFragments(
    uint32_t numFragments,
    uint32_t batchSize,
    uint32_t nonBatchDim,
    bool varyDims,
    bool withMask) {
  std::vector<TensorPtr> fragments;
  fragments.reserve(numFragments);
  for (uint32_t i = 0; i < numFragments; ++i) {
    auto dim = varyDims ? nonBatchDim - i * (nonBatchDim / numFragments / 2)
                        : nonBatchDim;
    auto tensor =
        at::randn({static_cast<int64_t>(batchSize), static_cast<int64_t>(dim)});
    if (withMask) {
      fragments.push_back(
          std::make_shared<DenseMaskedTensor>(
              tensor, at::ones_like(tensor, at::kBool), 0));
    } else {
      fragments.push_back(std::make_shared<DenseTensor>(tensor, 0));
    }
  }
  return fragments;
}

void runCat(
    std::span<const TensorPtr> fragments,
    const TensorCatOptions& options) {
  auto result = cat(fragments, options);
  folly::doNotOptimizeAway(result);
}

#define NF FLAGS_num_fragments
#define BS FLAGS_batch_size
#define D FLAGS_non_batch_dim

// ===========================================================================
// Without mask.
// ===========================================================================

BENCHMARK(noMask_sameDims_noPad) {
  std::vector<TensorPtr> fragments;
  BENCHMARK_SUSPEND {
    fragments = makeFragments(NF, BS, D, false, false);
    runCat(fragments, {});
  }
  runCat(fragments, {});
}
BENCHMARK_RELATIVE(noMask_sameDims_pad) {
  std::vector<TensorPtr> fragments;
  BENCHMARK_SUSPEND {
    fragments = makeFragments(NF, BS, D, false, false);
    runCat(fragments, {.padNonBatchDims = true});
  }
  runCat(fragments, {.padNonBatchDims = true});
}
BENCHMARK_RELATIVE(noMask_diffDims_pad) {
  std::vector<TensorPtr> fragments;
  BENCHMARK_SUSPEND {
    fragments = makeFragments(NF, BS, D, true, false);
    runCat(fragments, {.padNonBatchDims = true});
  }
  runCat(fragments, {.padNonBatchDims = true});
}
BENCHMARK_DRAW_LINE();

// ===========================================================================
// With mask.
// ===========================================================================

BENCHMARK(withMask_sameDims_noPad) {
  std::vector<TensorPtr> fragments;
  BENCHMARK_SUSPEND {
    fragments = makeFragments(NF, BS, D, false, true);
    runCat(fragments, {});
  }
  runCat(fragments, {});
}
BENCHMARK_RELATIVE(withMask_sameDims_pad) {
  std::vector<TensorPtr> fragments;
  BENCHMARK_SUSPEND {
    fragments = makeFragments(NF, BS, D, false, true);
    runCat(fragments, {.padNonBatchDims = true});
  }
  runCat(fragments, {.padNonBatchDims = true});
}
BENCHMARK_RELATIVE(withMask_diffDims_pad) {
  std::vector<TensorPtr> fragments;
  BENCHMARK_SUSPEND {
    fragments = makeFragments(NF, BS, D, true, true);
    runCat(fragments, {.padNonBatchDims = true});
  }
  runCat(fragments, {.padNonBatchDims = true});
}

#undef NF
#undef BS
#undef D

} // namespace
} // namespace facebook::a11

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};

  LOG(INFO) << "Tensor cat benchmark configuration:";
  LOG(INFO) << "  num_fragments:  " << FLAGS_num_fragments;
  LOG(INFO) << "  batch_size:     " << FLAGS_batch_size;
  LOG(INFO) << "  non_batch_dim:  " << FLAGS_non_batch_dim;

  folly::runBenchmarks();
  return 0;
}
