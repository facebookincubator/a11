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

// Microbenchmarks for 2D JaggedTensor::cat() (catMany).
//
// Measures multi-feature N-way concatenation latency across boundary
// representations (int32 Lengths vs int64 Offsets), DenseTensor shapes
// (1D, sliced storage_offset > 0, 2D [V, D] embeddings), non-DenseTensor
// values (DenseMaskedTensor), and explicit TensorCatOptions.
//
// Unlike the encoder benchmarks (see README.md), these run warm: every
// iteration concatenates the same fixtures rather than cycling a pool larger
// than the LLC. They track how cat() scales with the number of features, not
// cold-memory throughput.
//
// Run:
//   buck run @//mode/opt //a11/benchmarks:jagged_cat_benchmark
//   buck run @//mode/opt //a11/benchmarks:jagged_cat_benchmark -- \
//       --num_features=256 --num_fragments=8 --batch_size=64

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <ATen/ATen.h>
#include <folly/Benchmark.h>
#include <folly/init/Init.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include "a11/Cat.h"
#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"

DEFINE_uint32(num_features, 256, "Number of features (F)");
DEFINE_uint32(num_fragments, 8, "Number of JaggedTensor fragments to cat (N)");
DEFINE_uint32(batch_size, 64, "Batch size per fragment (B)");
DEFINE_uint32(
    avg_bag_size,
    4,
    "Average number of elements per (feature, row) bag");
DEFINE_uint32(
    embedding_dim,
    16,
    "Trailing embedding width (D) for 2D embedding value benchmarks");

namespace facebook::a11 {
namespace {

struct CatFixtures {
  std::vector<TensorPtr> lengthsInt32Dense1D;
  std::vector<TensorPtr> lengthsInt32SlicedDense1D;
  std::vector<TensorPtr> offsetsInt64SlicedDense1D;
  std::vector<TensorPtr> lengthsInt32DenseEmb;
  std::vector<TensorPtr> offsetsInt64DenseEmb;
  std::vector<TensorPtr> lengthsInt32DenseMasked;
  std::vector<TensorPtr> offsetsInt64DenseMasked;
  std::vector<TensorPtr> offsetsInt64Dense1D;
};

const CatFixtures& getFixtures() {
  static const CatFixtures fixtures = [] {
    const auto F = static_cast<int64_t>(FLAGS_num_features);
    const auto N = static_cast<size_t>(FLAGS_num_fragments);
    const auto B = static_cast<int64_t>(FLAGS_batch_size);
    const auto avgBag = static_cast<int64_t>(FLAGS_avg_bag_size);
    const auto embDim = static_cast<int64_t>(FLAGS_embedding_dim);
    const auto mod = std::max<int64_t>(1, avgBag * 2 + 1);

    CatFixtures out;
    out.lengthsInt32Dense1D.reserve(N);
    out.lengthsInt32SlicedDense1D.reserve(N);
    out.offsetsInt64SlicedDense1D.reserve(N);
    out.lengthsInt32DenseEmb.reserve(N);
    out.offsetsInt64DenseEmb.reserve(N);
    out.lengthsInt32DenseMasked.reserve(N);
    out.offsetsInt64DenseMasked.reserve(N);
    out.offsetsInt64Dense1D.reserve(N);

    for (size_t t = 0; t < N; ++t) {
      std::vector<int32_t> lengths32(static_cast<size_t>(F * B));
      std::vector<int64_t> offsets64(static_cast<size_t>(F * B));
      int64_t totalValues = 0;
      for (int64_t f = 0; f < F; ++f) {
        for (int64_t b = 0; b < B; ++b) {
          const auto len = static_cast<int32_t>(
              (f * 31 + b * 17 + static_cast<int64_t>(t) * 13) % mod);
          lengths32[static_cast<size_t>(f * B + b)] = len;
          offsets64[static_cast<size_t>(f * B + b)] = totalValues;
          totalValues += len;
        }
      }

      auto lengthsInt32 = at::tensor(lengths32, at::kInt).reshape({F, B});
      auto offsetsInt64 = at::tensor(offsets64, at::kLong).reshape({F, B});

      auto vals1D = at::arange(totalValues, at::kLong);
      auto paddedVals = at::arange(totalValues + 8, at::kLong);
      auto slicedVals1D = paddedVals.narrow(0, 8, totalValues);
      auto mask1D = at::ones({totalValues}, at::kBool);
      auto valsEmb = at::zeros({totalValues, embDim}, at::kFloat);

      auto dense1D = std::make_shared<DenseTensor>(vals1D, 0);
      auto slicedDense1D = std::make_shared<DenseTensor>(slicedVals1D, 0);
      auto denseEmb = std::make_shared<DenseTensor>(valsEmb, 0);
      auto denseMasked = std::make_shared<DenseMaskedTensor>(vals1D, mask1D, 0);

      out.lengthsInt32Dense1D.push_back(
          std::make_shared<JaggedTensor>(
              dense1D, lengthsInt32, JaggedRepr::Lengths));
      out.lengthsInt32SlicedDense1D.push_back(
          std::make_shared<JaggedTensor>(
              slicedDense1D, lengthsInt32, JaggedRepr::Lengths));
      out.offsetsInt64SlicedDense1D.push_back(
          std::make_shared<JaggedTensor>(
              slicedDense1D, offsetsInt64, JaggedRepr::Offsets));
      out.lengthsInt32DenseEmb.push_back(
          std::make_shared<JaggedTensor>(
              denseEmb, lengthsInt32, JaggedRepr::Lengths));
      out.offsetsInt64DenseEmb.push_back(
          std::make_shared<JaggedTensor>(
              denseEmb, offsetsInt64, JaggedRepr::Offsets));
      out.lengthsInt32DenseMasked.push_back(
          std::make_shared<JaggedTensor>(
              denseMasked, lengthsInt32, JaggedRepr::Lengths));
      out.offsetsInt64DenseMasked.push_back(
          std::make_shared<JaggedTensor>(
              denseMasked, offsetsInt64, JaggedRepr::Offsets));
      out.offsetsInt64Dense1D.push_back(
          std::make_shared<JaggedTensor>(
              dense1D, offsetsInt64, JaggedRepr::Offsets));
    }
    return out;
  }();
  return fixtures;
}

void runCat(
    std::span<const TensorPtr> fragments,
    const TensorCatOptions& options,
    uint32_t iters) {
  for (uint32_t i = 0; i < iters; ++i) {
    auto result = cat(fragments, options);
    folly::doNotOptimizeAway(result);
  }
}

// ===========================================================================
// 2D Lengths (int32)
// ===========================================================================

BENCHMARK(catMany_lengths_int32_dense1D, iters) {
  runCat(getFixtures().lengthsInt32Dense1D, {}, iters);
}

BENCHMARK(catMany_lengths_int32_slicedDense1D, iters) {
  runCat(getFixtures().lengthsInt32SlicedDense1D, {}, iters);
}

BENCHMARK(catMany_lengths_int32_denseEmb, iters) {
  runCat(getFixtures().lengthsInt32DenseEmb, {}, iters);
}

BENCHMARK(catMany_lengths_int32_denseMasked, iters) {
  runCat(getFixtures().lengthsInt32DenseMasked, {}, iters);
}

BENCHMARK(catMany_lengths_int32_dense1D_withOpts, iters) {
  TensorCatOptions opts;
  opts.tensorOptions = at::TensorOptions();
  runCat(getFixtures().lengthsInt32Dense1D, opts, iters);
}

BENCHMARK_DRAW_LINE();

// ===========================================================================
// 2D Offsets (int64)
// ===========================================================================

BENCHMARK(catMany_offsets_int64_dense1D, iters) {
  runCat(getFixtures().offsetsInt64Dense1D, {}, iters);
}

BENCHMARK(catMany_offsets_int64_slicedDense1D, iters) {
  runCat(getFixtures().offsetsInt64SlicedDense1D, {}, iters);
}

BENCHMARK(catMany_offsets_int64_denseEmb, iters) {
  runCat(getFixtures().offsetsInt64DenseEmb, {}, iters);
}

BENCHMARK(catMany_offsets_int64_denseMasked, iters) {
  runCat(getFixtures().offsetsInt64DenseMasked, {}, iters);
}

BENCHMARK(catMany_offsets_int64_dense1D_withOpts, iters) {
  TensorCatOptions opts;
  opts.tensorOptions = at::TensorOptions();
  runCat(getFixtures().offsetsInt64Dense1D, opts, iters);
}

} // namespace
} // namespace facebook::a11

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  CHECK_GT(FLAGS_num_fragments, 0u) << "--num_fragments must be > 0";

  // Materialize fixtures before benchmarking so setup cost is excluded.
  (void)facebook::a11::getFixtures();

  LOG(INFO) << "Jagged cat benchmark configuration:";
  LOG(INFO) << "  num_features:  " << FLAGS_num_features;
  LOG(INFO) << "  num_fragments: " << FLAGS_num_fragments;
  LOG(INFO) << "  batch_size:    " << FLAGS_batch_size;
  LOG(INFO) << "  avg_bag_size:  " << FLAGS_avg_bag_size;
  LOG(INFO) << "  embedding_dim: " << FLAGS_embedding_dim;

  folly::runBenchmarks();
  return 0;
}
