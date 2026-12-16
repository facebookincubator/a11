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

// Microbenchmarks for 2D JaggedTensor::slice() and KeyedJaggedTensor::slice().
//
// Measures multi-feature slice latency across boundary representations
// (Offsets vs Lengths, int32 vs int64) and value types (1D DenseTensor,
// 2D [V, D] embedding DenseTensor, DenseMaskedTensor, DenseWeightedTensor).
//
// Unlike the encoder benchmarks (see README.md), these run warm: every
// iteration slices the same fixture rather than cycling a pool larger than
// the LLC. They track how slice() scales with the number of features, not
// cold-memory throughput.
//
// Run:
//   buck run @//mode/opt //a11/benchmarks:tensor_slice_benchmark
//   buck run @//mode/opt //a11/benchmarks:tensor_slice_benchmark -- \
//       --num_features=256 --batch_size=512 --slice_length=256

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <ATen/ATen.h>
#include <folly/Benchmark.h>
#include <folly/init/Init.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"

DEFINE_uint32(num_features, 256, "Number of features / keys (F)");
DEFINE_uint32(batch_size, 512, "Input batch size (B)");
DEFINE_uint32(slice_length, 256, "Number of rows to slice from the middle");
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

struct SliceFixtures {
  int64_t sliceStart{0};
  int64_t sliceLength{0};
  TensorPtr jaggedOffsetsInt64Dense1D;
  TensorPtr jaggedOffsetsInt32Dense1D;
  TensorPtr jaggedLengthsInt32Dense1D;
  TensorPtr jaggedLengthsInt32DenseEmb;
  TensorPtr jaggedOffsetsInt64DenseMasked;
  TensorPtr kjtDense1DInt32;
  TensorPtr kjtDense1DInt64;
  TensorPtr kjtDenseEmb;
  TensorPtr kjtDenseWeighted;
};

const SliceFixtures& getFixtures() {
  static const SliceFixtures fixtures = [] {
    const auto F = static_cast<int64_t>(FLAGS_num_features);
    const auto B = static_cast<int64_t>(FLAGS_batch_size);
    const auto sliceLen =
        std::min<int64_t>(static_cast<int64_t>(FLAGS_slice_length), B);
    const auto sliceStart = (B - sliceLen) / 2;
    const auto avgBag = static_cast<int64_t>(FLAGS_avg_bag_size);
    const auto embDim = static_cast<int64_t>(FLAGS_embedding_dim);
    const auto mod = std::max<int64_t>(1, avgBag * 2 + 1);

    std::vector<int32_t> lengths32(static_cast<size_t>(F * B));
    std::vector<int64_t> offsets64(static_cast<size_t>(F * B));
    int64_t totalValues = 0;
    for (int64_t f = 0; f < F; ++f) {
      for (int64_t b = 0; b < B; ++b) {
        const auto len = static_cast<int32_t>((f * 31 + b * 17) % mod);
        lengths32[static_cast<size_t>(f * B + b)] = len;
        offsets64[static_cast<size_t>(f * B + b)] = totalValues;
        totalValues += len;
      }
    }

    auto lengthsInt32 = at::tensor(lengths32, at::kInt).reshape({F, B});
    auto lengthsInt64 = lengthsInt32.to(at::kLong);
    auto offsetsInt64 = at::tensor(offsets64, at::kLong).reshape({F, B});
    auto offsetsInt32 = offsetsInt64.to(at::kInt);

    auto vals1D = at::arange(totalValues, at::kLong);
    auto weights1D = at::ones({totalValues}, at::kFloat);
    auto mask1D = at::ones({totalValues}, at::kBool);
    auto valsEmb = at::zeros({totalValues, embDim}, at::kFloat);

    auto dense1D = std::make_shared<DenseTensor>(vals1D, 0);
    auto denseEmb = std::make_shared<DenseTensor>(valsEmb, 0);
    auto denseMasked = std::make_shared<DenseMaskedTensor>(vals1D, mask1D, 0);
    auto denseWeighted =
        std::make_shared<DenseWeightedTensor>(vals1D, weights1D, 0);

    std::vector<std::string> keys;
    keys.reserve(static_cast<size_t>(F));
    for (int64_t f = 0; f < F; ++f) {
      keys.push_back("f" + std::to_string(f));
    }

    SliceFixtures out;
    out.sliceStart = sliceStart;
    out.sliceLength = sliceLen;
    out.jaggedOffsetsInt64Dense1D = std::make_shared<JaggedTensor>(
        dense1D, offsetsInt64, JaggedRepr::Offsets);
    out.jaggedOffsetsInt32Dense1D = std::make_shared<JaggedTensor>(
        dense1D, offsetsInt32, JaggedRepr::Offsets);
    out.jaggedLengthsInt32Dense1D = std::make_shared<JaggedTensor>(
        dense1D, lengthsInt32, JaggedRepr::Lengths);
    out.jaggedLengthsInt32DenseEmb = std::make_shared<JaggedTensor>(
        denseEmb, lengthsInt32, JaggedRepr::Lengths);
    out.jaggedOffsetsInt64DenseMasked = std::make_shared<JaggedTensor>(
        denseMasked, offsetsInt64, JaggedRepr::Offsets);
    out.kjtDense1DInt32 =
        std::make_shared<KeyedJaggedTensor>(keys, lengthsInt32, dense1D);
    out.kjtDense1DInt64 =
        std::make_shared<KeyedJaggedTensor>(keys, lengthsInt64, dense1D);
    out.kjtDenseEmb =
        std::make_shared<KeyedJaggedTensor>(keys, lengthsInt32, denseEmb);
    out.kjtDenseWeighted =
        std::make_shared<KeyedJaggedTensor>(keys, lengthsInt32, denseWeighted);
    return out;
  }();
  return fixtures;
}

void runSlice(const TensorPtr& tensor, uint32_t iters) {
  const auto& f = getFixtures();
  for (uint32_t i = 0; i < iters; ++i) {
    auto sliced = tensor->slice(f.sliceStart, f.sliceLength);
    folly::doNotOptimizeAway(sliced);
  }
}

// ===========================================================================
// 2D JaggedTensor::slice()
// ===========================================================================

BENCHMARK(jagged2D_offsets_int64_dense1D, iters) {
  const auto& f = getFixtures();
  runSlice(f.jaggedOffsetsInt64Dense1D, iters);
}

BENCHMARK(jagged2D_offsets_int32_dense1D, iters) {
  const auto& f = getFixtures();
  runSlice(f.jaggedOffsetsInt32Dense1D, iters);
}

BENCHMARK(jagged2D_lengths_int32_dense1D, iters) {
  const auto& f = getFixtures();
  runSlice(f.jaggedLengthsInt32Dense1D, iters);
}

BENCHMARK(jagged2D_lengths_int32_denseEmb, iters) {
  const auto& f = getFixtures();
  runSlice(f.jaggedLengthsInt32DenseEmb, iters);
}

BENCHMARK(jagged2D_offsets_int64_denseMasked, iters) {
  const auto& f = getFixtures();
  runSlice(f.jaggedOffsetsInt64DenseMasked, iters);
}

BENCHMARK_DRAW_LINE();

// ===========================================================================
// KeyedJaggedTensor::slice()
// ===========================================================================

BENCHMARK(kjt_dense1D_int32, iters) {
  const auto& f = getFixtures();
  runSlice(f.kjtDense1DInt32, iters);
}

BENCHMARK(kjt_dense1D_int64, iters) {
  const auto& f = getFixtures();
  runSlice(f.kjtDense1DInt64, iters);
}

BENCHMARK(kjt_denseEmb, iters) {
  const auto& f = getFixtures();
  runSlice(f.kjtDenseEmb, iters);
}

BENCHMARK(kjt_denseWeighted, iters) {
  const auto& f = getFixtures();
  runSlice(f.kjtDenseWeighted, iters);
}

} // namespace
} // namespace facebook::a11

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};

  // Materialize fixtures before benchmarking so setup cost is excluded.
  (void)facebook::a11::getFixtures();

  LOG(INFO) << "Tensor slice benchmark configuration:";
  LOG(INFO) << "  num_features:  " << FLAGS_num_features;
  LOG(INFO) << "  batch_size:    " << FLAGS_batch_size;
  LOG(INFO) << "  slice_length:  " << FLAGS_slice_length;
  LOG(INFO) << "  avg_bag_size:  " << FLAGS_avg_bag_size;
  LOG(INFO) << "  embedding_dim: " << FLAGS_embedding_dim;

  folly::runBenchmarks();
  return 0;
}
