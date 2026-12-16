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

// Production throughput benchmark for the A11 encoder.
//
// Runs every case in the benchmark catalog (BenchmarkCases.h) through encode(),
// cold (cold input pool + cold output held live in a >L3 window). Bespoke
// strategy kernels -- copy/write strategies, transpose strategies, and
// null-handling strategies -- live under a11/benchmarks/paper/.
//
// Beyond the catalog, the windowed cases encode only part of each input, which
// prices what the adapter builds for a range.
//
// Batch size and feature count are set via --batch_size and --num_features
// (sweep them across runs to characterize scaling).
//
// Run:
//   buck run @mode/opt //a11/benchmarks:tensor_encoder_benchmark
//   buck run @mode/opt //a11/benchmarks:tensor_encoder_benchmark -- \
//       --batch_size=32768 --num_features=500 --working_set_mb=128

#include <algorithm>

#include <folly/init/Init.h>

#include "a11/benchmarks/BenchmarkCases.h"
#include "a11/benchmarks/BenchmarkUtils.h"
#include "a11/benchmarks/Modes.h"
#include "a11/encoder/MetadataBuilder.h"

DEFINE_uint32(batch_size, 4096, "Number of rows per batch");
DEFINE_uint32(
    num_features,
    100,
    "Number of dense features per multi-feature batch");
DEFINE_uint32(
    embedding_dim,
    128,
    "Embedding width (D) for the embedding cases");
DEFINE_uint32(jagged_rows, 512, "Rows per batch for the jagged element cases");
DEFINE_uint32(
    jagged_len,
    10,
    "Elements per array for the jagged element cases");

namespace facebook::a11 {
namespace {

// Encodes a 64-row window of one ARRAY<T> column, so work over the whole
// elements vector shows up against a window that touches little of it.
void jaggedArrayWindow(
    folly::UserCounters& counters,
    uint32_t iterations,
    bench::JaggedElements shape,
    encoder::NullHandling nullHandling) {
  constexpr velox::vector_size_t kWindow = 64;
  const auto numArrays =
      static_cast<velox::vector_size_t>(FLAGS_jagged_rows * FLAGS_num_features);
  const auto len = static_cast<velox::vector_size_t>(FLAGS_jagged_len);
  auto& pool = bench::getColdPool(
      fmt::format(
          "jaggedArray_{}_{}_{}", static_cast<int>(shape), numArrays, len),
      [&] { return bench::jaggedArrays(shape, numArrays, len); });
  const auto column =
      encoder::JaggedFeature()
          .valueEncoding(encoder::DenseFeature().nullHandling(nullHandling))
          .build();
  bench::runColdEncodeRange(
      counters,
      iterations,
      pool,
      column,
      static_cast<int64_t>(kWindow) * len * bench::jaggedElementBytes(shape),
      0,
      kWindow);
}

// Finds the catalog case named `name`.
const bench::BenchmarkCase& findCase(
    const std::vector<bench::BenchmarkCase>& cases,
    const std::string& name) {
  const auto it = std::find_if(cases.begin(), cases.end(), [&](const auto& c) {
    return c.name == name;
  });
  A11_CHECK(it != cases.end(), "No benchmark case named {}", name);
  return *it;
}

void registerWindowCases(const bench::BenchmarkCase& dictChild) {
  using bench::JaggedElements;
  using encoder::NullHandling;

  // The last eighth of each dictionary-child input. At the END on purpose: the
  // adapter sizes what it builds from the exclusive end of the range, not its
  // length, so a window near the tail costs almost what the whole vector does
  // while a window near the head costs almost nothing. Taking the last eighth
  // measures the pessimistic case.
  const auto length = dictChild.batchSize / 8;
  bench::registerEncodeRange(
      __FILE__,
      dictChild,
      "denseRow_dictChildWindow",
      dictChild.batchSize - length,
      length);

  // Jagged ARRAY element shapes, 64-row window.
  const std::vector<std::tuple<const char*, JaggedElements, NullHandling>>
      jaggedWindows = {
          {"jaggedArrayWindow_flat",
           JaggedElements::kFlat,
           NullHandling::NO_MASK},
          {"jaggedArrayWindowSkip_dictNulls",
           JaggedElements::kDictNulls,
           NullHandling::SKIP},
          {"jaggedArrayWindow_bool",
           JaggedElements::kBool,
           NullHandling::NO_MASK},
          {"jaggedArrayWindow_constant",
           JaggedElements::kConstant,
           NullHandling::NO_MASK},
      };
  bench::registerSeparator(__FILE__);
  for (const auto& [name, shape, nullHandling] : jaggedWindows) {
    folly::addBenchmark(
        __FILE__,
        name,
        [shape, nullHandling](
            folly::UserCounters& counters, unsigned iterations) {
          jaggedArrayWindow(counters, iterations, shape, nullHandling);
          return iterations;
        });
  }
}

} // namespace
} // namespace facebook::a11

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  facebook::velox::memory::MemoryManager::testingSetInstance({});

  // The catalog at the sizes the flags ask for.
  auto cases = facebook::a11::bench::catalog({
      .batchSize =
          static_cast<facebook::velox::vector_size_t>(FLAGS_batch_size),
      .jaggedBatchSize =
          static_cast<facebook::velox::vector_size_t>(FLAGS_jagged_rows),
      .numFeatures = FLAGS_num_features,
      .rowLength = FLAGS_jagged_len,
      .embeddingDim = FLAGS_embedding_dim,
  });

  // Catalog cases, then the windowed ones.
  auto dictChild = facebook::a11::findCase(cases, "denseRow_dictChild");
  facebook::a11::bench::registerEncodeCases(__FILE__, std::move(cases));
  facebook::a11::bench::registerSeparator(__FILE__);
  facebook::a11::registerWindowCases(dictChild);
  folly::runBenchmarks();
  return 0;
}
