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

#include "a11/benchmarks/Modes.h"

#include <map>
#include <memory>
#include <optional>
#include <random>

#include <fmt/format.h>
#include "folly/container/F14Map.h"

#include "a11/benchmarks/BenchmarkUtils.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/RebatchEncoder.h"

DEFINE_uint32(
    working_set_mb,
    64,
    "Working set size in MB for the cold input pool (>L3)");

namespace facebook::a11::bench {
namespace {

// Cold input pool for `testCase`, shared with the cases of the same input key,
// built outside the timer.
const std::vector<velox::VectorPtr>& inputPool(const BenchmarkCase& testCase) {
  folly::BenchmarkSuspender suspender;
  return getColdPool(
      fmt::format("{}_{}", testCase.inputKey, testCase.batchSize),
      [&] { return testCase.generate(testCase.batchSize); });
}

// Feeds `inputs` through one RebatchEncoder, taking every batch it emits and
// the final partial one.
void runRebatchEncoder(
    const std::vector<velox::RowVectorPtr>& inputs,
    const encoder::TensorEncodingMetadata& metadata,
    velox::vector_size_t targetBatchSize) {
  RebatchEncoder encoder(
      targetBatchSize, metadata, velox::asRowType(inputs.front()->type()));
  for (const auto& input : inputs) {
    encoder.add(input);
    while (auto batch = encoder.takeNext()) {
      folly::doNotOptimizeAway(batch);
    }
  }
  if (auto batch = encoder.flush()) {
    folly::doNotOptimizeAway(batch);
  }
}

// The production captures the rebatch cases reproduce, by shape. Many small
// inputs and frequent emits are what made the fused encoder buffer a fragment
// per slice and cat() them on every emit.
std::optional<RebatchStream> capturedStream(const std::string& shape) {
  // 215 inputs of 1-16 rows rebatched to 16, and 161 inputs of 1-10 rows
  // rebatched to 32.
  constexpr RebatchStream kBatch16{215, 1, 16, 16};
  constexpr RebatchStream kBatch32{161, 1, 10, 32};
  static const folly::F14FastMap<std::string, RebatchStream> kStreams{
      {"sparseCombined", kBatch16},
      {"sparseCombinedSchemaIndex", kBatch16},
      {"sparseWeightedCombined", kBatch32},
      {"sparseWeightedCombinedSchemaIndex", kBatch32},
      {"presenceBitmask", kBatch32},
      {"sparseEventCombined", kBatch32},
      {"rowEmbedding", kBatch32},
      {"candidateEmbedding", kBatch32},
  };
  const auto it = kStreams.find(shape);
  if (it == kStreams.end()) {
    return std::nullopt;
  }
  return it->second;
}

// The cold stream pool of `testCase` fed as `stream`: distinct streams of
// inputs of random sizes until their footprint exceeds the working set.
const std::vector<RebatchInputs>& rebatchStreams(
    const BenchmarkCase& testCase,
    const RebatchStream& stream) {
  // Pools already built.
  static auto& pools = *new std::map<std::string, std::vector<RebatchInputs>>();
  const auto key = fmt::format(
      "{}_{}_{}_{}",
      testCase.inputKey,
      stream.numInputs,
      stream.minRows,
      stream.maxRows);
  auto [it, inserted] = pools.try_emplace(key);
  if (!inserted) {
    return it->second;
  }

  // A new pool, at least one stream.
  const auto workingSetBytes =
      static_cast<int64_t>(FLAGS_working_set_mb) * 1024 * 1024;
  std::mt19937 rng(42);
  std::uniform_int_distribution<velox::vector_size_t> rows(
      stream.minRows, stream.maxRows);
  int64_t totalBytes = 0;
  do {
    auto& inputs = it->second.emplace_back();
    for (uint32_t i = 0; i < stream.numInputs; ++i) {
      inputs.push_back(
          getMaker().rowVector({"col"}, {testCase.generate(rows(rng))}));
      totalBytes += static_cast<int64_t>(inputs.back()->estimateFlatSize());
    }
  } while (totalBytes < workingSetBytes);
  return it->second;
}

// Runs the rebatch mode of `testCase` fed `stream` `iterations` times.
unsigned runRebatchCase(
    const BenchmarkCase& testCase,
    const RebatchStream& stream,
    unsigned iterations) {
  // Config.
  encoder::TensorEncodingMetadata metadata;
  BENCHMARK_SUSPEND {
    metadata =
        encoder::EncodingMetadata().addColumn("col", testCase.config).build();
  }

  // Runs.
  return runRebatchStreams(
      testCase, stream, iterations, [&](const RebatchInputs& inputs) {
        runRebatchEncoder(inputs, metadata, stream.targetBatchSize);
      });
}

} // namespace

void registerSeparator(const char* file) {
  folly::addBenchmark(file, "-", []() -> unsigned { return 0; });
}

void registerEncodeCases(const char* file, std::vector<BenchmarkCase> cases) {
  std::string previousGroup;
  for (auto& testCase : cases) {
    // Separator between groups.
    if (!previousGroup.empty() && previousGroup != testCase.group) {
      registerSeparator(file);
    }
    previousGroup = testCase.group;

    // Encodes whole inputs.
    auto owned = std::make_shared<const BenchmarkCase>(std::move(testCase));
    folly::addBenchmark(
        file,
        owned->name,
        [owned](folly::UserCounters& counters, unsigned iterations) {
          runColdEncode(
              counters,
              iterations,
              inputPool(*owned),
              owned->config,
              owned->batchSize * owned->bytesPerRow);
          return iterations;
        });
  }
}

void registerEncodeRange(
    const char* file,
    BenchmarkCase testCase,
    const std::string& name,
    velox::vector_size_t offset,
    velox::vector_size_t length) {
  auto owned = std::make_shared<const BenchmarkCase>(std::move(testCase));
  folly::addBenchmark(
      file,
      name,
      [owned, offset, length](
          folly::UserCounters& counters, unsigned iterations) {
        runColdEncodeRange(
            counters,
            iterations,
            inputPool(*owned),
            owned->config,
            length * owned->bytesPerRow,
            offset,
            length);
        return iterations;
      });
}

RebatchStream rebatchStream(
    const BenchmarkCase& testCase,
    const RebatchStream& defaultStream) {
  return capturedStream(testCase.shape).value_or(defaultStream);
}

void registerRebatchCases(
    const char* file,
    std::vector<BenchmarkCase> cases,
    const RebatchStream& defaultStream) {
  std::string previousGroup;
  for (auto& testCase : cases) {
    // Separator between groups.
    if (!previousGroup.empty() && previousGroup != testCase.group) {
      registerSeparator(file);
    }
    previousGroup = testCase.group;

    // The case.
    const auto name = "rebatchEncoder_" + testCase.name;
    const auto stream = rebatchStream(testCase, defaultStream);
    registerRebatchCase(file, name, std::move(testCase), stream);
  }
}

void registerRebatchCase(
    const char* file,
    const std::string& name,
    BenchmarkCase testCase,
    const RebatchStream& stream) {
  auto owned = std::make_shared<const BenchmarkCase>(std::move(testCase));
  folly::addBenchmark(file, name, [owned, stream](unsigned iterations) {
    return runRebatchCase(*owned, stream, iterations);
  });
}

unsigned runRebatchStreams(
    const BenchmarkCase& testCase,
    const RebatchStream& stream,
    unsigned iterations,
    const std::function<void(const RebatchInputs& inputs)>& run) {
  // Streams and warm-up.
  const std::vector<RebatchInputs>* streams = nullptr;
  auto& cursor = coldCursor();
  BENCHMARK_SUSPEND {
    streams = &rebatchStreams(testCase, stream);
    run((*streams)[cursor++ % streams->size()]);
  }

  // Timed runs, each on the next stream.
  for (unsigned i = 0; i < iterations; ++i, ++cursor) {
    run((*streams)[cursor % streams->size()]);
  }
  return iterations;
}

} // namespace facebook::a11::bench
