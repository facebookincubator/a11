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

#include <random>

#include <fmt/format.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include "a11/fuzzer/TensorFuzzerInvariants.h"
#include "a11/fuzzer/TensorGenerator.h"

namespace facebook::a11 {
namespace {

constexpr int kDefaultIterations = 50;

class TensorFuzzerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    seed_ = std::random_device{}();
    LOG(INFO) << "TensorFuzzer seed: " << seed_;
  }

  void runFuzzer(int iterations = kDefaultIterations) {
    TensorGeneratorOptions opts;
    opts.seed = seed_;
    TensorGenerator generator(opts);
    TensorFuzzerInvariants verifier(generator);

    for (int i = 0; i < iterations; ++i) {
      auto shape = generator.generateShape(opts.maxNestingDepth);
      auto batchSize = generator.generateBatchSize();

      SCOPED_TRACE(
          fmt::format(
              "iteration={} batchSize={} shape={} seed={}",
              i,
              batchSize,
              shape->toString(),
              seed_));

      verifier.verifySliceCatRoundTrip(shape, batchSize);
      verifier.verifyCatAssociativity(shape);
      verifier.verifySerializationRoundTrip(shape, batchSize);
      verifier.verifySliceBoundary(shape, batchSize);
      verifier.verifyBatchSizeConsistency(shape, batchSize);
    }
  }

  unsigned int seed_{};
};

TEST_F(TensorFuzzerTest, fullRandom) {
  runFuzzer();
}

// Targeted tests that exercise specific type trees at higher iteration counts.

TEST_F(TensorFuzzerTest, denseOnly) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  opts.maxNestingDepth = 0; // Only leaf dense types.
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto shape = generator.generateShape(0);
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifyCatAssociativity(shape);
    verifier.verifySerializationRoundTrip(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, jaggedOfDense) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto innerShape = generator.generateShape(0);
    auto shape = JAGGED(innerShape);
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifySerializationRoundTrip(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, dedupOfDense) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto innerShape = generator.generateShape(0);
    auto shape = DEDUP(innerShape);
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifyCatAssociativity(shape);
    verifier.verifySerializationRoundTrip(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, dictOfJagged) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto numEntries =
        std::uniform_int_distribution<uint32_t>(1, 4)(generator.rng());
    std::vector<std::pair<std::string, TensorShapePtr>> entries;
    for (uint32_t j = 0; j < numEntries; ++j) {
      auto innerShape = generator.generateShape(0);
      entries.emplace_back(fmt::format("feature_{}", j), JAGGED(innerShape));
    }
    auto shape = DICT<std::string>(std::move(entries));
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifySerializationRoundTrip(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, keyedJaggedOfDense) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto innerShape = generator.generateShape(0);
    auto shape = KEYED_JAGGED(innerShape);
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifyCatAssociativity(shape);
    verifier.verifySerializationRoundTrip(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, keyedJaggedWeighted) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto numDims = std::uniform_int_distribution<uint32_t>(
        1, opts.maxNumDimensions)(generator.rng());
    auto batchDim = std::uniform_int_distribution<uint32_t>(
        0, numDims - 1)(generator.rng());
    auto shape = KEYED_JAGGED(DENSE_WEIGHTED(numDims, batchDim));
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifyCatAssociativity(shape);
    verifier.verifySerializationRoundTrip(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, dedupOfKeyedJagged) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto innerShape = generator.generateShape(0);
    auto shape = DEDUP(KEYED_JAGGED(innerShape));
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifyCatAssociativity(shape);
    verifier.verifySerializationRoundTrip(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, dedupOfKeyedJaggedWeighted) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto numDims = std::uniform_int_distribution<uint32_t>(
        1, opts.maxNumDimensions)(generator.rng());
    auto batchDim = std::uniform_int_distribution<uint32_t>(
        0, numDims - 1)(generator.rng());
    auto shape = DEDUP(KEYED_JAGGED(DENSE_WEIGHTED(numDims, batchDim)));
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifyCatAssociativity(shape);
    verifier.verifySerializationRoundTrip(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, jaggedWeightedString) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < kDefaultIterations; ++i) {
    auto shape = JAGGED(LIST({GENERIC_NON_TENSOR(), DENSE(1, 0)}));
    auto batchSize = generator.generateBatchSize();
    SCOPED_TRACE(
        fmt::format(
            "iteration={} batchSize={} shape={} seed={}",
            i,
            batchSize,
            shape->toString(),
            seed_));
    verifier.verifySliceCatRoundTrip(shape, batchSize);
    verifier.verifyCatAssociativity(shape);
    verifier.verifySerializationRoundTrip(shape, batchSize);
    verifier.verifySliceBoundary(shape, batchSize);
    verifier.verifyBatchSizeConsistency(shape, batchSize);
  }
}

TEST_F(TensorFuzzerTest, jagged2DCatMany) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < 200; ++i) {
    SCOPED_TRACE(fmt::format("iteration={} seed={}", i, seed_));
    verifier.verifyJagged2DCatMany();
  }
}

TEST_F(TensorFuzzerTest, jagged2DPaddingCatMany) {
  TensorGeneratorOptions opts;
  opts.seed = seed_;
  TensorGenerator generator(opts);
  TensorFuzzerInvariants verifier(generator);

  for (int i = 0; i < 100; ++i) {
    SCOPED_TRACE(fmt::format("iteration={} seed={}", i, seed_));
    // Every thrown a11::Error symbolizes a stack trace, so sample unpadded
    // rejection checks rather than throwing on every iteration.
    verifier.verifyJagged2DPaddingCatMany(/*verifyUnpaddedThrows=*/i % 20 == 0);
  }
}

} // namespace
} // namespace facebook::a11
