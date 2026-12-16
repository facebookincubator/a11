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

// The catalog of a11 benchmark cases.
//
// A case is an input column plus the a11 config that encodes it, with no notion
// of how it runs: modes (Modes.h) decide that. Keeping cases in one place lets
// every mode and every comparison run over the same inputs and configs.

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/vector/BaseVector.h"

namespace facebook::a11::bench {

// Sizes the catalog is built at. Each binary fills it from its flags.
struct CaseParams {
  // Rows per input for most cases.
  velox::vector_size_t batchSize{4096};

  // Rows per input for the jagged cases, whose rows hold numFeatures arrays.
  velox::vector_size_t jaggedBatchSize{512};

  // Features per multi-feature column.
  uint32_t numFeatures{100};

  // Elements per array in the jagged cases.
  uint32_t rowLength{10};

  // Width of the embedding cases.
  uint32_t embeddingDim{128};
};

struct BenchmarkCase {
  // Shape plus data variant suffix, e.g. "denseRow_someNulls".
  std::string name;

  // The logical input and the config, e.g. "denseRow". Cases of a shape share
  // its config, so baselines map shapes, not cases.
  std::string shape;

  // Cases of a group are printed together, with a separator between groups.
  std::string group;

  // Cases with the same key generate the same data, so they share an input
  // pool and read from identical addresses. Pools are process-wide, so the key
  // names every parameter the generator depends on besides the row count.
  std::string inputKey;

  // Rows per input when a mode encodes whole inputs.
  velox::vector_size_t batchSize;

  // One input column of `rows` rows. Modes call it repeatedly.
  std::function<velox::VectorPtr(velox::vector_size_t rows)> generate;

  // The a11 config. One per case: config variants are separate cases.
  encoder::ColumnMetadata config;

  // Bytes of value tensors encoded per input row: the throughput counter and
  // the size of the cold output window.
  int64_t bytesPerRow;
};

// Every case at `params`, in output order.
std::vector<BenchmarkCase> catalog(const CaseParams& params);

} // namespace facebook::a11::bench
