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

// Modes: how a11 runs the catalog's cases (BenchmarkCases.h). Each mode
// registers one folly benchmark per case, owning its copy of the case.
// Benchmarks are registered under `file`, normally the caller's __FILE__, so
// --bm_file_regex selects them by the binary's source file.

#pragma once

#include <functional>
#include <string>
#include <vector>

#include "a11/benchmarks/BenchmarkCases.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::a11::bench {

// Registers a separator line.
void registerSeparator(const char* file);

// Registers each case as "<case>": encode() of whole inputs of the case's
// batch size, cycling a cold input pool with the output held live (see
// runColdEncode). Prints a separator between groups.
void registerEncodeCases(const char* file, std::vector<BenchmarkCase> cases);

// Registers `name`: encode() of rows [offset, offset + length) of each of
// `testCase`'s inputs, sharing its input pool.
void registerEncodeRange(
    const char* file,
    BenchmarkCase testCase,
    const std::string& name,
    velox::vector_size_t offset,
    velox::vector_size_t length);

// How the rebatch mode feeds a case: numInputs inputs of a uniformly random
// size in [minRows, maxRows], rebatched into batches of targetBatchSize rows.
struct RebatchStream {
  uint32_t numInputs{100};
  velox::vector_size_t minRows{64};
  velox::vector_size_t maxRows{128};
  velox::vector_size_t targetBatchSize{8192};
};

// The stream to feed `testCase`: the production capture its shape reproduces,
// if any, else `defaultStream`.
RebatchStream rebatchStream(
    const BenchmarkCase& testCase,
    const RebatchStream& defaultStream);

// Registers each case as "rebatchEncoder_<case>": its rebatchStream() through
// one RebatchEncoder, taking every batch it emits (see runRebatchStreams).
// Prints a separator between groups.
void registerRebatchCases(
    const char* file,
    std::vector<BenchmarkCase> cases,
    const RebatchStream& defaultStream);

// Registers `name` as the rebatch mode of `testCase` fed `stream`, for binaries
// that place their own benchmarks around it. A name starting with "%" is
// relative to the benchmark before it.
void registerRebatchCase(
    const char* file,
    const std::string& name,
    BenchmarkCase testCase,
    const RebatchStream& stream);

// One stream: ROW vectors with a case's column as "col".
using RebatchInputs = std::vector<velox::RowVectorPtr>;

// Times `iterations` runs of `run`, each over the next of a cold pool of
// `testCase`'s inputs fed as `stream`, after an untimed warm-up run. The pool
// holds distinct streams until their footprint exceeds --working_set_mb, so
// every run reads cold inputs, and is shared by every caller with the same
// input key and stream. Call it with the timer running.
unsigned runRebatchStreams(
    const BenchmarkCase& testCase,
    const RebatchStream& stream,
    unsigned iterations,
    const std::function<void(const RebatchInputs& inputs)>& run);

} // namespace facebook::a11::bench
