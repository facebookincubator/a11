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

#include "a11/benchmarks/paper/PaperBenchUtils.h"

DEFINE_uint32(
    working_set_mb,
    128,
    "Working set of each cold buffer pool in MB. Must exceed the LLC of the "
    "host under test so cycling a pool keeps every read and write cold.");

DEFINE_uint32(
    threads,
    1,
    "Workers running a kernel at once, each pinned to its own physical core "
    "of one NUMA node with a private cold pool. Sweep this ACROSS runs, never "
    "within one: a many-threaded slice depresses package frequency for longer "
    "than a measurement slice. Raise --bm_slice_usec for these runs so "
    "per-invocation thread creation is amortized.");
