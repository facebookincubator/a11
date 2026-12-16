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

#include <string>

#include "a11/TensorBase.h"

namespace facebook::a11 {

// Deep equality comparison for A11 tensors. Returns true if two TensorPtrs
// represent the same logical data. Dispatches on concrete type and compares
// all structural components recursively.
//
// For DedupTensor, raw structural comparison may fail after slice-cat
// roundtrips (the values pool changes). This function expands dedup indices
// and compares the materialized rows instead.
bool tensorEquals(const TensorPtr& a, const TensorPtr& b);

// Returns a human-readable description of a mismatch between two tensors,
// or an empty string if they are equal. Useful for test failure messages.
std::string tensorDiff(const TensorPtr& a, const TensorPtr& b);

} // namespace facebook::a11
