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

#include <cstddef>
#include <exception>
#include <stdexcept>

#include <ATen/ATen.h>
#include <ATen/core/ivalue.h>

namespace facebook::a11::test {

inline bool pinnedMemoryAvailable() {
  try {
    // Pinned CPU memory is only available when the test host has the CUDA
    // pinned-memory allocator, typically on GPU hosts.
    return at::empty(
               {1}, at::TensorOptions().dtype(at::kFloat).pinned_memory(true))
        .is_pinned();
  } catch (const std::exception&) {
    return false;
  }
}

inline size_t assertIValueTensorsPinned(const c10::IValue& value) {
  if (value.isTensor()) {
    if (!value.toTensor().is_pinned()) {
      throw std::runtime_error("expected IValue tensor to be pinned");
    }
    return 1;
  }
  if (value.isTuple()) {
    size_t count = 0;
    for (const auto& elem : value.toTupleRef().elements()) {
      count += assertIValueTensorsPinned(elem);
    }
    return count;
  }
  if (value.isList()) {
    size_t count = 0;
    auto list = value.toList();
    for (const auto elem : list) {
      count += assertIValueTensorsPinned(elem);
    }
    return count;
  }
  if (value.isGenericDict()) {
    size_t count = 0;
    auto dict = value.toGenericDict();
    for (const auto& entry : dict) {
      count += assertIValueTensorsPinned(entry.key());
      count += assertIValueTensorsPinned(entry.value());
    }
    return count;
  }
  return 0;
}

} // namespace facebook::a11::test
