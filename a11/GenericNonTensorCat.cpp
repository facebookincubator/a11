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

#include "a11/GenericNonTensorCat.h"

#include <vector>

#include "a11/Casts.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"

namespace facebook::a11::detail {

TensorPtr catGenericNonTensor(
    const GenericNonTensor& first,
    std::span<const TensorPtr> tensors,
    const TensorCatOptions& /*options*/) {
  A11_CHECK(!tensors.empty(), "cat requires at least one tensor");

  std::vector<const GenericNonTensor*> allTensors;
  allTensors.reserve(tensors.size() + 1);
  allTensors.push_back(&first);

  const auto& elementType = first.elementType();
  int64_t totalSize = first.batchSize();
  for (const auto& tensor : tensors) {
    const auto* generic = as<const GenericNonTensor>(tensor.get());
    const auto& otherType = generic->elementType();
    A11_CHECK(
        (elementType == nullptr && otherType == nullptr) ||
            (elementType != nullptr && otherType != nullptr &&
             *elementType == *otherType),
        "cat: GenericNonTensor inputs must share the same element type");
    totalSize += generic->batchSize();
    allTensors.push_back(generic);
  }

  std::vector<c10::IValue> result;
  result.reserve(totalSize);
  for (const auto* tensor : allTensors) {
    const auto& values = tensor->values();
    result.insert(result.end(), values.begin(), values.end());
  }
  return std::make_shared<GenericNonTensor>(std::move(result), elementType);
}

} // namespace facebook::a11::detail
