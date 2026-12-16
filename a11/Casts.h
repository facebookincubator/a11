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

#include <memory>

#include <folly/Demangle.h>

#include "a11/Exceptions.h"

namespace facebook::a11 {

namespace detail {

template <typename TFrom, typename TTo>
void ensureCastSucceeded(TTo* casted, TFrom* original) {
  if (casted == nullptr) {
    A11_CHECK(
        original != nullptr, "If casted is nullptr, original must not be.");
    A11_FAIL(
        "Failed to cast from '{}' to '{}'. Object is of type '{}'.",
        folly::demangle(typeid(TFrom).name()),
        folly::demangle(typeid(TTo).name()),
        folly::demangle(typeid(*original).name()));
  }
}

} // namespace detail

/// Checked downcast for shared_ptr.  Throws a11::Error with demangled type
/// names when the cast fails.
template <typename TTo, typename TFrom>
std::shared_ptr<TTo> as(const std::shared_ptr<TFrom>& input) {
  A11_CHECK(input.get() != nullptr, "Input shared_ptr must not be null.");
  auto casted = std::dynamic_pointer_cast<TTo>(input);
  detail::ensureCastSucceeded(casted.get(), input.get());
  return casted;
}

/// Checked downcast for raw pointers.
template <typename TTo, typename TFrom>
TTo* as(TFrom* input) {
  A11_CHECK(input != nullptr, "Input pointer must not be null.");
  auto* casted = dynamic_cast<TTo*>(input);
  detail::ensureCastSucceeded(casted, input);
  return casted;
}

/// Type check for shared_ptr. Returns true if the pointee is of type TTo.
template <typename TTo, typename TFrom>
bool is(const std::shared_ptr<TFrom>& input) {
  A11_CHECK(input.get() != nullptr, "Input shared_ptr must not be null.");
  return dynamic_cast<const TTo*>(input.get()) != nullptr;
}

/// Type check for raw pointers. Returns true if the pointee is of type TTo.
template <typename TTo, typename TFrom>
bool is(const TFrom* input) {
  A11_CHECK(input != nullptr, "Input pointer must not be null.");
  return dynamic_cast<const TTo*>(input) != nullptr;
}

/// Unchecked downcast for shared_ptr. Returns nullptr if the cast fails.
template <typename TTo, typename TFrom>
std::shared_ptr<const TTo> try_as(const std::shared_ptr<TFrom>& input) {
  return std::dynamic_pointer_cast<const TTo>(input);
}

/// Unchecked downcast for raw pointers. Returns nullptr if the cast fails.
template <typename TTo, typename TFrom>
const TTo* try_as(const TFrom* input) {
  return dynamic_cast<const TTo*>(input);
}

} // namespace facebook::a11
