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

#include <string_view>
#include <type_traits>

#include <c10/core/ScalarType.h>

#include "a11/Exceptions.h"
#include "a11/encoder/ScalarConversion.h"

// Local dispatch macro for the a11 encoder. Covers exactly the primitive types
// supported by the Velox-to-tensor encoding path (matching toScalarType()):
//   kBool (bool), kChar (int8_t), kShort (int16_t), kInt (int32_t),
//   kLong (int64_t), kFloat (float), kDouble (double).

#define A11_DISPATCH_CASE(enum_type, HINT, ...)                               \
  case static_cast<int>(enum_type): {                                         \
    using HINT [[maybe_unused]] = c10::impl::ScalarTypeToCPPTypeT<enum_type>; \
    return __VA_ARGS__();                                                     \
  }

#define A11_DISPATCH_ALL_TYPES(TYPE, NAME, ...)                           \
  [&] {                                                                   \
    const auto& _st = TYPE;                                               \
    switch (static_cast<int>(_st)) {                                      \
      A11_DISPATCH_CASE(at::ScalarType::Bool, scalar_t, __VA_ARGS__)      \
      A11_DISPATCH_CASE(at::ScalarType::Char, scalar_t, __VA_ARGS__)      \
      A11_DISPATCH_CASE(at::ScalarType::Short, scalar_t, __VA_ARGS__)     \
      A11_DISPATCH_CASE(at::ScalarType::Int, scalar_t, __VA_ARGS__)       \
      A11_DISPATCH_CASE(at::ScalarType::Long, scalar_t, __VA_ARGS__)      \
      A11_DISPATCH_CASE(at::ScalarType::Float, scalar_t, __VA_ARGS__)     \
      A11_DISPATCH_CASE(at::ScalarType::Double, scalar_t, __VA_ARGS__)    \
      default:                                                            \
        A11_FAIL("\"{}\" not implemented for '{}'", NAME, toString(_st)); \
    }                                                                     \
  }()

namespace facebook::a11::detail {

/// Converts runtime (childIdentity, childHasNull) to compile-time template
/// arguments for the inner child-vector dispatch.
///
/// All 4 combinations are valid: a child can be indexed without being null,
/// and vice versa.
///
/// Still used by the encoders whose kernels have not moved to SourceView; the
/// dense ROW kernels use dispatchSourceNulls() in BufferPopulate.h instead.
///
/// The callback receives two std::bool_constant arguments:
///   fn(kChildIdentityMapping, kChildHasNull)
template <typename Fn>
void dispatchChildMapping(bool childIdentity, bool childHasNull, Fn&& fn) {
  if (childIdentity) {
    if (childHasNull) {
      fn(std::bool_constant<true>{}, std::bool_constant<true>{});
    } else {
      fn(std::bool_constant<true>{}, std::bool_constant<false>{});
    }
  } else {
    if (childHasNull) {
      fn(std::bool_constant<false>{}, std::bool_constant<true>{});
    } else {
      fn(std::bool_constant<false>{}, std::bool_constant<false>{});
    }
  }
}

/// Whether `input` elements may be written into an `output` buffer: identical
/// types, or a pair listed in `kAllowedScalarConversions`.
inline bool isAllowedScalarConversion(
    at::ScalarType input,
    at::ScalarType output) {
  if (input == output) {
    return true;
  }
  return forEachAllowedScalarConversion([&](auto pair) {
    using TIn = typename decltype(pair)::In;
    using TOut = typename decltype(pair)::Out;
    return input == c10::CppTypeToScalarType<TIn>::value &&
        output == c10::CppTypeToScalarType<TOut>::value;
  });
}

/// Fails when `input` elements cannot be written into an `output` buffer.
inline void checkAllowedScalarConversion(
    at::ScalarType input,
    at::ScalarType output,
    std::string_view context) {
  A11_CHECK(
      isAllowedScalarConversion(input, output),
      "{} elements of type {} cannot be written into a {} buffer",
      context,
      c10::toString(input),
      c10::toString(output));
}

/// Dispatches `fn(std::type_identity<TIn>{}, std::type_identity<TOut>{})` for
/// an allowed scalar copy from `input` into `output`, failing loudly for any
/// other pair.
template <typename Fn>
void dispatchScalarConversion(
    at::ScalarType input,
    at::ScalarType output,
    std::string_view context,
    Fn&& fn) {
  if (input == output) {
    A11_DISPATCH_ALL_TYPES(output, context, [&] {
      fn(std::type_identity<scalar_t>{}, std::type_identity<scalar_t>{});
    });
    return;
  }
  const bool dispatched = forEachAllowedScalarConversion([&](auto pair) {
    using TIn = typename decltype(pair)::In;
    using TOut = typename decltype(pair)::Out;
    if (input == c10::CppTypeToScalarType<TIn>::value &&
        output == c10::CppTypeToScalarType<TOut>::value) {
      fn(std::type_identity<TIn>{}, std::type_identity<TOut>{});
      return true;
    }
    return false;
  });
  A11_CHECK(
      dispatched,
      "{} elements of type {} cannot be written into a {} buffer",
      context,
      c10::toString(input),
      c10::toString(output));
}

} // namespace facebook::a11::detail
