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

// Single source of truth for element type conversions an encoder may perform
// while writing a buffer (e.g., float -> double).
//
// Deliberately has no dependencies (no Velox, no ATen, no Thrift), so
// BufferPopulate, ValueTypePolicy, and Dispatch all derive their checks and
// dispatches from this one list and cannot drift.

#pragma once

#include <tuple>
#include <type_traits>
#include <utility>

namespace facebook::a11::detail {

/// One allowed non-identity element conversion, from `In` to `Out`.
template <typename TIn, typename TOut>
struct ScalarConversion {
  using In = TIn;
  using Out = TOut;
};

/// All allowed non-identity element conversions. Add new pairs here; every
/// kernel check, Velox/Thrift policy check, and ATen dispatch derives from
/// this list automatically.
using kAllowedScalarConversions = std::tuple<ScalarConversion<float, double>>;

namespace scalar_conversion_detail {

template <typename TIn, typename TOut, typename TList>
struct IsAllowedConversion : std::false_type {};

template <typename TIn, typename TOut, typename... TPairs>
struct IsAllowedConversion<TIn, TOut, std::tuple<TPairs...>>
    : std::bool_constant<
          std::is_same_v<TIn, TOut> ||
          ((std::is_same_v<TIn, typename TPairs::In> &&
            std::is_same_v<TOut, typename TPairs::Out>) ||
           ...)> {};

template <typename Fn, typename... TPairs>
constexpr bool forEachConversionImpl(std::tuple<TPairs...>*, Fn&& fn) {
  return (fn(TPairs{}) || ...);
}

} // namespace scalar_conversion_detail

/// Whether elements of type `TIn` may be written into a `TOut` buffer: the
/// same type, or a pair listed in `kAllowedScalarConversions`.
template <typename TIn, typename TOut>
inline constexpr bool kIsAllowedScalarCopy = scalar_conversion_detail::
    IsAllowedConversion<TIn, TOut, kAllowedScalarConversions>::value;

/// Invokes `fn(ScalarConversion<TIn, TOut>{})` for each pair in
/// `kAllowedScalarConversions`, stopping at the first invocation that returns
/// true. Returns true if any invocation returned true.
template <typename Fn>
constexpr bool forEachAllowedScalarConversion(Fn&& fn) {
  return scalar_conversion_detail::forEachConversionImpl(
      static_cast<kAllowedScalarConversions*>(nullptr), std::forward<Fn>(fn));
}

} // namespace facebook::a11::detail
