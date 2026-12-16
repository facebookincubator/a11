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

#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>

#include "a11/Exceptions.h"
#include "a11/encoder/Dispatch.h"
#include "a11/encoder/ScalarConversion.h"

namespace facebook::a11::detail {
namespace {

static_assert(kIsAllowedScalarCopy<bool, bool>);
static_assert(kIsAllowedScalarCopy<int32_t, int32_t>);
static_assert(kIsAllowedScalarCopy<float, float>);
static_assert(kIsAllowedScalarCopy<double, double>);
static_assert(kIsAllowedScalarCopy<float, double>);
static_assert(!kIsAllowedScalarCopy<double, float>);
static_assert(!kIsAllowedScalarCopy<int32_t, float>);
static_assert(!kIsAllowedScalarCopy<int32_t, double>);
static_assert(!kIsAllowedScalarCopy<int64_t, double>);

TEST(ScalarConversionTest, isAllowedScalarConversionMatchesTable) {
  for (const auto type :
       {at::kBool,
        at::kChar,
        at::kShort,
        at::kInt,
        at::kLong,
        at::kFloat,
        at::kDouble}) {
    EXPECT_TRUE(isAllowedScalarConversion(type, type));
    EXPECT_NO_THROW(checkAllowedScalarConversion(type, type, "test"));
  }
  EXPECT_TRUE(isAllowedScalarConversion(at::kFloat, at::kDouble));
  EXPECT_NO_THROW(
      checkAllowedScalarConversion(at::kFloat, at::kDouble, "test"));

  for (const auto [input, output] :
       {std::pair{at::kDouble, at::kFloat},
        std::pair{at::kInt, at::kDouble},
        std::pair{at::kLong, at::kDouble},
        std::pair{at::kInt, at::kFloat},
        std::pair{at::kBool, at::kFloat}}) {
    EXPECT_FALSE(isAllowedScalarConversion(input, output));
    EXPECT_THROW(
        checkAllowedScalarConversion(input, output, "test"),
        facebook::a11::Error);
  }
}

TEST(ScalarConversionTest, dispatchScalarConversionIdentityAndWidening) {
  for (const auto type :
       {at::kBool,
        at::kChar,
        at::kShort,
        at::kInt,
        at::kLong,
        at::kFloat,
        at::kDouble}) {
    at::ScalarType gotIn = at::ScalarType::Undefined;
    at::ScalarType gotOut = at::ScalarType::Undefined;
    dispatchScalarConversion(type, type, "test", [&](auto inTag, auto outTag) {
      using TIn = typename decltype(inTag)::type;
      using TOut = typename decltype(outTag)::type;
      EXPECT_TRUE((std::is_same_v<TIn, TOut>));
      gotIn = c10::CppTypeToScalarType<TIn>::value;
      gotOut = c10::CppTypeToScalarType<TOut>::value;
    });
    EXPECT_EQ(gotIn, type);
    EXPECT_EQ(gotOut, type);
  }

  bool widened = false;
  dispatchScalarConversion(
      at::kFloat, at::kDouble, "test", [&](auto inTag, auto outTag) {
        using TIn = typename decltype(inTag)::type;
        using TOut = typename decltype(outTag)::type;
        widened = std::is_same_v<TIn, float> && std::is_same_v<TOut, double>;
      });
  EXPECT_TRUE(widened);

  EXPECT_THROW(
      dispatchScalarConversion(
          at::kDouble, at::kFloat, "test", [&](auto, auto) {}),
      facebook::a11::Error);
  EXPECT_THROW(
      dispatchScalarConversion(
          at::kLong, at::kDouble, "test", [&](auto, auto) {}),
      facebook::a11::Error);
}

} // namespace
} // namespace facebook::a11::detail
