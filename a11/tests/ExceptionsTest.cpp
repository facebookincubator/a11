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

#include "a11/Exceptions.h"

#include <string>

#include <folly/CPortability.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

// A library with its own errorMessage overload set, as Velox has. Formatting
// one of its types must still resolve to a11's errorMessage.
namespace other_library {

enum class Color { kRed = 3 };

template <typename... Args>
std::string errorMessage(fmt::string_view /*fmt*/, const Args&... /*args*/) {
  return "wrong overload";
}

} // namespace other_library

namespace facebook::a11 {
namespace {

using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::MatchesRegex;

// FOLLY_NOINLINE so the helper has its own stack frame even in opt builds
// (otherwise the compiler inlines it into TestBody and the HasSubstr check
// for "triggerCheckFailure" fails).
[[noreturn]] FOLLY_NOINLINE void triggerCheckFailure() {
  A11_CHECK(false, "boom {}", 42);
}

TEST(ExceptionsTest, errorWhatContainsMessageAndStackTrace) {
  try {
    triggerCheckFailure();
    FAIL() << "Expected a11::Error";
  } catch (const Error& e) {
    EXPECT_THAT(e.what(), HasSubstr("boom 42"));
    EXPECT_THAT(e.what(), HasSubstr("Stack trace:"));
    EXPECT_THAT(e.what(), HasSubstr("triggerCheckFailure"));
    EXPECT_THAT(e.what(), HasSubstr("a11/tests/ExceptionsTest.cpp:"));
  }
}

TEST(ExceptionsTest, errorNotImplementedWhatContainsStackTrace) {
  try {
    A11_NYI("not yet");
    FAIL() << "Expected ErrorNotImplemented";
  } catch (const ErrorNotImplemented& e) {
    EXPECT_THAT(e.what(), HasSubstr("not yet"));
    EXPECT_THAT(e.what(), HasSubstr("Stack trace:"));
  }
}

// Returns the "file:line message" part of the a11::Error that `fn` throws.
template <typename TFunc>
std::string errorMessageOf(TFunc&& fn) {
  try {
    fn();
  } catch (const Error& e) {
    const std::string what = e.what();
    return what.substr(0, what.find("\nStack trace:"));
  }
  ADD_FAILURE() << "Expected a11::Error";
  return {};
}

TEST(ExceptionsTest, checkFormsFormatTheirMessage) {
  const auto kNoMessage = MatchesRegex(".*ExceptionsTest\\.cpp:[0-9]+");

  EXPECT_THAT(errorMessageOf([] { A11_CHECK(false); }), kNoMessage);
  EXPECT_THAT(
      errorMessageOf([] { A11_CHECK(false, "plain"); }), EndsWith(" plain"));
  EXPECT_THAT(
      errorMessageOf([] { A11_CHECK(false, "x={}", 3); }), EndsWith(" x=3"));
  EXPECT_THAT(
      errorMessageOf([] { A11_CHECK_EQ(1, 2); }), EndsWith(" (1 vs. 2)"));
  EXPECT_THAT(
      errorMessageOf([] { A11_CHECK_LT(2, 1, "ctx {}", "a"); }),
      EndsWith(" (2 vs. 1) ctx a"));
  EXPECT_THAT(errorMessageOf([] { A11_FAIL(); }), kNoMessage);
  EXPECT_THAT(
      errorMessageOf([] { A11_FAIL("fail {}", 7); }), EndsWith(" fail 7"));
}

TEST(ExceptionsTest, messageArgumentsDoNotPullInOtherErrorMessageOverloads) {
  EXPECT_THAT(
      errorMessageOf(
          [] { A11_CHECK(false, "color {}", other_library::Color::kRed); }),
      EndsWith(" color 3"));
}

TEST(ExceptionsTest, passingCheckSkipsMessageArguments) {
  int numCalls = 0;
  const auto count = [&] { return ++numCalls; };

  A11_CHECK(true, "{}", count());
  A11_CHECK_EQ(1, 1, "{}", count());

  EXPECT_EQ(numCalls, 0);
}

} // namespace
} // namespace facebook::a11
