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

#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <fmt/format.h>
#include <folly/CPortability.h>
#include <folly/CppAttributes.h>
#include <folly/Likely.h>
#include <folly/Preprocessor.h>

namespace facebook::a11 {

/// Exception type thrown by A11_CHECK and A11_FAIL macros.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Exception type thrown by A11_NYI for unimplemented code paths.
class ErrorNotImplemented : public Error {
 public:
  using Error::Error;
};

namespace detail {

inline std::string errorMessage() {
  return {};
}

inline std::string errorMessage(const char* s) {
  return s;
}

#if FMT_VERSION >= 100000
template <typename T, typename = void>
struct IsOstreamable : std::false_type {};

template <typename T>
struct IsOstreamable<
    T,
    std::void_t<
        decltype(std::declval<std::ostream&>() << std::declval<const T&>())>>
    : std::true_type {};

// fmt 10+ no longer formats types through operator<< or enums as integers;
// convert them the way fmt 9 printed them.
template <typename T>
decltype(auto) toFormatArg(const T& arg) {
  if constexpr (fmt::is_formattable<T>::value) {
    return (arg);
  } else if constexpr (IsOstreamable<T>::value) {
    std::ostringstream os;
    os << arg;
    return os.str();
  } else if constexpr (std::is_enum_v<T>) {
    return fmt::underlying(arg);
  } else {
    return (arg);
  }
}
#endif

template <typename... Args>
std::string errorMessage(fmt::string_view fmtStr, const Args&... args) {
#if FMT_VERSION >= 100000
  return fmt::format(fmt::runtime(fmtStr), toFormatArg(args)...);
#else
  return fmt::vformat(fmtStr, fmt::make_format_args(args...));
#endif
}

// Defined in Exceptions.cpp.
std::string getBacktraceForError();

template <typename E = Error>
[[noreturn]] inline void
a11CheckFail(const char* file, size_t line, const std::string& message) {
  auto what = fmt::format("{}:{}", file, line);
  if (!message.empty()) {
    what += " " + message;
  }
  what += "\nStack trace:\n";
  what += getBacktraceForError();
  throw E(std::move(what));
}

// Formats the message and throws. Kept out of line and cold so that a check
// compiles to a compare and a branch at its call site: the formatting code
// then neither bloats hot loops nor counts against inlining the function that
// holds the check.
template <typename E = Error, typename... Args>
[[noreturn]] [[FOLLY_ATTR_GNU_COLD]] FOLLY_NOINLINE void
a11CheckFailFormat(const char* file, size_t line, const Args&... args) {
  a11CheckFail<E>(file, line, ::facebook::a11::detail::errorMessage(args...));
}

} // namespace detail
} // namespace facebook::a11

#define _A11_CHECK_IMPL(expr, ...)                 \
  do {                                             \
    if (!(expr)) [[unlikely]] {                    \
      ::facebook::a11::detail::a11CheckFailFormat( \
          __FILE__, __LINE__, ##__VA_ARGS__);      \
    }                                              \
  } while (0)

// Comparison check helper.  Captures expr1/expr2 in temporaries to
// avoid double evaluation, then formats the message.
#define _A11_CHECK_OP_WITH_MSG(expr1, expr2, op, userFmt, ...) \
  do {                                                         \
    const auto _a11V1 = (expr1);                               \
    const auto _a11V2 = (expr2);                               \
    if (!(_a11V1 op _a11V2)) [[unlikely]] {                    \
      ::facebook::a11::detail::a11CheckFailFormat(             \
          __FILE__,                                            \
          __LINE__,                                            \
          "({} vs. {}) " userFmt,                              \
          _a11V1,                                              \
          _a11V2,                                              \
          ##__VA_ARGS__);                                      \
    }                                                          \
  } while (0)

#define _A11_CHECK_OP_NO_MSG(expr1, expr2, op)                \
  do {                                                        \
    const auto _a11V1 = (expr1);                              \
    const auto _a11V2 = (expr2);                              \
    if (!(_a11V1 op _a11V2)) [[unlikely]] {                   \
      ::facebook::a11::detail::a11CheckFailFormat(            \
          __FILE__, __LINE__, "({} vs. {})", _a11V1, _a11V2); \
    }                                                         \
  } while (0)

// Dispatcher: if extra arguments are present after (expr1, expr2, op),
// treat the first as a fmt string; otherwise just print the values.
#define _A11_CHECK_OP(expr1, expr2, op, ...)                 \
  do {                                                       \
    if constexpr (FOLLY_PP_DETAIL_NARGS(__VA_ARGS__) > 0) {  \
      _A11_CHECK_OP_WITH_MSG(expr1, expr2, op, __VA_ARGS__); \
    } else {                                                 \
      _A11_CHECK_OP_NO_MSG(expr1, expr2, op);                \
    }                                                        \
  } while (0)

/// Checks a condition with an optional fmt-style message.
#define A11_CHECK(expr, ...) _A11_CHECK_IMPL(expr, ##__VA_ARGS__)

/// Comparison checks that auto-print both values on failure.
/// An optional fmt-style message can be appended after the two operands.
#define A11_CHECK_EQ(e1, e2, ...) _A11_CHECK_OP(e1, e2, ==, ##__VA_ARGS__)
#define A11_CHECK_NE(e1, e2, ...) _A11_CHECK_OP(e1, e2, !=, ##__VA_ARGS__)
#define A11_CHECK_LT(e1, e2, ...) _A11_CHECK_OP(e1, e2, <, ##__VA_ARGS__)
#define A11_CHECK_LE(e1, e2, ...) _A11_CHECK_OP(e1, e2, <=, ##__VA_ARGS__)
#define A11_CHECK_GT(e1, e2, ...) _A11_CHECK_OP(e1, e2, >, ##__VA_ARGS__)
#define A11_CHECK_GE(e1, e2, ...) _A11_CHECK_OP(e1, e2, >=, ##__VA_ARGS__)

/// Throws unconditionally with a fmt-style message.
#define A11_FAIL(...)                            \
  do {                                           \
    ::facebook::a11::detail::a11CheckFailFormat( \
        __FILE__, __LINE__, ##__VA_ARGS__);      \
  } while (0)

/// Throws ErrorNotImplemented for unimplemented code paths.
#define A11_NYI(...)                             \
  do {                                           \
    ::facebook::a11::detail::a11CheckFailFormat< \
        ::facebook::a11::ErrorNotImplemented>(   \
        __FILE__, __LINE__, ##__VA_ARGS__);      \
  } while (0)
