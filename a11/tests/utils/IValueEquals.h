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

#include <ATen/core/ivalue.h>

#include "a11/Exceptions.h"

namespace facebook::a11 {

// Recursively compares two IValues for structural and tensor equality.
// Throws a11::Error on mismatch.
inline void ivalueEquals(
    const c10::IValue& actual,
    const c10::IValue& expected) {
  A11_CHECK_EQ(actual.tagKind(), expected.tagKind());
  if (expected.isTensor()) {
    A11_CHECK(
        actual.toTensor().equal(expected.toTensor()),
        "ivalueEquals: tensor mismatch");
  } else if (expected.isInt()) {
    A11_CHECK_EQ(actual.toInt(), expected.toInt());
  } else if (expected.isDouble()) {
    A11_CHECK_EQ(actual.toDouble(), expected.toDouble());
  } else if (expected.isBool()) {
    A11_CHECK_EQ(actual.toBool(), expected.toBool());
  } else if (expected.isString()) {
    A11_CHECK(
        actual.toStringRef() == expected.toStringRef(),
        "ivalueEquals: string mismatch");
  } else if (expected.isNone()) {
    A11_CHECK(actual.isNone(), "ivalueEquals: none mismatch");
  } else if (expected.isTuple()) {
    const auto& a = actual.toTuple()->elements();
    const auto& e = expected.toTuple()->elements();
    A11_CHECK_EQ(a.size(), e.size());
    for (size_t i = 0; i < a.size(); ++i) {
      ivalueEquals(a[i], e[i]);
    }
  } else if (expected.isGenericDict()) {
    auto aDict = actual.toGenericDict();
    auto eDict = expected.toGenericDict();
    A11_CHECK_EQ(aDict.size(), eDict.size());
    for (const auto& entry : eDict) {
      A11_CHECK(
          aDict.contains(entry.key()),
          "ivalueEquals: missing key in actual dict");
      ivalueEquals(aDict.at(entry.key()), entry.value());
    }
  } else if (expected.isList()) {
    auto aList = actual.toList();
    auto eList = expected.toList();
    A11_CHECK_EQ(aList.size(), eList.size());
    for (size_t i = 0; i < aList.size(); ++i) {
      ivalueEquals(aList[i], eList[i]);
    }
  } else {
    A11_FAIL("ivalueEquals: unsupported IValue type: {}", expected.tagKind());
  }
}

} // namespace facebook::a11
