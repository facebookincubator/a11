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

#include <ATen/ATen.h>
#include <ATen/core/function_schema.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/jit_type.h>

#include <gtest/gtest.h>

namespace facebook::a11 {

// Shorthands for spelling out an expected c10 type. Tensor sizes are
// batch-dependent, so tests compare against the unshaped TensorType.
inline c10::TypePtr tensorType() {
  return c10::TensorType::get();
}

inline c10::TypePtr tupleType(std::vector<c10::TypePtr> elements) {
  return c10::TupleType::create(std::move(elements));
}

// Legacy feature dicts are always keyed by integer feature id.
inline c10::TypePtr featureDictType(const c10::TypePtr& value) {
  return c10::DictType::create(c10::IntType::get(), value);
}

inline void expectTypeEquals(
    const c10::TypePtr& actual,
    const c10::TypePtr& expected) {
  ASSERT_NE(actual, nullptr);
  EXPECT_EQ(*actual, *expected)
      << "got " << actual->repr_str() << ", expected " << expected->repr_str();
}

namespace detail {

inline bool
ivalueEqualsImpl(const c10::IValue& a, const c10::IValue& b, bool checkDtype) {
  if (a.tagKind() != b.tagKind()) {
    return false;
  }
  if (a.isTensor()) {
    return (!checkDtype ||
            a.toTensor().scalar_type() == b.toTensor().scalar_type()) &&
        at::equal(a.toTensor(), b.toTensor());
  }
  if (a.isTuple()) {
    const auto& ae = a.toTupleRef().elements();
    const auto& be = b.toTupleRef().elements();
    if (ae.size() != be.size()) {
      return false;
    }
    for (size_t i = 0; i < ae.size(); ++i) {
      if (!ivalueEqualsImpl(ae[i], be[i], checkDtype)) {
        return false;
      }
    }
    return true;
  }
  if (a.isList()) {
    auto al = a.toListRef();
    auto bl = b.toListRef();
    if (al.size() != bl.size()) {
      return false;
    }
    for (size_t i = 0; i < al.size(); ++i) {
      if (!ivalueEqualsImpl(al[i], bl[i], checkDtype)) {
        return false;
      }
    }
    return true;
  }
  if (a.isGenericDict()) {
    auto ad = a.toGenericDict();
    auto bd = b.toGenericDict();
    if (ad.size() != bd.size()) {
      return false;
    }
    for (const auto& entry : ad) {
      auto it = bd.find(entry.key());
      if (it == bd.end() ||
          !ivalueEqualsImpl(entry.value(), it->value(), checkDtype)) {
        return false;
      }
    }
    return true;
  }
  return a == b;
}

} // namespace detail

// Recursive IValue comparison. We can't use c10::IValue::operator== because
// it calls Tensor::eq (element-wise) which returns a tensor, not a bool,
// for multi-element tensors. We need at::equal (whole-tensor equality).
//
// at::equal compares values only, so an int32 and an int64 tensor holding the
// same numbers are equal here. Use ivalueEqualsStrict when dtypes matter.
inline bool ivalueEquals(const c10::IValue& a, const c10::IValue& b) {
  return detail::ivalueEqualsImpl(a, b, /*checkDtype=*/false);
}

// Same, but every pair of tensors must also share a dtype -- as a batch
// checksum requires.
inline bool ivalueEqualsStrict(const c10::IValue& a, const c10::IValue& b) {
  return detail::ivalueEqualsImpl(a, b, /*checkDtype=*/true);
}

// Compares NamedTuple schema: field names and per-field type annotations.
inline void expectTupleTypesEqual(
    const c10::ivalue::Tuple& expected,
    const c10::ivalue::Tuple& actual) {
  auto expectedType = expected.type();
  auto actualType = actual.type();
  ASSERT_TRUE(expectedType->schema());
  ASSERT_TRUE(actualType->schema());
  ASSERT_EQ(
      expectedType->schema()->arguments().size(),
      actualType->schema()->arguments().size());
  for (size_t i = 0; i < expectedType->schema()->arguments().size(); ++i) {
    EXPECT_EQ(
        expectedType->schema()->arguments()[i].name(),
        actualType->schema()->arguments()[i].name())
        << "Column " << i << " name mismatch";
    EXPECT_EQ(*expectedType->elements()[i], *actualType->elements()[i])
        << "Column " << i
        << " type mismatch: expected=" << expectedType->elements()[i]->str()
        << " actual=" << actualType->elements()[i]->str();
  }
}

} // namespace facebook::a11
