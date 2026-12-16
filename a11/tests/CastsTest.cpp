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

#include <gtest/gtest.h>

#include "a11/Casts.h"

namespace facebook::a11 {
namespace {

struct Base {
  virtual ~Base() = default;
};

struct Derived : Base {};

struct Other : Base {};

TEST(CastsTest, asSharedPtrSuccess) {
  auto derived = std::make_shared<Derived>();
  std::shared_ptr<Base> base = derived;
  EXPECT_EQ(as<Derived>(base), derived);
}

TEST(CastsTest, asSharedPtrFailure) {
  std::shared_ptr<Base> base = std::make_shared<Other>();
  EXPECT_THROW(as<Derived>(base), a11::Error);
}

TEST(CastsTest, asSharedPtrNullThrows) {
  std::shared_ptr<Base> null;
  EXPECT_THROW(as<Derived>(null), a11::Error);
}

TEST(CastsTest, asRawPtrSuccess) {
  Derived obj;
  Base* base = &obj;
  EXPECT_EQ(as<Derived>(base), &obj);
}

TEST(CastsTest, asRawPtrFailure) {
  Other obj;
  Base* base = &obj;
  EXPECT_THROW(as<Derived>(base), a11::Error);
}

TEST(CastsTest, asRawPtrNullThrows) {
  Base* null = nullptr;
  EXPECT_THROW(as<Derived>(null), a11::Error);
}

TEST(CastsTest, isSharedPtrTrue) {
  std::shared_ptr<Base> base = std::make_shared<Derived>();
  EXPECT_TRUE(is<Derived>(base));
}

TEST(CastsTest, isSharedPtrFalse) {
  std::shared_ptr<Base> base = std::make_shared<Other>();
  EXPECT_FALSE(is<Derived>(base));
}

TEST(CastsTest, isSharedPtrNullThrows) {
  std::shared_ptr<Base> null;
  EXPECT_THROW(is<Derived>(null), a11::Error);
}

TEST(CastsTest, isRawPtrTrue) {
  Derived obj;
  const Base* base = &obj;
  EXPECT_TRUE(is<Derived>(base));
}

TEST(CastsTest, isRawPtrFalse) {
  Other obj;
  const Base* base = &obj;
  EXPECT_FALSE(is<Derived>(base));
}

TEST(CastsTest, isRawPtrNullThrows) {
  const Base* null = nullptr;
  EXPECT_THROW(is<Derived>(null), a11::Error);
}

} // namespace
} // namespace facebook::a11
