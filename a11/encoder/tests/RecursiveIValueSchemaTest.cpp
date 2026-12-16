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

#include <limits>

#include <gtest/gtest.h>

#include "a11/encoder/RecursiveIValueSchema.h"

namespace facebook::a11::detail {
namespace {

TEST(RecursiveIValueSchemaTest, IsNumericKind) {
  // Booleans, integers and floating point are numeric.
  for (auto kind :
       {velox::TypeKind::BOOLEAN,
        velox::TypeKind::TINYINT,
        velox::TypeKind::SMALLINT,
        velox::TypeKind::INTEGER,
        velox::TypeKind::BIGINT,
        velox::TypeKind::REAL,
        velox::TypeKind::DOUBLE}) {
    EXPECT_TRUE(isNumericKind(kind)) << velox::TypeKindName::toName(kind);
  }

  // Strings, wide integers and nested kinds are not.
  for (auto kind :
       {velox::TypeKind::VARCHAR,
        velox::TypeKind::VARBINARY,
        velox::TypeKind::HUGEINT,
        velox::TypeKind::TIMESTAMP,
        velox::TypeKind::ARRAY,
        velox::TypeKind::MAP,
        velox::TypeKind::ROW}) {
    EXPECT_FALSE(isNumericKind(kind)) << velox::TypeKindName::toName(kind);
  }
}

TEST(RecursiveIValueSchemaTest, ParseIntegerName) {
  // Whole decimal integers parse, after any leading spaces.
  EXPECT_EQ(parseIntegerName("7"), 7);
  EXPECT_EQ(parseIntegerName("-3"), -3);
  EXPECT_EQ(parseIntegerName("010"), 10);
  EXPECT_EQ(parseIntegerName("  42"), 42);
  EXPECT_EQ(
      parseIntegerName("9223372036854775807"),
      std::numeric_limits<int64_t>::max());

  // Anything else is not an ID.
  EXPECT_EQ(parseIntegerName(""), std::nullopt);
  EXPECT_EQ(parseIntegerName("   "), std::nullopt);
  EXPECT_EQ(parseIntegerName("+3"), std::nullopt);
  EXPECT_EQ(parseIntegerName("42 "), std::nullopt);
  EXPECT_EQ(parseIntegerName("1a"), std::nullopt);
  EXPECT_EQ(parseIntegerName("feature"), std::nullopt);
  EXPECT_EQ(parseIntegerName("9223372036854775808"), std::nullopt);
}

} // namespace
} // namespace facebook::a11::detail
