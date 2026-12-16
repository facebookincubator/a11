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

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <ATen/core/jit_type.h>

#include "velox/type/Type.h"

namespace facebook::a11::detail {

// Returns true for BOOLEAN, the integer kinds TINYINT to BIGINT, REAL and
// DOUBLE: the kinds the legacy IValue encoding stores as numeric tensors.
bool isNumericKind(velox::TypeKind kind);

// Parses a ROW child name as an integer ID. Leading spaces are skipped, and the
// rest must be a whole decimal integer, otherwise returns std::nullopt.
std::optional<int64_t> parseIntegerName(std::string_view name);

// Returns true when the schema can be represented by the recursive legacy
// IValue encoding.
bool supportsRecursiveIValueSchema(const velox::TypePtr& type);

// Returns the legacy IValue type signature for a supported schema and throws
// for unsupported schemas.
std::string legacyTypeSignature(const velox::TypePtr& type);

// Returns the Torch type of one unbatched value for a supported schema and
// throws for unsupported schemas.
c10::TypePtr legacyUnbatchedType(const velox::TypePtr& type);

} // namespace facebook::a11::detail
