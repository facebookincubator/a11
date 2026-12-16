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

#include "a11/encoder/RecursiveIValueSchema.h"

#include <charconv>
#include <optional>
#include <string>

#include <folly/container/F14Set.h>

#include "a11/Exceptions.h"

namespace facebook::a11::detail {
namespace {

constexpr size_t kMaxNestingDepth = 32;

bool isPassthroughMapType(const velox::TypePtr& type) {
  if (type->kind() != velox::TypeKind::MAP) {
    return false;
  }
  const auto keyKind = type->asMap().keyType()->kind();
  return isNumericKind(keyKind) || keyKind == velox::TypeKind::VARCHAR;
}

std::optional<std::string> tryLegacyTypeSignature(
    const velox::TypePtr& type,
    size_t depth) {
  if (type == nullptr || depth > kMaxNestingDepth) {
    return std::nullopt;
  }
  switch (type->kind()) {
    case velox::TypeKind::BOOLEAN:
    case velox::TypeKind::TINYINT:
    case velox::TypeKind::SMALLINT:
    case velox::TypeKind::INTEGER:
    case velox::TypeKind::BIGINT:
      return "int";
    case velox::TypeKind::REAL:
    case velox::TypeKind::DOUBLE:
      return "float";
    case velox::TypeKind::VARCHAR:
      return "str";
    case velox::TypeKind::VARBINARY:
      return "tensor";
    case velox::TypeKind::ARRAY: {
      const auto& elementType = type->asArray().elementType();
      if (isNumericKind(elementType->kind())) {
        return "tuple<tensor,tensor>";
      }
      auto elementSignature = tryLegacyTypeSignature(elementType, depth + 1);
      if (!elementSignature.has_value()) {
        return std::nullopt;
      }
      return "list<" + std::move(*elementSignature) + ">";
    }
    case velox::TypeKind::MAP: {
      if (!isPassthroughMapType(type)) {
        return std::nullopt;
      }
      const auto& map = type->asMap();
      auto keySignature = tryLegacyTypeSignature(map.keyType(), depth + 1);
      auto valueSignature = tryLegacyTypeSignature(map.valueType(), depth + 1);
      if (!keySignature.has_value() || !valueSignature.has_value()) {
        return std::nullopt;
      }
      return "dict<" + std::move(*keySignature) + "," +
          std::move(*valueSignature) + ">";
    }
    case velox::TypeKind::ROW: {
      const auto& row = type->asRow();
      if (row.size() == 0) {
        return std::nullopt;
      }
      auto valueSignature = tryLegacyTypeSignature(row.childAt(0), depth + 1);
      if (!valueSignature.has_value()) {
        return std::nullopt;
      }
      folly::F14FastSet<int64_t> featureIds;
      featureIds.reserve(row.size());
      for (velox::column_index_t i = 0; i < row.size(); ++i) {
        const auto featureId = parseIntegerName(row.nameOf(i));
        // Distinct field names such as "10" and "010" map to the same legacy
        // integer key. Reject that ambiguity before GenericDict insertion.
        if (!featureId.has_value() || !featureIds.insert(*featureId).second) {
          return std::nullopt;
        }
        auto childSignature = tryLegacyTypeSignature(row.childAt(i), depth + 1);
        if (!childSignature.has_value() || *childSignature != *valueSignature) {
          return std::nullopt;
        }
      }
      return "dict<int," + std::move(*valueSignature) + ">";
    }
    default:
      return std::nullopt;
  }
}

c10::TypePtr compileLegacyUnbatchedType(
    const velox::TypePtr& type,
    size_t depth) {
  A11_CHECK(
      type != nullptr && depth <= kMaxNestingDepth,
      "Unsupported pass-through type {}",
      type == nullptr ? "<null>" : type->toString());
  switch (type->kind()) {
    case velox::TypeKind::BOOLEAN:
    case velox::TypeKind::TINYINT:
    case velox::TypeKind::SMALLINT:
    case velox::TypeKind::INTEGER:
    case velox::TypeKind::BIGINT:
      return c10::IntType::get();
    case velox::TypeKind::REAL:
    case velox::TypeKind::DOUBLE:
      return c10::FloatType::get();
    case velox::TypeKind::VARCHAR:
      return c10::StringType::get();
    case velox::TypeKind::VARBINARY:
      return c10::TensorType::get();
    case velox::TypeKind::ARRAY: {
      const auto& elementType = type->asArray().elementType();
      if (isNumericKind(elementType->kind())) {
        return c10::TupleType::create(
            {c10::TensorType::get(), c10::TensorType::get()});
      }
      return c10::ListType::create(
          compileLegacyUnbatchedType(elementType, depth + 1));
    }
    case velox::TypeKind::MAP: {
      A11_CHECK(
          isPassthroughMapType(type),
          "Unsupported pass-through map key type {}",
          type->asMap().keyType()->toString());
      const auto& map = type->asMap();
      return c10::DictType::create(
          compileLegacyUnbatchedType(map.keyType(), depth + 1),
          compileLegacyUnbatchedType(map.valueType(), depth + 1));
    }
    case velox::TypeKind::ROW: {
      const auto& row = type->asRow();
      A11_CHECK(row.size() > 0, "Cannot type an empty passthrough ROW");
      folly::F14FastSet<int64_t> featureIds;
      featureIds.reserve(row.size());
      c10::TypePtr valueType;
      for (velox::column_index_t i = 0; i < row.size(); ++i) {
        const auto featureId = parseIntegerName(row.nameOf(i));
        A11_CHECK(
            featureId.has_value() && featureIds.insert(*featureId).second,
            "Passthrough ROW requires unique integer child names, got '{}'",
            row.nameOf(i));
        auto childType = compileLegacyUnbatchedType(row.childAt(i), depth + 1);
        if (valueType == nullptr) {
          valueType = std::move(childType);
        } else {
          A11_CHECK(
              *childType == *valueType,
              "Passthrough ROW requires homogeneous child types");
        }
      }
      return c10::DictType::create(c10::IntType::get(), valueType);
    }
    default:
      A11_FAIL("Unsupported recursive passthrough type {}", type->toString());
  }
}

} // namespace

bool supportsRecursiveIValueSchema(const velox::TypePtr& type) {
  return tryLegacyTypeSignature(type, 0).has_value();
}

std::string legacyTypeSignature(const velox::TypePtr& type) {
  auto signature = tryLegacyTypeSignature(type, 0);
  A11_CHECK(
      signature.has_value(),
      "Unsupported pass-through type {}",
      type == nullptr ? "<null>" : type->toString());
  return std::move(*signature);
}

c10::TypePtr legacyUnbatchedType(const velox::TypePtr& type) {
  return compileLegacyUnbatchedType(type, 0);
}

bool isNumericKind(velox::TypeKind kind) {
  switch (kind) {
    case velox::TypeKind::BOOLEAN:
    case velox::TypeKind::TINYINT:
    case velox::TypeKind::SMALLINT:
    case velox::TypeKind::INTEGER:
    case velox::TypeKind::BIGINT:
    case velox::TypeKind::REAL:
    case velox::TypeKind::DOUBLE:
      return true;
    default:
      return false;
  }
}

std::optional<int64_t> parseIntegerName(std::string_view name) {
  // Skip leading spaces; a name of only spaces is not an ID.
  const auto firstNonSpace = name.find_first_not_of(' ');
  if (firstNonSpace == std::string_view::npos) {
    return std::nullopt;
  }
  name.remove_prefix(firstNonSpace);

  // The rest must parse as one integer, with nothing left over.
  int64_t id = 0;
  const auto* end = name.data() + name.size();
  const auto [ptr, ec] = std::from_chars(name.data(), end, id);
  if (ec != std::errc{} || ptr != end) {
    return std::nullopt;
  }
  return id;
}

} // namespace facebook::a11::detail
