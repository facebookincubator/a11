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

#include "a11/encoder/PassthroughMetadata.h"

#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/RecursiveIValueSchema.h"

namespace facebook::a11::encoder {
namespace {

// Classification chooses the representation after callers have validated the
// whole input schema with canPassThrough(). It deliberately does not repeat
// recursive support checks for each missing column during metadata synthesis.
enum class PassthroughKind {
  kDenseScalar,
  kPassthrough,
};

PassthroughKind classifyPassthrough(const velox::TypePtr& type) {
  switch (type->kind()) {
    case velox::TypeKind::BOOLEAN:
    case velox::TypeKind::TINYINT:
    case velox::TypeKind::SMALLINT:
    case velox::TypeKind::INTEGER:
    case velox::TypeKind::BIGINT:
    case velox::TypeKind::REAL:
    case velox::TypeKind::DOUBLE:
      return PassthroughKind::kDenseScalar;
    default:
      return PassthroughKind::kPassthrough;
  }
}

} // namespace

bool canPassThrough(const velox::TypePtr& type) {
  return detail::supportsRecursiveIValueSchema(type);
}

TensorEncodingMetadata augmentMetadataForPassthrough(
    TensorEncodingMetadata metadata,
    const velox::RowTypePtr& inputType) {
  auto& columns = *metadata.columns();
  for (uint32_t i = 0; i < inputType->size(); ++i) {
    const auto& name = inputType->nameOf(i);
    if (columns.count(name) != 0) {
      continue;
    }
    switch (classifyPassthrough(inputType->childAt(i))) {
      case PassthroughKind::kDenseScalar:
        // Keep the established data-and-mask tensor representation for scalars;
        // recursive GenericNonTensor is reserved for non-scalar IValues.
        columns.emplace(name, DenseFeature().addMask().build());
        break;
      case PassthroughKind::kPassthrough:
        columns.emplace(name, PassthroughFeature().build());
        break;
    }
  }
  return metadata;
}

} // namespace facebook::a11::encoder
