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

#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/type/Type.h"

namespace facebook::a11::encoder {

// Returns true when a missing-metadata column can be represented by the
// schema-derived passthrough encoder without feature-specific semantics.
bool canPassThrough(const velox::TypePtr& type);

// Returns a copy of `metadata` with synthesized pass-through ColumnMetadata for
// every column in `inputType` that has no entry: numeric and Boolean scalars
// get DenseFeature(ADD_MASK), and every other type gets PassthroughFeature.
// Callers validate the complete schema with canPassThrough() before invoking
// this structural augmentation; unsupported types are rejected at that gate.
TensorEncodingMetadata augmentMetadataForPassthrough(
    TensorEncodingMetadata metadata,
    const velox::RowTypePtr& inputType);

} // namespace facebook::a11::encoder
