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

#include "a11/encoder/TensorSchema.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/type/Type.h"

namespace facebook::a11::detail {

/// The schema of what encode() emits for a column of `metadata` over inputs of
/// `inputType`, derived from the two alone, before any data: the one place the
/// rules mapping a column to its output live, from the container its output
/// format wraps its features in to each feature's types.
///
/// Null exactly where encode() rejects the column. It covers:
///   - dense SCALAR and EMBEDDING columns;
///   - flat jagged columns (FLAT and FLAT_WEIGHTED) of ARRAY, MAP and ROW
///     inputs whose features are arrays, with deduplicated features, and
///     their KeyedJaggedTensor (COMBINED) output over a ROW, and EMBEDDING
///     values of a bare ARRAY;
///   - EVENT columns: an ARRAY of SCALAR or EMBEDDING items, a ROW of
///     EMBEDDING ones, or COMBINED, a ROW of SCALAR or WEIGHTED ones;
///   - bitmask columns;
///   - weighted string columns, neither COMBINED nor deduplicated: a bare
///     MAP<VARCHAR, scalar> (SINGLE without featureIds), a
///     MAP<INTEGER|BIGINT, MAP<VARCHAR, scalar>> or a
///     ROW<MAP<VARCHAR, scalar>...>, by id (DICT), in a LIST, or SINGLE;
///   - feature groups over a ROW, of EVENT, dense, EMBEDDING or flat jagged
///     elements, or over a MAP, of EVENT elements or dense values per event,
///     and jagged columns over them;
///   - generic non-tensor and passthrough columns;
///   - OPAQUE payloads, as an input or a ROW child, of SCALAR or WEIGHTED
///     leaves, of the types their registered encoder declares.
///
/// Throws for an OPAQUE input it routes to an encoder (routeOpaqueInput())
/// when the type has none or the encoder declines the column's layout.
TensorSchemaPtr tryResolveTensorSchema(
    const encoder::ColumnMetadata& metadata,
    const velox::TypePtr& inputType);

/// As tryResolveTensorSchema(), but throws where encode() rejects the column.
TensorSchemaPtr resolveTensorSchema(
    const encoder::ColumnMetadata& metadata,
    const velox::TypePtr& inputType);

/// The schema of a feature group element of `element` over a ROW child of
/// `childType`, as a group over the ROW lays it out. Null for an element the
/// group does not encode over such a child, or over an OPAQUE one.
TensorSchemaPtr tryResolveGroupElementSchema(
    const encoder::ColumnMetadata& element,
    const velox::Type& childType);

} // namespace facebook::a11::detail
