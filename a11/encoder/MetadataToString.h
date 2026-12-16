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

#include <string>

#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"

namespace facebook::a11 {

/// Returns a human-readable string representation of ColumnMetadata for
/// debugging.
std::string toString(const encoder::ColumnMetadata& metadata);

/// Pointer overload. Returns "null" when metadata is nullptr.
std::string toString(const encoder::ColumnMetadata* metadata);

std::string toString(const encoder::DenseFeatureMetadata& metadata);
std::string toString(const encoder::JaggedFeatureMetadata& metadata);
std::string toString(const encoder::FeatureValueEncoding& encoding);
std::string toString(const encoder::FeatureGroupMetadata& metadata);
std::string toString(const encoder::GenericNonTensorMetadata& metadata);
std::string toString(const encoder::PassthroughMetadata& metadata);
std::string toString(encoder::TensorDtype dtype);

} // namespace facebook::a11
