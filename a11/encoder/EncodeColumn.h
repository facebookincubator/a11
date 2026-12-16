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

#include "a11/TensorBase.h"
#include "a11/encoder/SourceView.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/vector/BaseVector.h"

namespace facebook::a11::detail {

/// Encodes `range` of one column into exactly-sized tensors. Dispatches on
/// the encoding in `metadata`, or on the vector type when it is null; see
/// encode() in TensorEncoder.h for the inputs and outputs of each encoding.
TensorPtr encodeColumn(
    const velox::VectorPtr& vector,
    const encoder::ColumnMetadata* metadata,
    VectorRange range);

} // namespace facebook::a11::detail
