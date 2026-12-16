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

#include "a11/TensorIValue.h"

namespace facebook::a11 {

inline const std::string& serializedA11TorchBindClassPrefix() {
  // Derived once from the registered base A11 tensor torchbind class. Keep this
  // in A11 so deserializers do not duplicate the serialized namespace spelling.
  // Empty means the prefix could not be derived, so callers should fall back to
  // the default deserialization path instead of failing during type resolution.
  static const std::string prefix = [] {
    try {
      const auto& type =
          c10::getCustomClassType<c10::intrusive_ptr<TensorIValue>>();
      if (type == nullptr || !type->name()) {
        return std::string();
      }

      const auto qualifiedName = type->name()->qualifiedName();
      const auto classNameOffset = qualifiedName.rfind('.');
      if (classNameOffset == std::string::npos) {
        return std::string();
      }
      return qualifiedName.substr(0, classNameOffset + 1);
    } catch (const c10::Error&) {
      return std::string();
    }
  }();
  return prefix;
}

} // namespace facebook::a11
