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

#include "a11/encoder/OpaqueEncoderRegistry.h"

#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>

#include "a11/Exceptions.h"
#include "a11/encoder/MetadataToString.h"

namespace facebook::a11::encoder {
namespace {

// What a type registers: its encoder, and the types it writes.
struct RegisteredEncoder {
  OpaqueEncodeFn encode;
  OpaqueValueTypesFn valueTypes;
};

// Function-local static, guarded by folly::Synchronized: the lock lets
// registration happen lazily (on first use) as well as at static-init time.
folly::Synchronized<folly::F14FastMap<std::type_index, RegisteredEncoder>>&
registry() {
  static auto* instance = new folly::Synchronized<
      folly::F14FastMap<std::type_index, RegisteredEncoder>>();
  return *instance;
}

} // namespace

void registerOpaqueEncoderFn(
    std::type_index typeIdx,
    OpaqueEncodeFn encode,
    OpaqueValueTypesFn valueTypes) {
  A11_CHECK(encode != nullptr, "cannot register a null opaque encoder");
  A11_CHECK(
      valueTypes != nullptr,
      "cannot register an opaque encoder without its value types");
  auto locked = registry().wlock();
  const auto [it, inserted] =
      locked->emplace(typeIdx, RegisteredEncoder{encode, valueTypes});

  // Re-registering the same encoder is idempotent; a conflicting one would
  // otherwise be dropped silently, with static-init order across DSOs deciding
  // which encoder a type ends up with.
  A11_CHECK(
      it->second.encode == encode && it->second.valueTypes == valueTypes,
      "a different A11 opaque encoder is already registered for type id {}",
      typeIdx.name());
}

OpaqueEncodeFn getOpaqueEncoder(std::type_index typeIdx) {
  auto locked = registry().rlock();
  auto it = locked->find(typeIdx);
  return it == locked->end() ? nullptr : it->second.encode;
}

OpaqueValueTypesFn getOpaqueValueTypes(std::type_index typeIdx) {
  auto locked = registry().rlock();
  auto it = locked->find(typeIdx);
  return it == locked->end() ? nullptr : it->second.valueTypes;
}

OpaqueValueTypes routeOpaqueInput(
    std::type_index typeIdx,
    std::string_view typeName,
    const FeatureValueEncoding& encoding,
    int64_t featureId) {
  const auto valueTypes = getOpaqueValueTypes(typeIdx);
  A11_CHECK(
      valueTypes != nullptr,
      "no A11 opaque encoder registered for {} (type id {}), an input of a "
      "column of {}",
      typeName,
      typeIdx.name(),
      toString(encoding));
  return valueTypes(encoding, featureId);
}

} // namespace facebook::a11::encoder
