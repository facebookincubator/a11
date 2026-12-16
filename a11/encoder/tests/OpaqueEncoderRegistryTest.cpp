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

#include <memory>
#include <span>
#include <typeindex>

#include <gtest/gtest.h>

#include "a11/Exceptions.h"
#include "a11/encoder/OpaqueEncoderRegistry.h"

namespace facebook::a11::encoder {
namespace {

// The registry is a process-wide singleton with no way to unregister, so each
// test keys off its own payload type. Sharing one would make the tests
// order-dependent: whichever ran first would own the entry.
struct RoundTripPayload {};
struct IdempotentPayload {};
struct ConflictPayload {};
struct NullFnPayload {};
struct NullValueTypesPayload {};
struct TraitPayload {};
struct OtherTraitPayload {};
struct NeverRegisteredPayload {};

// Two distinguishable encoders. Neither is ever invoked -- these tests are
// about what the registry stores and hands back, not about encoding.
int32_t encodeOne(
    const detail::SourceView<std::shared_ptr<void>>&,
    const FeatureValueEncoding&,
    std::span<const int64_t>,
    int32_t,
    int32_t numRows,
    std::span<JaggedFeatureSink*>) {
  return numRows;
}

int32_t encodeTwo(
    const detail::SourceView<std::shared_ptr<void>>&,
    const FeatureValueEncoding&,
    std::span<const int64_t>,
    int32_t,
    int32_t numRows,
    std::span<JaggedFeatureSink*>) {
  return numRows;
}

// Two distinguishable declarations of the types an encoder writes.
OpaqueValueTypes longValues(const FeatureValueEncoding&, int64_t) {
  return {.values = at::kLong};
}

OpaqueValueTypes floatValues(const FeatureValueEncoding&, int64_t) {
  return {.values = at::kFloat};
}

} // namespace

// The trait is what registerOpaqueEncoder<T>() wires into the registry.
template <>
struct OpaqueEncoder<TraitPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t numRows,
      std::span<JaggedFeatureSink*>) {
    return numRows;
  }
};

template <>
struct OpaqueEncoder<OtherTraitPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t numRows,
      std::span<JaggedFeatureSink*>) {
    return numRows;
  }
};

namespace {

TEST(OpaqueEncoderRegistryTest, registersAndFetches) {
  const auto typeIdx = std::type_index(typeid(RoundTripPayload));
  registerOpaqueEncoderFn(typeIdx, &encodeOne, &longValues);
  EXPECT_EQ(getOpaqueEncoder(typeIdx), &encodeOne);
  EXPECT_EQ(getOpaqueValueTypes(typeIdx), &longValues);
}

TEST(OpaqueEncoderRegistryTest, fetchingUnregisteredTypeReturnsNull) {
  // Callers branch on the returned pointer rather than on an exception, so a
  // miss has to be representable.
  EXPECT_EQ(
      getOpaqueEncoder(std::type_index(typeid(NeverRegisteredPayload))),
      nullptr);
  EXPECT_EQ(
      getOpaqueValueTypes(std::type_index(typeid(NeverRegisteredPayload))),
      nullptr);
}

TEST(OpaqueEncoderRegistryTest, reregisteringSameEncoderIsIdempotent) {
  // Registration may happen at static-init time or lazily on first use, so the
  // same encoder arriving twice is expected and must not fail.
  const auto typeIdx = std::type_index(typeid(IdempotentPayload));
  registerOpaqueEncoderFn(typeIdx, &encodeOne, &longValues);
  registerOpaqueEncoderFn(typeIdx, &encodeOne, &longValues);
  EXPECT_EQ(getOpaqueEncoder(typeIdx), &encodeOne);
}

TEST(OpaqueEncoderRegistryTest, conflictingRegistrationThrows) {
  // Two different encoders for one type is a build-configuration bug. Dropping
  // the second silently would leave the winner decided by static-init order
  // across DSOs, so it fails instead -- and the first registration stands.
  const auto typeIdx = std::type_index(typeid(ConflictPayload));
  registerOpaqueEncoderFn(typeIdx, &encodeOne, &longValues);
  EXPECT_THROW(
      registerOpaqueEncoderFn(typeIdx, &encodeTwo, &longValues), Error);
  EXPECT_THROW(
      registerOpaqueEncoderFn(typeIdx, &encodeOne, &floatValues), Error);
  EXPECT_EQ(getOpaqueEncoder(typeIdx), &encodeOne);
  EXPECT_EQ(getOpaqueValueTypes(typeIdx), &longValues);
}

TEST(OpaqueEncoderRegistryTest, registeringNullEncoderThrows) {
  EXPECT_THROW(
      registerOpaqueEncoderFn(
          std::type_index(typeid(NullFnPayload)), nullptr, &longValues),
      Error);
}

TEST(OpaqueEncoderRegistryTest, registeringWithoutValueTypesThrows) {
  // The types an encoder writes complete its columns' output schemas.
  EXPECT_THROW(
      registerOpaqueEncoderFn(
          std::type_index(typeid(NullValueTypesPayload)), &encodeOne, nullptr),
      Error);
}

TEST(OpaqueEncoderRegistryTest, traitRegistrationWiresTheTraitsEncode) {
  registerOpaqueEncoder<TraitPayload>();
  EXPECT_EQ(
      getOpaqueEncoder(std::type_index(typeid(TraitPayload))),
      &OpaqueEncoder<TraitPayload>::encode);
  EXPECT_EQ(
      getOpaqueValueTypes(std::type_index(typeid(TraitPayload))),
      &OpaqueEncoder<TraitPayload>::valueTypes);
}

TEST(OpaqueEncoderRegistryTest, distinctTypesKeepDistinctEncoders) {
  // Entries are keyed by std::type_index, which is what velox
  // OpaqueType::typeIndex() carries, so two payload types never collide.
  registerOpaqueEncoder<TraitPayload>();
  registerOpaqueEncoder<OtherTraitPayload>();
  EXPECT_NE(
      getOpaqueEncoder(std::type_index(typeid(TraitPayload))),
      getOpaqueEncoder(std::type_index(typeid(OtherTraitPayload))));
}

} // namespace
} // namespace facebook::a11::encoder
