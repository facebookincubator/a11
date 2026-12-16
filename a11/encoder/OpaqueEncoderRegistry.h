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

// Registry for materializing OPAQUE custom-type columns in the a11 encoder. A
// client specializes the OpaqueEncoder<T> trait for their opaque payload type T
// and registers it; the jagged encoder then dispatches each OPAQUE column to
// its encoder, keyed by std::type_index(typeid(T)) -- exactly the
// velox::OpaqueType::typeIndex() carried by the column's type.
//
// An OPAQUE column is a peer input type of ARRAY / ROW / MAP: the payload is
// itself a container that expands into the column's features. An encoder writes
// into one caller-owned sink per output feature, positionally -- the same
// contract encodeJaggedInto() gives the ROW / MAP paths. The framework
// assembles those sinks into whatever output format was requested (DICT / LIST
// / SINGLE) and, because the sinks are the shared JaggedFeatureSink, the same
// encoder serves both the allocating encode() path and the rebatcher's
// streaming path. COMBINED is not offered: a KeyedJaggedTensor's feature-major
// values buffer cannot be laid out without every feature's total up front,
// which a fused streaming encoder never has.

#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <typeindex>

#include <c10/core/ScalarType.h>

#include "a11/encoder/SourceView.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"

namespace facebook::a11 {
struct JaggedFeatureSink;
} // namespace facebook::a11

namespace facebook::a11::encoder {

// The types an opaque encoder writes for a feature: its values', and its
// weights', which only a WEIGHTED leaf reads.
struct OpaqueValueTypes {
  at::ScalarType values;
  at::ScalarType weights{at::ScalarType::Undefined};
};

// Compile-time trait: specialize OpaqueEncoder<T> for an opaque payload type T,
// providing
//
//   static OpaqueValueTypes valueTypes(
//       const FeatureValueEncoding& encoding,
//       int64_t featureId);
//
// and
//
//   static int32_t encode(
//       const detail::SourceView<std::shared_ptr<void>>& source,
//       const FeatureValueEncoding& encoding,
//       std::span<const int64_t> featureIds,
//       int32_t firstRow,
//       int32_t numRows,
//       std::span<JaggedFeatureSink*> sinks);
//
//  - `source`: the column's opaque cells as a resolved stream. Read position i
//    with detail::isNullAt(source, i) and detail::valueAt(source, i), in that
//    order -- a dictionary's indices are unspecified where it is null.
//
//    The framework owns all input addressing, and has already folded it in:
//    range selection, dictionary/dedup resolution, nulls, and -- when the
//    column is a child of a ROW -- the parent's mapping and nulls merged with
//    the child's. So position i means the same thing whatever the input was
//    wrapped in, and an encoder never resolves an indirection itself. The
//    void*->T* cast stays with the encoder, which knows T.
//
//    This is the same SourceView the dense populate kernels consume, which is
//    what makes an opaque encoder an ordinary kernel -- a source stream in, a
//    tensor sink out -- rather than the one input path that speaks Velox.
//
//    LIFETIME: valid for the duration of the call only. It borrows from the
//    input vector and from a per-encode arena that is reset between calls, so
//    an encoder must not retain it or anything pointing into it.
//  - `encoding`: the FeatureValueEncoding for this column's output -- the
//    generic union (dense / jagged / group / ...), so this API is not tied
//    to one layout and the encoder interprets it (e.g. encoding.jagged()).
//    Opaque is dispatched from the jagged encoder today, so `encoding`
//    currently holds the jagged variant; dense/group layouts can reuse the
//    same encoder once those encode paths gain opaque support.
//  - `featureIds`: the column's output features, in output order. This is the
//    encoder's position map: the sink at index i receives feature
//    featureIds[i], so an encoder translates its own internal features into
//    output positions once and then writes positionally. Ids absent from this
//    list are not requested -- skipping their decode is the point of passing
//    it.
//  - `firstRow` / `numRows`: the batch's rows within `source`. The column is
//    handed over unsliced, so output row i is stream position `firstRow + i`:
//    an encoder offsets its reads (isNullAt(source, firstRow + i)) and writes
//    exactly `numRows` rows to every sink.
//  - `sinks`: parallel to `featureIds`. The encoder owns the whole column, so
//    it must drive every sink exactly once, in the usual JaggedFeatureSink
//    drive order (see TensorEncoder.h); a requested feature it has no data for
//    is just zero values across the batch's rows. That keeps the per-feature
//    streams of a rebatching caller advancing together.
//
//    The boundary buffer an encoder fills must hold what the column asked for:
//    `encoding.jagged()->boundaryRepr()`, also readable as
//    `sinks[i]->boundaryRepr()`. OFFSETS means cumulative starts rebased by the
//    `outBase` reserveOffsets() reports; LENGTHS means per-row counts, which
//    are position-independent and ignore that base. The framework tags the
//    tensor it builds from the declared representation and never converts, so
//    an encoder that writes the other one silently mislabels its output.
//  - returns the number of rows written to each sink, which the framework
//    checks against `numRows`. An encoder that mishandles the row window fails
//    loudly instead of silently producing a short or overlong batch.
//
// valueTypes() declares, before any data, the types encode() writes for
// feature `featureId` of a column of `encoding`: the one thing about its output
// the column's metadata cannot say, as only the encoder knows its payload. It
// completes the column's output schema, so encode() must write exactly these
// types, whatever the batch -- an empty one included.
//
// A presence bitmask (a jagged column whose valueEncoding is bitmask) packs a
// group's features into one int32 per element, a bit each, so no feature's
// values reach its output. It asks an OPAQUE feature's encoder for the
// feature's values as any one-level jagged feature's: LENGTHS boundaries over
// scalar values with a mask (ADD_MASK), into a sink of its own, with
// kNoFeatureId. The encoder's valueTypes() declares INTEGER or BIGINT values
// for that encoding. The column checks that the group's features agree on each
// row's count, and sets a feature's bit where its element is non-null and
// exceeds zero.
//
// valueTypes() is also how an encoder declines a layout: for an `encoding`
// encode() cannot write, it throws, naming its payload and the layout. A11
// asks it for each OPAQUE input a column routes, before using it
// (routeOpaqueInput()), so the encoder's reason is the error a caller sees.
//
// Hooking up an encoder for payload type MyPayload:
//
//   namespace facebook::a11::encoder {
//   template <>
//   struct OpaqueEncoder<MyPayload> {
//     static OpaqueValueTypes valueTypes(
//         const FeatureValueEncoding& encoding,
//         int64_t featureId) {
//       return {.values = at::kLong};
//     }
//
//     static int32_t encode(
//         const detail::SourceView<std::shared_ptr<void>>& source,
//         const FeatureValueEncoding& encoding,
//         std::span<const int64_t> featureIds,
//         int32_t firstRow,
//         int32_t numRows,
//         std::span<JaggedFeatureSink*> sinks) {
//       ...
//     }
//   };
//   } // namespace facebook::a11::encoder
//
//   // Once, at static-init time or on first use:
//   registerOpaqueEncoder<MyPayload>();
//
// See tests/OpaqueEncoderRegistryTest.cpp for a complete, compiling encoder.
//
// The primary template is intentionally undefined, so registering a type whose
// trait is not specialized is a compile error.
template <typename T>
struct OpaqueEncoder;

// A plain function pointer, not a std::function: registerOpaqueEncoder<T>()
// can only ever produce &OpaqueEncoder<T>::encode, so two registrations for one
// type are comparable. That lets a genuine conflict be rejected while
// re-registering the same encoder stays silently idempotent.
using OpaqueEncodeFn = int32_t (*)(
    const detail::SourceView<std::shared_ptr<void>>& source,
    const FeatureValueEncoding& encoding,
    std::span<const int64_t> featureIds,
    int32_t firstRow,
    int32_t numRows,
    std::span<JaggedFeatureSink*> sinks);

// The same for valueTypes(), which declares the types encode() writes.
using OpaqueValueTypesFn = OpaqueValueTypes (*)(
    const FeatureValueEncoding& encoding,
    int64_t featureId);

// Registers a type-erased encoder under `typeIdx` (== velox
// OpaqueType::typeIndex()): `encode`, and `valueTypes`, the types it writes.
// Thread-safe, so registration may happen at static-init time or lazily on
// first use. Re-registering the same encoder is idempotent; registering a
// *different* one for a type that already has an encoder throws, rather than
// letting static-init order across DSOs silently decide which one wins.
void registerOpaqueEncoderFn(
    std::type_index typeIdx,
    OpaqueEncodeFn encode,
    OpaqueValueTypesFn valueTypes);

// Looks up the encoder for `typeIdx`; returns nullptr when none is registered
// (check with `if (fn)`). Returns by value so the result stays valid without
// holding the registry lock.
OpaqueEncodeFn getOpaqueEncoder(std::type_index typeIdx);

// Looks up the types the encoder for `typeIdx` writes; nullptr when none is
// registered.
OpaqueValueTypesFn getOpaqueValueTypes(std::type_index typeIdx);

// The feature id routeOpaqueInput() passes for an input the column names no
// feature for, such as a bitmask group's child.
inline constexpr int64_t kNoFeatureId = -1;

// Routes an input of OPAQUE type `typeIdx`, named `typeName`, of a column of
// `encoding` to its registered encoder: the types it writes for feature
// `featureId`, or kNoFeatureId, of that layout. Fails when the type has no
// encoder; an encoder that cannot write the layout throws, in its own words.
OpaqueValueTypes routeOpaqueInput(
    std::type_index typeIdx,
    std::string_view typeName,
    const FeatureValueEncoding& encoding,
    int64_t featureId);

// Auto-wires the compile-time trait into the runtime registry.
template <typename T>
void registerOpaqueEncoder() {
  registerOpaqueEncoderFn(
      std::type_index(typeid(T)),
      &OpaqueEncoder<T>::encode,
      &OpaqueEncoder<T>::valueTypes);
}

} // namespace facebook::a11::encoder
