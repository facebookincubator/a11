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

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ATen/ATen.h>
#include <string_view>

#include <gtest/gtest.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/encoder/BitmaskEncoder.h"
#include "a11/encoder/JaggedEncoder.h"
#include "a11/encoder/JaggedSinks.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/MetadataToString.h"
#include "a11/encoder/OpaqueEncoderRegistry.h"
#include "a11/encoder/RebatchEncoder.h"
#include "a11/encoder/ResolveTensorSchema.h"
#include "a11/encoder/TensorEncoder.h"
#include "a11/encoder/tests/PoisoningAllocator.h"
#include "a11/fuzzer/TensorEquals.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/VectorTypeUtils.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11 {
namespace {

// Idiomatic Velox spelling of a FlatVector of OPAQUE cells (each a
// std::shared_ptr<void>); see velox/vector/VectorTypeUtils.h.
using FlatVectorOpaque = velox::KindToFlatVector<velox::TypeKind::OPAQUE>::type;

// One cell of the example opaque column: a reference to the batch's
// materialized features plus the row of that batch this cell stands for. Every
// cell shares the one vector -- an opaque payload exists precisely to avoid
// copying per row -- so a cell is a one-row slice by reference.
//
// The children are ROW<ARRAY<bigint>, ...> for a flat encoding and
// ROW<ARRAY<ARRAY<bigint>>, ...> for a nested one; the encoder picks which to
// read from the FeatureValueEncoding union it is handed, which is what that
// union is for.
//
// Naming the row rather than assuming cell i is payload row i keeps the encoder
// correct under any row mapping the framework hands it, and lets a test hand
// the very same vector to the ordinary encode path and compare, with no second
// construction of the data to drift. The encoder below still reads the vectors
// by hand: reusing a11's own kernels would make that comparison circular.
struct OpaqueCustomPayload {
  velox::RowVectorPtr features;
  velox::vector_size_t row;
};

// An opaque payload that is deliberately never registered, to exercise the
// "no encoder registered" error path.
struct UnregisteredPayload {};

// An opaque payload whose encoder asks for the nested inner sink and then
// never drives it, to exercise TensorSink::takeResult()'s null guard.
struct UndrivenInnerPayload {};

// An opaque payload whose encoder writes offsets that go backwards, so a row's
// values would start before the previous row's ended.
struct DecreasingOffsetsPayload {};

// An opaque payload whose encoder ignores the base reserveOffsets() handed it,
// so its offsets address the wrong region of a shared values buffer.
struct OffsetsIgnoringBasePayload {};

// An opaque payload whose encoder deliberately drives fewer rows than the
// batch, to exercise encodeJaggedOpaqueEntries' per-feature row check.
struct MisshapenPayload {};

// An opaque payload whose encoder reports a row count that disagrees with the
// batch, to exercise the framework's row-window check.
struct WrongRowCountPayload {};

// An opaque payload whose encoder writes values but no weights, to check what
// happens when the metadata asks for WEIGHTED and the encoder does not comply.
struct WeightlessPayload {};

// An opaque payload whose encoder reserves fewer weights than values.
struct MismatchedWeightsPayload {};

// An opaque payload whose encoder writes weights the metadata never asked for.
struct UnwantedWeightsPayload {};

// An opaque payload whose encoder writes a mask the metadata never asked for.
struct UnwantedMaskPayload {};

// An opaque payload whose encoder writes only events, jagged over jagged over
// dense values, and declines any other layout when asked for its value types.
struct EventsOnlyPayload {};

// An opaque payload of one list of T per cell, whose encoder writes only a
// presence bitmask's feature: the lists, one-level jagged with a mask
// (detail::bitmaskOpaqueFeatureEncoding()).
template <typename T>
struct ScalarListPayloadOf {
  std::vector<std::optional<T>> values;
};
using ScalarListPayload = ScalarListPayloadOf<int64_t>;

// An opaque payload whose encoder writes values of a type other than the one
// it declares.
struct MistypedPayload {};

// An opaque payload whose encoder declares bool values for any layout.
struct BoolValuesPayload {};

// An opaque payload whose encoder commits more nested rows than it writes inner
// offsets for. encodeJaggedOpaqueEntries checks the outer row count per
// feature; this is the nested-level counterpart, where the outer offsets index
// past the end of the inner tensor.
struct MisshapenNestedPayload {};

// The largest rebase any sink handed the example encoder. A one-shot sink
// always rebases at 0, so only the rebatcher's streaming sink -- which carries
// a running value count across slices -- can push this above zero.
int64_t& maxSinkBase() {
  static int64_t value = 0;
  return value;
}

int64_t& maxOuterSinkBase() {
  static int64_t value = 0;
  return value;
}

int64_t& maxInnerSinkBase() {
  static int64_t value = 0;
  return value;
}

// The cell at `batchRow`, or nullptr when it is null.
const OpaqueCustomPayload* cellAt(
    const detail::SourceView<std::shared_ptr<void>>& source,
    int32_t batchRow) {
  if (detail::isNullAt(source, batchRow)) {
    return nullptr;
  }
  // Indexed by hand rather than through valueAt(), which returns T by value:
  // free for a scalar, an atomic refcount bump for a shared_ptr. The cell is
  // owned by the input vector, so a reference is safe for the call's duration.
  const auto& cell =
      source.values()[source.indices ? source.indices[batchRow] : batchRow];
  return static_cast<const OpaqueCustomPayload*>(cell.get());
}

// The ARRAY<bigint> child carrying `featureId`, or nullptr when the batch does
// not carry that feature.
// The child carrying `featureId`, or nullptr when the batch does not carry it.
const velox::BaseVector* featureChildVector(
    const velox::RowVector& features,
    int64_t featureId) {
  const auto& rowType = features.type()->asRow();
  const auto name = std::to_string(featureId);
  for (velox::column_index_t child = 0; child < rowType.size(); ++child) {
    if (rowType.nameOf(child) == name) {
      return features.childAt(child).get();
    }
  }
  return nullptr;
}

const velox::ArrayVector* featureChild(
    const velox::RowVector& features,
    int64_t featureId) {
  const auto* child = featureChildVector(features, featureId);
  return child == nullptr ? nullptr
                          : child->asChecked<const velox::ArrayVector>();
}

// One row's key/weight pairs for a WEIGHTED feature, whose payload child is a
// MAP<bigint, real>: the keys are the values, the map values are the weights.
struct RowPairs {
  const velox::FlatVector<int64_t>* keys{nullptr};
  const velox::FlatVector<float>* weights{nullptr};
  velox::vector_size_t start{0};
  velox::vector_size_t size{0};
};

RowPairs pairsAt(
    const detail::SourceView<std::shared_ptr<void>>& source,
    int32_t batchRow,
    int64_t featureId) {
  const auto* cell = cellAt(source, batchRow);
  if (cell == nullptr) {
    return {};
  }
  const auto* child = featureChildVector(*cell->features, featureId);
  if (child == nullptr) {
    return {};
  }
  const auto* pairs = child->asChecked<const velox::MapVector>();
  if (pairs->isNullAt(cell->row)) {
    return {};
  }
  return {
      pairs->mapKeys()->asChecked<velox::FlatVector<int64_t>>(),
      pairs->mapValues()->asChecked<velox::FlatVector<float>>(),
      pairs->offsetAt(cell->row),
      pairs->sizeAt(cell->row)};
}

// One row's slice of a feature's values, viewed in place. `elements` is null
// for an empty slice; otherwise the row occupies [start, start + size).
// Keeping the vector rather than a bare pointer lets the caller read
// per-element validity, which ADD_MASK needs.
struct RowValues {
  const velox::FlatVector<int64_t>* elements{nullptr};
  velox::vector_size_t start{0};
  velox::vector_size_t size{0};
};

// The values `featureId` holds for one batch row: empty for a null cell, for a
// feature the batch does not carry, or for a null array. The cell names the row
// of the shared batch it stands for, so nothing here assumes the payload's row
// space matches the column's.
//
// This example is single-typed: the payload's arrays are BIGINT, so the sink's
// values are at::kLong and the asChecked below is what enforces it. A payload
// carrying other types would derive the dtype from its own elements
// (detail::toScalarType maps Velox kinds) and read them accordingly.
RowValues valuesAt(
    const detail::SourceView<std::shared_ptr<void>>& source,
    int32_t batchRow,
    int64_t featureId) {
  const auto* cell = cellAt(source, batchRow);
  if (cell == nullptr) {
    return {};
  }
  const auto* events = featureChild(*cell->features, featureId);
  if (events == nullptr || events->isNullAt(cell->row)) {
    return {};
  }
  return {
      events->elements()->asChecked<velox::FlatVector<int64_t>>(),
      events->rawOffsets()[cell->row],
      events->rawSizes()[cell->row]};
}

// One row's events for a nested-jagged feature: the inner ARRAY<bigint> vector
// holding every event in the batch, plus the range of events this row occupies.
struct RowEvents {
  const velox::ArrayVector* events{nullptr};
  velox::vector_size_t start{0};
  velox::vector_size_t size{0};
};

// The events `featureId` holds for one batch row: empty for a null cell, for a
// feature the batch does not carry, or for a null event list.
RowEvents eventsAt(
    const detail::SourceView<std::shared_ptr<void>>& source,
    int32_t batchRow,
    int64_t featureId) {
  const auto* cell = cellAt(source, batchRow);
  if (cell == nullptr) {
    return {};
  }
  const auto* rows = featureChild(*cell->features, featureId);
  if (rows == nullptr || rows->isNullAt(cell->row)) {
    return {};
  }
  return {
      rows->elements()->asChecked<velox::ArrayVector>(),
      rows->rawOffsets()[cell->row],
      rows->rawSizes()[cell->row]};
}

// The values of one event within a row's event range; empty for a null event.
RowValues eventValues(const RowEvents& row, velox::vector_size_t index) {
  const auto event = row.start + index;
  if (row.events->isNullAt(event)) {
    return {};
  }
  return {
      row.events->elements()->asChecked<velox::FlatVector<int64_t>>(),
      row.events->rawOffsets()[event],
      row.events->rawSizes()[event]};
}

} // namespace

// Example usage: specialize OpaqueEncoder<T> for the payload type. The encoder
// owns the whole column, so it walks featureIds -- the output order -- and
// drives every sink, writing each feature's values straight into the sink's
// reserved buffers. It is oblivious to the output format (DICT / LIST /
// SINGLE) and to whether the sinks are one-shot or streaming.
//
// One payload serves both jagged layouts. The FeatureValueEncoding union says
// which one the caller wants -- dense values for a flat feature, jagged values
// for a nested one -- and the encoder reads the matching shape out of its own
// vectors. That is what the union is for, and what a payload supporting more
// than one layout has to do.
namespace encoder {
namespace {

// Flat: one level of offsets, ROW<ARRAY<bigint>, ...> children.
// How many values a row contributes: SKIP drops nulls from the output
// entirely, while ADD_MASK and NO_MASK keep them (zeroed).
int64_t contributedValues(const RowValues& slice, bool skipsNulls) {
  if (!skipsNulls) {
    return slice.size;
  }
  int64_t kept = 0;
  for (velox::vector_size_t i = 0; i < slice.size; ++i) {
    if (!slice.elements->isNullAt(slice.start + i)) {
      ++kept;
    }
  }
  return kept;
}

// Writes one scalar feature's boundaries, offsets or the lengths the sink asks
// for, its values, and its validity mask when the encoding asks for one.
void fillScalarFeature(
    const detail::SourceView<std::shared_ptr<void>>& source,
    int32_t firstRow,
    int32_t numRowsToEncode,
    int64_t featureId,
    int64_t base,
    bool skipsNulls,
    bool lengths,
    int64_t* offsets,
    int64_t* values,
    bool* mask) {
  int64_t run = base;
  for (int32_t row = 0; row < numRowsToEncode; ++row) {
    const auto slice = valuesAt(source, firstRow + row, featureId);
    offsets[row] = lengths ? contributedValues(slice, skipsNulls) : run;
    for (velox::vector_size_t i = 0; i < slice.size; ++i) {
      const auto element = slice.start + i;
      // a11 zeroes the data at null positions rather than leaving whatever the
      // payload held there; see EncoderFuzzerTest's null-zeroing check.
      const bool isNull = slice.elements->isNullAt(element);
      if (isNull && skipsNulls) {
        // SKIP drops the value, which also shortens the row.
        continue;
      }
      *values++ = isNull ? 0 : slice.elements->valueAt(element);
      if (mask != nullptr) {
        *mask++ = !isNull;
      }
    }
    run += contributedValues(slice, skipsNulls);
  }
}

// Writes one weighted feature's offsets, values and weights. WEIGHTED requires
// SKIP null handling, so there is no mask and no null position to zero.
void fillWeightedFeature(
    const detail::SourceView<std::shared_ptr<void>>& source,
    int32_t firstRow,
    int32_t numRowsToEncode,
    int64_t featureId,
    int64_t base,
    int64_t* offsets,
    int64_t* values,
    float* weights) {
  int64_t run = base;
  for (int32_t row = 0; row < numRowsToEncode; ++row) {
    offsets[row] = run;
    const auto pairs = pairsAt(source, firstRow + row, featureId);
    for (velox::vector_size_t i = 0; i < pairs.size; ++i) {
      *values++ = pairs.keys->valueAt(pairs.start + i);
      *weights++ = pairs.weights->valueAt(pairs.start + i);
    }
    run += pairs.size;
  }
}

void encodeFlatFeatures(
    const detail::SourceView<std::shared_ptr<void>>& source,
    const DenseFeatureMetadata& dense,
    std::span<const int64_t> featureIds,
    int32_t firstRow,
    int32_t numRowsToEncode,
    std::span<JaggedFeatureSink*> sinks) {
  // Only the encoder knows which values are null, so ADD_MASK is its job to
  // honour: the framework cannot fill a validity mask on its behalf. WEIGHTED
  // is likewise the encoder's to drive -- reserveWeights() alongside
  // reserveValues(), and the sink assembles the DenseWeightedTensor.
  const bool addsMask = *dense.nullHandling() == NullHandling::ADD_MASK;
  const bool skipsNulls = *dense.nullHandling() == NullHandling::SKIP;
  const bool weighted = *dense.featureType() == DenseFeatureType::WEIGHTED;

  for (size_t f = 0; f < featureIds.size(); ++f) {
    const auto featureId = featureIds[f];

    // The rows are walked twice because reserveValues() needs the total
    // before the first write. A feature no row contributes to totals 0, which
    // writes the empty feature naturally.
    int64_t total = 0;
    for (int32_t row = 0; row < numRowsToEncode; ++row) {
      total += weighted
          ? pairsAt(source, firstRow + row, featureId).size
          : contributedValues(
                valuesAt(source, firstRow + row, featureId), skipsNulls);
    }

    // Offsets (rebased by the sink's running base) and values go straight
    // into the sink's reserved buffers. Every row gets an offset, including
    // the ones contributing no values.
    auto& sink = *sinks[f];
    int64_t base = 0;
    int64_t* offsets = sink.reserveOffsets(numRowsToEncode, base);
    maxSinkBase() = std::max(maxSinkBase(), base);
    // kLong because valuesAt() reads the payload's arrays as BIGINT.
    auto* out =
        reinterpret_cast<int64_t*>(sink.reserveValues(total, at::kLong));
    bool* mask = addsMask ? sink.reserveMask(total) : nullptr;
    auto* weights = weighted
        ? reinterpret_cast<float*>(sink.reserveWeights(total, at::kFloat))
        : nullptr;

    if (weighted) {
      fillWeightedFeature(
          source,
          firstRow,
          numRowsToEncode,
          featureId,
          base,
          offsets,
          out,
          weights);
    } else {
      fillScalarFeature(
          source,
          firstRow,
          numRowsToEncode,
          featureId,
          base,
          skipsNulls,
          sink.boundaryRepr() == JaggedRepr::Lengths,
          offsets,
          out,
          mask);
    }
    sink.commit(total);
    sink.commitOffsets(numRowsToEncode);
  }
}

// Nested: two levels of offsets, ROW<ARRAY<ARRAY<bigint>>, ...> children.
void encodeNestedFeatures(
    const detail::SourceView<std::shared_ptr<void>>& source,
    const JaggedFeatureMetadata& innerJagged,
    std::span<const int64_t> featureIds,
    int32_t firstRow,
    int32_t numRows,
    std::span<JaggedFeatureSink*> sinks) {
  A11_CHECK(
      innerJagged.valueEncoding().has_value() &&
          innerJagged.valueEncoding()->dense().has_value(),
      "example nested OPAQUE encoder requires dense event values");
  const auto& innerDense = *innerJagged.valueEncoding()->dense();
  const bool addsMask = *innerDense.nullHandling() == NullHandling::ADD_MASK;
  const bool skipsNulls = *innerDense.nullHandling() == NullHandling::SKIP;

  for (size_t f = 0; f < featureIds.size(); ++f) {
    const auto featureId = featureIds[f];

    // Two counts are needed before the first write: the outer sink reserves
    // per-row offsets and commits the nested-row total, and the inner sink
    // reserves per-event offsets and the value total.
    int64_t numEvents = 0;
    int64_t numValues = 0;
    for (int32_t row = 0; row < numRows; ++row) {
      const auto events = eventsAt(source, firstRow + row, featureId);
      numEvents += events.size;
      for (velox::vector_size_t event = 0; event < events.size; ++event) {
        numValues += contributedValues(eventValues(events, event), skipsNulls);
      }
    }

    auto& outer = *sinks[f];
    int64_t outerBase = 0;
    auto* outerOffsets = outer.reserveOffsets(numRows, outerBase);
    maxOuterSinkBase() = std::max(maxOuterSinkBase(), outerBase);
    int64_t eventOffset = outerBase;
    for (int32_t row = 0; row < numRows; ++row) {
      const auto numRowEvents =
          eventsAt(source, firstRow + row, featureId).size;
      outerOffsets[row] = outer.boundaryRepr() == JaggedRepr::Lengths
          ? numRowEvents
          : eventOffset;
      eventOffset += numRowEvents;
    }
    outer.commitOffsets(numRows);
    outer.commitNestedRows(numEvents);

    auto* inner = outer.nestedInner();
    A11_CHECK(
        inner != nullptr, "nested-jagged encoding requires a nested sink");
    int64_t innerBase = 0;
    auto* innerOffsets = inner->reserveOffsets(numEvents, innerBase);
    maxInnerSinkBase() = std::max(maxInnerSinkBase(), innerBase);
    auto* out =
        reinterpret_cast<int64_t*>(inner->reserveValues(numValues, at::kLong));
    bool* mask = addsMask ? inner->reserveMask(numValues) : nullptr;

    int64_t innerRow = 0;
    int64_t valueOffset = innerBase;
    for (int32_t row = 0; row < numRows; ++row) {
      const auto events = eventsAt(source, firstRow + row, featureId);
      for (velox::vector_size_t event = 0; event < events.size; ++event) {
        const auto values = eventValues(events, event);
        const auto numEventValues = contributedValues(values, skipsNulls);
        innerOffsets[innerRow++] = inner->boundaryRepr() == JaggedRepr::Lengths
            ? numEventValues
            : valueOffset;
        for (velox::vector_size_t i = 0; i < values.size; ++i) {
          const auto element = values.start + i;
          const bool isNull = values.elements->isNullAt(element);
          if (isNull && skipsNulls) {
            // SKIP drops the value, which also shortens the event.
            continue;
          }
          *out++ = isNull ? 0 : values.elements->valueAt(element);
          if (mask != nullptr) {
            *mask++ = !isNull;
          }
        }
        valueOffset += numEventValues;
      }
    }
    inner->commit(numValues);
    inner->commitOffsets(numEvents);
  }
}

} // namespace

template <>
struct OpaqueEncoder<OpaqueCustomPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>& source,
      const FeatureValueEncoding& encoding,
      std::span<const int64_t> featureIds,
      int32_t firstRow,
      int32_t numRowsToEncode,
      std::span<JaggedFeatureSink*> sinks) {
    A11_CHECK(
        encoding.getType() == FeatureValueEncoding::Type::jagged &&
            encoding.jagged()->valueEncoding().has_value(),
        "example encoder produces jagged features, got encoding type {}",
        static_cast<int>(encoding.getType()));

    // The framework resolved the column's addressing; the encoder only reads
    // it. Output row r is batch row firstRow + r, and each cell names the row
    // of the shared batch it stands for.
    const auto& valueEncoding = *encoding.jagged()->valueEncoding();
    switch (valueEncoding.getType()) {
      case FeatureValueEncoding::Type::dense:
        encodeFlatFeatures(
            source,
            *valueEncoding.dense(),
            featureIds,
            firstRow,
            numRowsToEncode,
            sinks);
        break;
      case FeatureValueEncoding::Type::jagged:
        encodeNestedFeatures(
            source,
            *valueEncoding.jagged(),
            featureIds,
            firstRow,
            numRowsToEncode,
            sinks);
        break;
      default:
        A11_FAIL(
            "example encoder requires dense or jagged values, got encoding "
            "type {}",
            static_cast<int>(valueEncoding.getType()));
    }
    return numRowsToEncode;
  }
};

// Drives one value per row, plus `weights` weights (-1 for none), so the tests
// below can pair each metadata shape with a non-complying encoder.
template <int32_t kWeightDelta, bool kWritesWeights, bool kWritesMask = false>
int32_t encodeOnePerRow(int32_t numRows, std::span<JaggedFeatureSink*> sinks) {
  for (auto* sink : sinks) {
    int64_t base = 0;
    auto* offsets = sink->reserveOffsets(numRows, base);
    for (int32_t row = 0; row < numRows; ++row) {
      offsets[row] = base + row;
    }
    auto* values =
        reinterpret_cast<int64_t*>(sink->reserveValues(numRows, at::kLong));
    for (int32_t row = 0; row < numRows; ++row) {
      values[row] = row;
    }
    if (kWritesMask) {
      auto* mask = sink->reserveMask(numRows);
      for (int32_t row = 0; row < numRows; ++row) {
        mask[row] = true;
      }
    }
    if (kWritesWeights) {
      const auto count = numRows + kWeightDelta;
      auto* weights =
          reinterpret_cast<float*>(sink->reserveWeights(count, at::kFloat));
      for (int32_t i = 0; i < count; ++i) {
        weights[i] = 1.0f;
      }
    }
    sink->commit(numRows);
    sink->commitOffsets(numRows);
  }
  return numRows;
}

template <>
struct OpaqueEncoder<WeightlessPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    return encodeOnePerRow<0, false>(numRows, sinks);
  }
};

template <>
struct OpaqueEncoder<MismatchedWeightsPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    return encodeOnePerRow<-1, true>(numRows, sinks);
  }
};

template <>
struct OpaqueEncoder<UnwantedWeightsPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    return encodeOnePerRow<0, true>(numRows, sinks);
  }
};

template <>
struct OpaqueEncoder<EventsOnlyPayload> {
  static OpaqueValueTypes valueTypes(
      const FeatureValueEncoding& encoding,
      int64_t) {
    A11_CHECK(
        encoding.getType() == FeatureValueEncoding::Type::jagged &&
            encoding.jagged()->valueEncoding().has_value() &&
            encoding.jagged()->valueEncoding()->jagged().has_value(),
        "EventsOnlyPayload encodes only events, not {}",
        a11::toString(encoding));
    return {.values = at::kLong};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    return encodeOnePerRow<0, false>(numRows, sinks);
  }
};

template <typename T>
struct OpaqueEncoder<ScalarListPayloadOf<T>> {
  static OpaqueValueTypes valueTypes(
      const FeatureValueEncoding& encoding,
      int64_t featureId) {
    A11_CHECK(
        isBitmaskFeature(encoding) && featureId == kNoFeatureId,
        "ScalarListPayload encodes only as a presence bitmask's feature, not {}",
        a11::toString(encoding));
    return {.values = c10::CppTypeToScalarType<T>::value};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>& source,
      const FeatureValueEncoding& encoding,
      std::span<const int64_t> featureIds,
      int32_t firstRow,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    A11_CHECK(isBitmaskFeature(encoding));
    A11_CHECK_EQ(featureIds.size(), 1);
    auto& sink = *sinks.front();

    // Each row's list, empty where its cell is null.
    std::vector<const std::vector<std::optional<T>>*> lists(numRows);
    int64_t numValues = 0;
    for (int32_t row = 0; row < numRows; ++row) {
      if (!detail::isNullAt(source, firstRow + row)) {
        lists[row] = &static_cast<const ScalarListPayloadOf<T>*>(
                          detail::valueAt(source, firstRow + row).get())
                          ->values;
        numValues += static_cast<int64_t>(lists[row]->size());
      }
    }

    // Each row's length.
    int64_t base = 0;
    auto* lengths = sink.reserveOffsets(numRows, base);
    for (int32_t row = 0; row < numRows; ++row) {
      lengths[row] =
          lists[row] == nullptr ? 0 : static_cast<int64_t>(lists[row]->size());
    }

    // Each element's value and whether it is non-null.
    auto* values = reinterpret_cast<T*>(
        sink.reserveValues(numValues, c10::CppTypeToScalarType<T>::value));
    auto* valid = sink.reserveMask(numValues);
    for (const auto* list : lists) {
      if (list != nullptr) {
        for (const auto& value : *list) {
          *values++ = value.value_or(0);
          *valid++ = value.has_value();
        }
      }
    }
    sink.commit(numValues);
    sink.commitOffsets(numRows);
    return numRows;
  }

 private:
  static bool isBitmaskFeature(const FeatureValueEncoding& encoding) {
    return encoding.getType() == FeatureValueEncoding::Type::jagged &&
        *encoding.jagged() == detail::bitmaskOpaqueFeatureEncoding();
  }
};

template <>
struct OpaqueEncoder<UnwantedMaskPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    return encodeOnePerRow<0, false, true>(numRows, sinks);
  }
};

template <>
struct OpaqueEncoder<MistypedPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kInt};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    return encodeOnePerRow<0, false>(numRows, sinks);
  }
};

template <>
struct OpaqueEncoder<BoolValuesPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kBool};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>&,
      const FeatureValueEncoding&,
      std::span<const int64_t>,
      int32_t,
      int32_t,
      std::span<JaggedFeatureSink*>) {
    A11_FAIL("BoolValuesPayload is never encoded");
  }
};

template <>
struct OpaqueEncoder<UndrivenInnerPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>& /*source*/,
      const FeatureValueEncoding& /*encoding*/,
      std::span<const int64_t> /*featureIds*/,
      int32_t /*firstRow*/,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    for (auto* sink : sinks) {
      // Requesting the inner sink makes this a nested column; leaving it
      // undriven is the bug under test.
      (void)sink->nestedInner();
      int64_t base = 0;
      int64_t* offsets = sink->reserveOffsets(numRows, base);
      std::fill(offsets, offsets + numRows, base);
      sink->commitOffsets(numRows);
    }
    return numRows;
  }
};

template <>
struct OpaqueEncoder<MisshapenPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>& /*source*/,
      const FeatureValueEncoding& /*encoding*/,
      std::span<const int64_t> /*featureIds*/,
      int32_t /*firstRow*/,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    for (auto* sink : sinks) {
      // A single per-row offset, ignoring the real batch size, so a multi-row
      // column trips encodeJaggedOpaqueEntries' per-feature row check.
      int64_t base = 0;
      int64_t* offsets = sink->reserveOffsets(/*numRows=*/1, base);
      offsets[0] = base;
      sink->reserveValues(0, at::kLong);
      sink->commit(0);
      sink->commitOffsets(1);
    }
    return numRows;
  }
};
template <>
struct OpaqueEncoder<OffsetsIgnoringBasePayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>& /*source*/,
      const FeatureValueEncoding& /*encoding*/,
      std::span<const int64_t> /*featureIds*/,
      int32_t /*firstRow*/,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    for (auto* sink : sinks) {
      int64_t base = 0;
      int64_t* offsets = sink->reserveOffsets(numRows, base);
      auto* values =
          reinterpret_cast<int64_t*>(sink->reserveValues(numRows, at::kLong));
      for (int32_t row = 0; row < numRows; ++row) {
        offsets[row] = base + numRows;
        values[row] = row;
      }
      sink->commit(numRows);
      sink->commitOffsets(numRows);
    }
    return numRows;
  }
};

template <>
struct OpaqueEncoder<DecreasingOffsetsPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>& /*source*/,
      const FeatureValueEncoding& /*encoding*/,
      std::span<const int64_t> /*featureIds*/,
      int32_t /*firstRow*/,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    for (auto* sink : sinks) {
      int64_t base = 0;
      int64_t* offsets = sink->reserveOffsets(numRows, base);
      auto* values =
          reinterpret_cast<int64_t*>(sink->reserveValues(numRows, at::kLong));
      // Starts at the base so the first-offset check passes, then goes
      // backwards on the last row -- the monotonicity loop is the only thing
      // that can catch this.
      for (int32_t row = 0; row < numRows; ++row) {
        offsets[row] = base + (row == 0 ? 0 : numRows - row);
        values[row] = row;
      }
      sink->commit(numRows);
      sink->commitOffsets(numRows);
    }
    return numRows;
  }
};

template <>
struct OpaqueEncoder<WrongRowCountPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>& /*source*/,
      const FeatureValueEncoding& /*encoding*/,
      std::span<const int64_t> /*featureIds*/,
      int32_t /*firstRow*/,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    for (auto* sink : sinks) {
      int64_t base = 0;
      int64_t* offsets = sink->reserveOffsets(numRows, base);
      std::fill(offsets, offsets + numRows, base);
      sink->reserveValues(0, at::kLong);
      sink->commit(0);
      sink->commitOffsets(numRows);
    }
    // The sinks were driven correctly; only the reported count is wrong.
    return numRows + 1;
  }
};

template <>
struct OpaqueEncoder<MisshapenNestedPayload> {
  static OpaqueValueTypes valueTypes(const FeatureValueEncoding&, int64_t) {
    return {.values = at::kLong, .weights = at::kFloat};
  }

  static int32_t encode(
      const detail::SourceView<std::shared_ptr<void>>& /*source*/,
      const FeatureValueEncoding& /*encoding*/,
      std::span<const int64_t> /*featureIds*/,
      int32_t /*firstRow*/,
      int32_t numRows,
      std::span<JaggedFeatureSink*> sinks) {
    for (auto* sink : sinks) {
      // The outer level claims two nested rows per row...
      int64_t outerBase = 0;
      auto* outerOffsets = sink->reserveOffsets(numRows, outerBase);
      for (int32_t row = 0; row < numRows; ++row) {
        outerOffsets[row] = outerBase + 2 * row;
      }
      sink->commitOffsets(numRows);
      sink->commitNestedRows(2 * numRows);

      // ...while the inner level supplies a single one, so the outer offsets
      // index past the end of the inner tensor.
      auto* inner = sink->nestedInner();
      A11_CHECK(inner != nullptr);
      int64_t innerBase = 0;
      auto* innerOffsets = inner->reserveOffsets(1, innerBase);
      innerOffsets[0] = innerBase;
      inner->reserveValues(0, at::kLong);
      inner->commit(0);
      inner->commitOffsets(1);
    }
    return numRows;
  }
};
} // namespace encoder

namespace {

// One nullable int64 list per row, null where the row is.
using ScalarLists =
    std::vector<std::optional<std::vector<std::optional<int64_t>>>>;

// A feature's value list for every row of the batch, keyed by feature id.
using FeatureRows =
    std::vector<std::pair<int64_t, std::vector<std::vector<int64_t>>>>;

// A feature's event lists for every row of the batch, keyed by feature id.
// Values are optional so ADD_MASK has something to mask; null rows are
// expressed through nestedFeatureRows' isNullAt instead.
using NestedFeatureRows = std::vector<std::pair<
    int64_t,
    std::vector<std::vector<std::vector<std::optional<int64_t>>>>>>;

class OpaqueEncoderTest : public ::testing::Test,
                          public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    // Poison fresh CPU allocations so a kernel that fails to write an
    // output position is caught here rather than reading a stale zero.
    test::installPoisoningAllocator();
    velox::memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() override {
    // Idempotent: safe to call once per test.
    encoder::registerOpaqueEncoder<OpaqueCustomPayload>();
    maxSinkBase() = 0;
    maxOuterSinkBase() = 0;
    maxInnerSinkBase() = 0;
  }

  // `meta`'s declared schema over `column` is what it emitted, `result`.
  static void expectDeclaredSchema(
      const encoder::ColumnMetadata& meta,
      const velox::VectorPtr& column,
      const TensorPtr& result) {
    auto schema = detail::resolveTensorSchema(meta, column->type());
    EXPECT_TRUE(schema->matches(*result))
        << "schema " << schema->toString() << " vs " << result->toString();
  }

  // The feature group counterpart of expectMatchesFeatureGroupRow: here the
  // feature group ROW's own children are OPAQUE payloads rather than
  // materialized event arrays. Each child is named for its feature and carries
  // that feature's events, so the feature group dispatch resolves it exactly as
  // it resolves an ARRAY child, and the payload is handed the single feature it
  // stands for. The reference is the same ROW encoded through the materialized
  // path.
  void expectMatchesFeatureGroupOpaqueChildren(
      const velox::RowVectorPtr& features,
      const std::vector<int64_t>& featureIds,
      int32_t inputOffset = 0,
      int32_t inputLength = -1) {
    auto featureGroupMeta = featureGroupEventMeta(featureIds);

    std::vector<std::string> names;
    std::vector<velox::VectorPtr> children;
    names.reserve(featureIds.size());
    children.reserve(featureIds.size());
    for (const auto featureId : featureIds) {
      names.push_back(std::to_string(featureId));
      children.push_back(opaqueColumn(features));
    }

    const auto length =
        inputLength < 0 ? features->size() - inputOffset : inputLength;
    auto expected = encode(features, &featureGroupMeta, inputOffset, length);
    auto opaqueChildren = makeRowVector(names, children);
    auto actual =
        encode(opaqueChildren, &featureGroupMeta, inputOffset, length);
    EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
    expectDeclaredSchema(featureGroupMeta, opaqueChildren, actual);
  }

  // FeatureGroupMetadata whose every element is a nested-jagged EVENT.
  encoder::ColumnMetadata featureGroupEventMeta(
      const std::vector<int64_t>& featureIds) {
    auto featureGroup = encoder::FeatureGroup();
    for (const auto featureId : featureIds) {
      featureGroup.addFeature(
          featureId,
          encoder::JaggedFeature()
              .valueEncoding(
                  encoder::JaggedFeature().valueEncoding(
                      encoder::DenseFeature().skipNulls()))
              .build());
    }
    return featureGroup.build();
  }

  // ROW<ARRAY<ARRAY<bigint>>, ...>, one child per feature named by feature id:
  // the nested-jagged counterpart of featureRows. Nullable at all three levels
  // so null rows, null events and ADD_MASK are all expressible.
  velox::RowVectorPtr nestedFeatureRows(
      const NestedFeatureRows& features,
      const std::function<bool(int32_t)>& isNullAt = nullptr) {
    std::vector<std::string> names;
    std::vector<velox::VectorPtr> children;
    names.reserve(features.size());
    children.reserve(features.size());
    for (const auto& [featureId, rows] : features) {
      std::vector<std::optional<
          std::vector<std::optional<std::vector<std::optional<int64_t>>>>>>
          nullable;
      nullable.reserve(rows.size());
      for (const auto& events : rows) {
        std::vector<std::optional<std::vector<std::optional<int64_t>>>> row;
        row.reserve(events.size());
        for (const auto& values : events) {
          row.emplace_back(values);
        }
        nullable.emplace_back(std::move(row));
      }
      names.push_back(std::to_string(featureId));
      children.push_back(makeNullableNestedArrayVector<int64_t>(nullable));
    }
    return makeRowVector(names, children, isNullAt);
  }

  // Nested-jagged values, DICT output. The reference is the feature group ROW
  // path: a materialized ROW of event lists is a feature group column, so it
  // needs FeatureGroupMetadata even though the expected output -- a DictTensor
  // of JaggedTensor(JaggedTensor(Dense)) -- is exactly what the opaque column
  // produces. `encodeJaggedEvent` cannot serve as the reference here: per
  // JaggedEncoder.h a ROW of nested arrays is COMBINED-only.
  //
  // Both metadatas are built from one description so the two sides cannot
  // drift.
  void expectMatchesFeatureGroupRow(
      const velox::RowVectorPtr& features,
      const std::vector<int64_t>& featureIds,
      bool addMask = false,
      int32_t inputOffset = 0,
      int32_t inputLength = -1) {
    const auto eventValueEncoding = [&] {
      return encoder::JaggedFeature().valueEncoding(
          addMask ? encoder::DenseFeature().addMask()
                  : encoder::DenseFeature().skipNulls());
    };
    auto featureGroup = encoder::FeatureGroup();
    for (const auto featureId : featureIds) {
      featureGroup.addFeature(
          featureId,
          encoder::JaggedFeature().valueEncoding(eventValueEncoding()).build());
    }
    auto featureGroupMeta = featureGroup.build();
    auto opaqueMeta = encoder::JaggedFeature()
                          .dictOutput()
                          .featureIds(featureIds)
                          .valueEncoding(eventValueEncoding())
                          .build();

    const auto length =
        inputLength < 0 ? features->size() - inputOffset : inputLength;
    auto expected = encode(features, &featureGroupMeta, inputOffset, length);
    auto column = opaqueColumn(features);
    auto actual = encode(column, &opaqueMeta, inputOffset, length);
    EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
    expectDeclaredSchema(opaqueMeta, column, actual);
  }

  // ROW<ARRAY<bigint>, ...> with one child per feature, named by feature id.
  // This single vector is both the payload's contents and the reference input,
  // so the two encode routes see byte-identical data rather than two
  // constructions of it. `isNullAt` marks rows that are null in both.
  velox::RowVectorPtr featureRows(
      const FeatureRows& features,
      const std::function<bool(int32_t)>& isNullAt = nullptr) {
    std::vector<std::string> names;
    std::vector<velox::VectorPtr> children;
    names.reserve(features.size());
    children.reserve(features.size());
    for (const auto& [featureId, rows] : features) {
      names.push_back(std::to_string(featureId));
      children.push_back(makeArrayVector<int64_t>(rows));
    }
    return makeRowVector(names, children, isNullAt);
  }

  // Same as featureRows, but the array elements are nullable, so an ADD_MASK
  // encoding has something to actually mask.
  velox::RowVectorPtr nullableFeatureRows(
      const std::vector<
          std::pair<int64_t, std::vector<std::vector<std::optional<int64_t>>>>>&
          features) {
    std::vector<std::string> names;
    std::vector<velox::VectorPtr> children;
    names.reserve(features.size());
    children.reserve(features.size());
    for (const auto& [featureId, rows] : features) {
      names.push_back(std::to_string(featureId));
      children.push_back(makeNullableArrayVector<int64_t>(rows));
    }
    return makeRowVector(names, children);
  }

  // ROW<MAP<bigint, real>, ...>, one child per feature named by feature id: the
  // WEIGHTED counterpart of featureRows. Keys are the values, map values the
  // weights. Encoding this ROW directly is the reference the opaque path is
  // compared against, exactly as in the unweighted case.
  velox::RowVectorPtr weightedFeatureRows(
      const std::vector<std::pair<
          int64_t,
          std::vector<std::vector<std::pair<int64_t, std::optional<float>>>>>>&
          features) {
    std::vector<std::string> names;
    std::vector<velox::VectorPtr> children;
    names.reserve(features.size());
    children.reserve(features.size());
    for (const auto& [featureId, rows] : features) {
      names.push_back(std::to_string(featureId));
      children.push_back(makeMapVector<int64_t, float>(rows));
    }
    return makeRowVector(names, children);
  }

  // One cell per row, each referencing the same `features` and naming its own
  // row, null exactly where the ROW is so both routes see the same nulls.
  velox::VectorPtr opaqueColumn(const velox::RowVectorPtr& features) {
    return makeFlatVector<std::shared_ptr<void>>(
        features->size(),
        [&](int32_t row) {
          return std::make_shared<OpaqueCustomPayload>(features, row);
        },
        [&](int32_t row) { return features->isNullAt(row); },
        velox::OPAQUE<OpaqueCustomPayload>());
  }

  // Requires the opaque path to produce exactly what encoding `features`
  // directly produces, for the same metadata and row window. The opaque encoder
  // hand-drives the sinks off those vectors while the ROW path runs the
  // framework's own kernels, so agreement is a real cross-check rather than a
  // restatement. A requested feature with no child in the ROW is the reference
  // for a feature the payload does not carry.
  void expectMatchesMaterializedRow(
      const velox::RowVectorPtr& features,
      const encoder::ColumnMetadata& meta,
      int32_t inputOffset = 0,
      int32_t inputLength = -1) {
    const auto length =
        inputLength < 0 ? features->size() - inputOffset : inputLength;
    auto expected = encode(features, &meta, inputOffset, length);
    auto column = opaqueColumn(features);
    auto actual = encode(column, &meta, inputOffset, length);
    EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
    expectDeclaredSchema(meta, column, actual);
  }

  // Runs `fn`, which must throw an a11 Error whose message holds `needle`.
  template <typename TFn>
  static void expectThrowsWith(TFn&& fn, std::string_view needle) {
    try {
      fn();
      ADD_FAILURE() << "expected an error holding: " << needle;
    } catch (const facebook::a11::Error& error) {
      EXPECT_NE(std::string(error.what()).find(needle), std::string::npos)
          << "message was: " << error.what();
    }
  }

  // A column of ScalarListPayload cells, null where `lists` is.
  template <typename T = int64_t>
  velox::VectorPtr scalarListColumn(const ScalarLists& lists) {
    return makeFlatVector<std::shared_ptr<void>>(
        static_cast<velox::vector_size_t>(lists.size()),
        [&](velox::vector_size_t row) -> std::shared_ptr<void> {
          auto payload = std::make_shared<ScalarListPayloadOf<T>>();
          for (const auto& value :
               lists[row].value_or(std::vector<std::optional<int64_t>>{})) {
            payload->values.push_back(
                value.has_value() ? std::optional<T>(static_cast<T>(*value))
                                  : std::nullopt);
          }
          return payload;
        },
        [&](velox::vector_size_t row) { return !lists[row].has_value(); },
        velox::OPAQUE<ScalarListPayloadOf<T>>());
  }

  // A two-row column of a payload whose encoder misbehaves on purpose; these
  // payloads carry no data, so the column only has to exist.
  template <typename TPayload>
  velox::VectorPtr misbehavingColumn() {
    return makeFlatVector<std::shared_ptr<void>>(
        2,
        [](int32_t) { return std::make_shared<TPayload>(); },
        nullptr,
        velox::OPAQUE<TPayload>());
  }

  const DictTensor<int64_t>* asDict(const TensorPtr& result) {
    return as<const DictTensor<int64_t>>(result.get());
  }

  at::Tensor lengthsOf(const DictTensor<int64_t>* dict, int64_t featureId) {
    return as<const JaggedTensor>(dict->get(featureId).get())
        ->offsets_to_lengths();
  }

  at::Tensor valuesOf(const DictTensor<int64_t>* dict, int64_t featureId) {
    const auto* jagged = as<const JaggedTensor>(dict->get(featureId).get());
    return as<const DenseTensor>(jagged->values().get())->tensor();
  }
};

// Golden anchor. Most positive cases below compare the opaque path against the
// materialized ROW path, which cannot catch a fault in code the two share
// (wrapEntries, the sinks, DictTensor). This one pins the exact tensors.
TEST_F(OpaqueEncoderTest, encodesSingleFeature) {
  auto column = opaqueColumn(featureRows({{100, {{1, 2}, {3}}}}));
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  auto result = encode(column, &meta);

  const auto* dict = asDict(result);
  ASSERT_EQ(dict->numKeys(), 1);
  EXPECT_TRUE(lengthsOf(dict, 100).equal(at::tensor({2, 1}, at::kLong)));
  EXPECT_TRUE(valuesOf(dict, 100).equal(at::tensor({1, 2, 3}, at::kLong)));
}

TEST_F(OpaqueEncoderTest, encodesMultipleFeatures) {
  // One opaque payload expands into several features. The ROW reference needs
  // one materialized child per feature to express the same data, which is the
  // cost the opaque path exists to avoid. Feature 300 is carried but empty in
  // every row -- a different case from a feature the payload does not carry at
  // all, which emitsEmptyForRequestedMissingFeature covers.
  expectMatchesMaterializedRow(
      featureRows(
          {{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}, {300, {{}, {}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100, 200, 300})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build());
}

TEST_F(OpaqueEncoderTest, handlesNullCells) {
  // A null opaque cell contributes no values for any feature, exactly as a null
  // row of the materialized ROW does.
  expectMatchesMaterializedRow(
      featureRows({{100, {{1, 2}, {}}}}, [](int32_t row) { return row == 1; }),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build());
}

// NullHandling has three values that differ in what reaches the output:
// ADD_MASK zeroes nulls and emits a mask, NO_MASK zeroes them without one, and
// SKIP drops them entirely -- which also shortens the row. Each is checked
// with nulls actually present, since null-free data cannot tell them apart.
TEST_F(OpaqueEncoderTest, encodesSkipNullHandlingWithNulls) {
  expectMatchesMaterializedRow(
      nullableFeatureRows(
          {{100, {{1, std::nullopt, 3}, {std::nullopt}, {4, 5}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build());
}

TEST_F(OpaqueEncoderTest, encodesNoMaskNullHandling) {
  expectMatchesMaterializedRow(
      nullableFeatureRows(
          {{100, {{1, std::nullopt, 3}, {std::nullopt}, {4, 5}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100})
          .valueEncoding(encoder::DenseFeature().noMask())
          .build());
}

TEST_F(OpaqueEncoderTest, rejectsUnrequestedMask) {
  // NO_MASK declares no mask, so producing one would hand a consumer a
  // DenseMaskedTensor where it expects a plain DenseTensor.
  encoder::registerOpaqueEncoder<UnwantedMaskPayload>();
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().noMask())
                  .build();

  EXPECT_THROW(
      encode(misbehavingColumn<UnwantedMaskPayload>(), &meta),
      facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, encodesNestedJaggedSkipNullHandling) {
  // The nested level drops nulls the same way, one level down.
  expectMatchesFeatureGroupRow(
      nestedFeatureRows(
          {{100, {{{1, std::nullopt}, {3}}, {{std::nullopt, 4}}}}}),
      {100});
}

TEST_F(OpaqueEncoderTest, encodesAddMaskNullHandling) {
  // ADD_MASK makes the values a DenseMaskedTensor, so the encoder has to drive
  // reserveMask() as well -- nothing else in this file exercises the mask path.
  // The nulls sit inside the arrays, so the mask carries real false entries
  // rather than being trivially all-true.
  expectMatchesMaterializedRow(
      nullableFeatureRows(
          {{100, {{1, std::nullopt, 3}, {std::nullopt}, {4, 5}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100})
          .valueEncoding(encoder::DenseFeature().addMask())
          .build());
}

TEST_F(OpaqueEncoderTest, encodesEmptyRowWindow) {
  // A zero-length window still has to produce a well-formed empty feature
  // rather than an unwritten sink.
  expectMatchesMaterializedRow(
      featureRows({{100, {{1, 2}, {3}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build(),
      /*inputOffset=*/1,
      /*inputLength=*/0);
}

TEST_F(OpaqueEncoderTest, encodesDictionaryEncodedColumn) {
  // Each cell names the payload row it stands for, so a reordered column still
  // addresses the right data. Nothing in the OPAQUE path forces an identity row
  // mapping, and an encoder that assumed one would read the wrong rows here.
  // The reference ROW is wrapped in the same indices, so the two agree only if
  // the opaque encoder honours the mapping.
  auto features = featureRows({{100, {{1, 2}, {3}, {4, 5}}}});
  auto indices = makeIndices({2, 0, 1});
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  auto expected = encode(
      velox::BaseVector::wrapInDictionary(nullptr, indices, 3, features),
      &meta);
  auto actual = encode(
      velox::BaseVector::wrapInDictionary(
          nullptr, indices, 3, opaqueColumn(features)),
      &meta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);

  // Guard against a vacuous comparison: the permutation has to change the
  // output, so an encoder that ignored the cell's row and indexed positionally
  // would produce the unwrapped result and fail the check above.
  EXPECT_FALSE(tensorEquals(expected, encode(features, &meta)));
}

TEST_F(OpaqueEncoderTest, encodesRowSubRange) {
  // The column is handed to the encoder unsliced, so it must address the
  // batch's row window (firstRow/numRows) rather than reading from row 0.
  expectMatchesMaterializedRow(
      featureRows({{100, {{1, 2}, {3}, {4, 5}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build(),
      /*inputOffset=*/1,
      /*inputLength=*/2);
}

TEST_F(OpaqueEncoderTest, projectsByFeatureIds) {
  // featureIds is the output position map the encoder writes into, so it
  // selects: 300 is carried by the payload but never requested, so it is never
  // produced. (DICT is keyed, so the order within featureIds is not observable
  // in the output the way it is for a feature-major KJT.)
  auto rows = featureRows(
      {{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}, {300, {{5}, {6}}}});
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({200, 100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  expectMatchesMaterializedRow(rows, meta);

  // The reference drops 300 for the same reason, so state the projection
  // explicitly rather than resting on the comparison alone.
  EXPECT_EQ(asDict(encode(opaqueColumn(rows), &meta))->get(300), nullptr);
}

TEST_F(OpaqueEncoderTest, emitsEmptyForRequestedMissingFeature) {
  // A requested feature the payload does not carry is an empty feature, like a
  // requested ROW child that is absent -- which is literally the reference
  // here, since the materialized ROW has no child named 999.
  expectMatchesMaterializedRow(
      featureRows({{100, {{1, 2}, {3}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100, 999})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build());
}

TEST_F(OpaqueEncoderTest, rejectsCombinedOutput) {
  // A KeyedJaggedTensor's values are a single feature-major buffer, so laying
  // it out needs every feature's total before the first value is written -- a
  // fused streaming encoder never has those totals, and producing the KJT
  // anyway would mean accumulating per feature and concatenating, a second
  // full pass over every value. Opaque columns emit DICT instead, and asking
  // for COMBINED fails rather than quietly costing that pass.
  auto column = opaqueColumn(featureRows({{100, {{1, 2}, {3}}}}));
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  EXPECT_THROW(encode(column, &meta), facebook::a11::ErrorNotImplemented);
}

TEST_F(OpaqueEncoderTest, encodesWeightedEncoding) {
  // A WEIGHTED encoding is the encoder's to drive: it reserves weights
  // alongside values and the sink assembles the DenseWeightedTensor. Checked
  // against the same ROW<MAP<K, V>> encoded through the ordinary weighted path.
  expectMatchesMaterializedRow(
      weightedFeatureRows(
          {{100, {{{1, 0.5f}, {2, 0.25f}}, {{3, 1.5f}}}},
           {200, {{{7, 2.0f}}, {{8, 0.125f}, {9, 4.0f}}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100, 200})
          .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
          .build());
}

TEST_F(OpaqueEncoderTest, rebatchesWeightedAcrossSlices) {
  // The weighted branch rebases its own offsets, separately from the
  // unweighted one, so it needs its own slice-crossing check: the second
  // slice must continue from the first's value count, not restart at 0.
  auto colMeta =
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100})
          .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
          .build();
  auto metadata = encoder::EncodingMetadata().addColumn("seq", colMeta).build();
  auto inputType = velox::ROW({"seq"}, {velox::OPAQUE<OpaqueCustomPayload>()});
  RebatchEncoder rebatcher(4, std::move(metadata), inputType);

  auto firstSlice =
      weightedFeatureRows({{100, {{{1, 0.5f}, {2, 0.25f}}, {{3, 1.5f}}}}});
  auto secondSlice =
      weightedFeatureRows({{100, {{{4, 2.0f}}, {{5, 0.75f}, {6, 4.0f}}}}});

  EXPECT_EQ(
      rebatcher.add(makeRowVector({"seq"}, {opaqueColumn(firstSlice)})), 0);
  EXPECT_EQ(
      rebatcher.add(makeRowVector({"seq"}, {opaqueColumn(secondSlice)})), 1);

  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());

  // The second slice rebased onto the first's 3 values, so the encoder really
  // streamed into the batch's buffers rather than restarting per slice.
  EXPECT_EQ(maxSinkBase(), 3);

  auto allRows = weightedFeatureRows(
      {{100,
        {{{1, 0.5f}, {2, 0.25f}},
         {{3, 1.5f}},
         {{4, 2.0f}},
         {{5, 0.75f}, {6, 4.0f}}}}});
  auto expected = encode(opaqueColumn(allRows), &colMeta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

// The encoder owns the value layout, so the framework can only check that what
// it produced matches what the metadata declared. These four cover every way
// the two can disagree; the fifth combination, weighted plus a mask, is
// rejected earlier by the NullHandling::SKIP constraint
// (rejectsWeightedEncodingWithMask).
TEST_F(OpaqueEncoderTest, rejectsWeightedEncodingWithoutWeights) {
  encoder::registerOpaqueEncoder<WeightlessPayload>();
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
                  .build();

  EXPECT_THROW(
      encode(misbehavingColumn<WeightlessPayload>(), &meta),
      facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsMaskedEncodingWithoutMask) {
  // Same payload, and the same disagreement one flag over: ADD_MASK asked for
  // a mask the encoder never wrote.
  encoder::registerOpaqueEncoder<WeightlessPayload>();
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().addMask())
                  .build();

  EXPECT_THROW(
      encode(misbehavingColumn<WeightlessPayload>(), &meta),
      facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsMismatchedWeightCount) {
  // Fewer weights than values: caught by DenseWeightedTensor, which requires
  // the two shapes to match.
  encoder::registerOpaqueEncoder<MismatchedWeightsPayload>();
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
                  .build();

  EXPECT_THROW(
      encode(misbehavingColumn<MismatchedWeightsPayload>(), &meta),
      facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsUnrequestedWeights) {
  // Weights the metadata never asked for would reach a consumer expecting a
  // plain DenseTensor.
  encoder::registerOpaqueEncoder<UnwantedWeightsPayload>();
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  EXPECT_THROW(
      encode(misbehavingColumn<UnwantedWeightsPayload>(), &meta),
      facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsWeightedEncodingWithMask) {
  // Only SKIP null handling is defined for key/weight pairs -- the same
  // constraint the ROW and MAP weighted paths carry.
  auto column = opaqueColumn(weightedFeatureRows({{100, {{{1, 0.5f}}}}}));
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().weighted().addMask())
                  .build();

  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, throwsOnEmptyFeatureIds) {
  // An opaque column's declared ids are its output; an explicitly empty
  // projection has nothing to encode.
  auto column = opaqueColumn(featureRows({{100, {{1, 2}, {3}}}}));
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, throwsWhenFeatureIdsAbsent) {
  // Unlike a ROW, whose children name the features, an opaque payload is
  // self-describing -- the declared ids are the only source of output order.
  auto column = opaqueColumn(featureRows({{100, {{1, 2}, {3}}}}));
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, throwsWhenNoEncoderRegistered) {
  auto column = velox::BaseVector::create<FlatVectorOpaque>(
      velox::OPAQUE<UnregisteredPayload>(), 1, pool());
  column->set(0, std::make_shared<UnregisteredPayload>());
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  // Schema resolution and encode() both name the missing encoder.
  expectThrowsWith(
      [&] { detail::resolveTensorSchema(meta, column->type()); },
      "no A11 opaque encoder registered");
  expectThrowsWith(
      [&] { encode(column, &meta); }, "no A11 opaque encoder registered");
}

TEST_F(OpaqueEncoderTest, bitmaskAsksOpaqueFeatureEncoder) {
  // A bitmask column routes its OPAQUE features to their encoder, which
  // declines the layout in its own words: when resolving the column's schema,
  // as RebatchEncoder does, and when encoding it. Flat and grouped bitmasks
  // alike.
  encoder::registerOpaqueEncoder<EventsOnlyPayload>();
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto features =
      makeRowVector({"0"}, {misbehavingColumn<EventsOnlyPayload>()});
  encoder::FeatureValueEncoding asked;
  asked.set_jagged(detail::bitmaskOpaqueFeatureEncoding());
  const auto message =
      "EventsOnlyPayload encodes only events, not " + a11::toString(asked);
  for (const auto& column : {features, makeRowVector({"group"}, {features})}) {
    SCOPED_TRACE(column->type()->toString());
    expectThrowsWith(
        [&] { detail::resolveTensorSchema(meta, column->type()); }, message);
    expectThrowsWith([&] { encode(column, &meta); }, message);
  }
}

TEST_F(OpaqueEncoderTest, bitmaskRejectsEncoderOfNonIntegerValues) {
  // An encoder that accepts the layout but declares values other than
  // integers cannot be a bitmask's feature, which the column says.
  encoder::registerOpaqueEncoder<BoolValuesPayload>();
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto column = makeRowVector(
      {"group"},
      {makeRowVector({"0"}, {misbehavingColumn<BoolValuesPayload>()})});
  const std::string message =
      "'s encoder declares Bool values for a presence bitmask's feature, which "
      "takes INTEGER or BIGINT values";
  expectThrowsWith(
      [&] { detail::resolveTensorSchema(meta, column->type()); }, message);
  expectThrowsWith([&] { encode(column, &meta); }, message);
}

TEST_F(OpaqueEncoderTest, encodesBitmaskOfOpaqueFeatures) {
  // OPAQUE features, whose encoder writes their values, pack as the same
  // features do as ARRAYs: alone or next to an ARRAY feature, of int64 or
  // int32 values, in a flat bitmask or a group. Zeros, negatives and null
  // elements are absent; null rows are empty.
  encoder::registerOpaqueEncoder<ScalarListPayload>();
  encoder::registerOpaqueEncoder<ScalarListPayloadOf<int32_t>>();
  const ScalarLists first = {{{1, 0, 2}}, {{-1}}, std::nullopt, {{}}};
  const ScalarLists second = {
      {{0, 5, std::nullopt}}, {{3}}, std::nullopt, {{}}};
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();
  auto arrays = makeRowVector(
      {"0", "1"},
      {makeNullableArrayVector<int64_t>(first),
       makeNullableArrayVector<int64_t>(second)});

  for (const auto& features :
       {makeRowVector(
            {"0", "1"},
            {makeNullableArrayVector<int64_t>(first),
             scalarListColumn(second)}),
        makeRowVector(
            {"0", "1"}, {scalarListColumn(first), scalarListColumn(second)}),
        makeRowVector(
            {"0", "1"},
            {makeNullableArrayVector<int64_t>(first),
             scalarListColumn<int32_t>(second)})}) {
    for (const bool grouped : {false, true}) {
      SCOPED_TRACE(
          features->type()->toString() + (grouped ? " grouped" : " flat"));
      auto expected =
          encode(grouped ? makeRowVector({"group"}, {arrays}) : arrays, &meta);
      auto column = grouped ? makeRowVector({"group"}, {features}) : features;
      auto actual = encode(column, &meta);
      EXPECT_TRUE(tensorEquals(expected, actual))
          << tensorDiff(expected, actual);
      expectDeclaredSchema(meta, column, actual);
    }
  }
}

TEST_F(OpaqueEncoderTest, rebatchesBitmaskOfOpaqueFeatures) {
  // Streamed four rows a batch over inputs of three, so slices start inside
  // an input and batches span inputs, OPAQUE features pack as the same
  // features do as ARRAYs: next to an ARRAY feature or alone, flat under null
  // column rows, or grouped under null group rows or a dictionary-wrapped
  // group under a null column row.
  encoder::registerOpaqueEncoder<ScalarListPayload>();
  const std::vector<ScalarLists> firsts = {
      {{{1, 0, 2}}, {{-1}}, std::nullopt},
      {{{}}, {{3, 3}}, {{0}}},
      {{{5}}, std::nullopt, {{1, 1, 1}}},
      {{{2}}, {{}}, {{0, 4}}}};
  const std::vector<ScalarLists> seconds = {
      {{{0, 5, std::nullopt}}, {{3}}, std::nullopt},
      {{{}}, {{std::nullopt, 1}}, {{2}}},
      {{{0}}, std::nullopt, {{1, 0, 1}}},
      {{{-2}}, {{}}, {{7, 0}}}};
  const auto meta = encoder::JaggedFeature()
                        .combinedOutput()
                        .lengths()
                        .valueEncoding(encoder::BitmaskFeature())
                        .build();

  // Each input's features: OPAQUE where asked, else ARRAYs.
  const auto features = [&](size_t input, bool firstOpaque, bool secondOpaque) {
    return makeRowVector(
        {"0", "1"},
        {firstOpaque ? scalarListColumn(firsts[input])
                     : makeNullableArrayVector<int64_t>(firsts[input]),
         secondOpaque ? scalarListColumn(seconds[input])
                      : makeNullableArrayVector<int64_t>(seconds[input])});
  };
  const auto nullAt = [](velox::vector_size_t nullRow) {
    return [nullRow](velox::vector_size_t row) { return row == nullRow; };
  };
  using Shape = std::function<velox::VectorPtr(velox::VectorPtr)>;
  const std::vector<std::pair<std::string, Shape>> shapes = {
      {"flat",
       [&](velox::VectorPtr row) {
         return makeRowVector(
             {"0", "1"},
             {row->as<velox::RowVector>()->childAt(0),
              row->as<velox::RowVector>()->childAt(1)},
             nullAt(2));
       }},
      {"grouped",
       [&](velox::VectorPtr row) {
         return makeRowVector(
             {"group"},
             {makeRowVector(
                 {"0", "1"},
                 {row->as<velox::RowVector>()->childAt(0),
                  row->as<velox::RowVector>()->childAt(1)},
                 nullAt(1))});
       }},
      {"dictionary group", [&](velox::VectorPtr row) {
         return makeRowVector(
             {"group"},
             {velox::BaseVector::wrapInDictionary(
                 nullptr, makeIndices({2, 1, 0}), 3, row)},
             nullAt(0));
       }}};

  // Every batch of a column of `shape` over the inputs' features.
  const auto rebatch = [&](const Shape& shape,
                           bool firstOpaque,
                           bool secondOpaque) {
    RebatchEncoder rebatcher(
        4,
        encoder::EncodingMetadata().addColumn("mask", meta).build(),
        velox::ROW(
            {"mask"}, {shape(features(0, firstOpaque, secondOpaque))->type()}));
    std::vector<TensorPtr> batches;
    for (size_t input = 0; input < firsts.size(); ++input) {
      const auto ready = rebatcher.add(makeRowVector(
          {"mask"}, {shape(features(input, firstOpaque, secondOpaque))}));
      for (int32_t i = 0; i < ready; ++i) {
        batches.push_back(rebatcher.takeNext()->tensors.at(0));
      }
    }
    return batches;
  };

  for (const auto& [name, shape] : shapes) {
    const auto expected = rebatch(shape, false, false);
    ASSERT_EQ(expected.size(), 3);
    for (const bool firstOpaque : {false, true}) {
      SCOPED_TRACE(name + (firstOpaque ? ", all OPAQUE" : ", next to ARRAY"));
      const auto actual = rebatch(shape, firstOpaque, true);
      ASSERT_EQ(actual.size(), expected.size());
      for (size_t b = 0; b < expected.size(); ++b) {
        EXPECT_TRUE(tensorEquals(expected[b], actual[b]))
            << "batch " << b << ": " << tensorDiff(expected[b], actual[b]);
      }
    }
  }
}

TEST_F(OpaqueEncoderTest, bitmaskOfMisalignedOpaqueFeatureThrows) {
  // An OPAQUE feature's element counts must match the group's, as an ARRAY
  // feature's must, whether it comes first or not.
  encoder::registerOpaqueEncoder<ScalarListPayload>();
  const ScalarLists two = {{{1, 2}}};
  const ScalarLists one = {{{3}}};
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(encoder::BitmaskFeature())
                  .build();

  for (const auto& column :
       {makeRowVector(
            {"0", "1"},
            {makeNullableArrayVector<int64_t>(two), scalarListColumn(one)}),
        makeRowVector(
            {"0", "1"},
            {scalarListColumn(two), makeNullableArrayVector<int64_t>(one)})}) {
    SCOPED_TRACE(column->type()->toString());
    expectThrowsWith(
        [&] { encode(column, &meta); },
        "bitmask encoding requires aligned feature lengths");
  }
}

TEST_F(OpaqueEncoderTest, sinkTakingOtherBoundariesThanDeclaredThrows) {
  // An encoder may read the boundary representation off the encoding or the
  // sink, so a sink taking lengths under an encoding declaring offsets is
  // rejected before the encoder runs.
  encoder::registerOpaqueEncoder<OpaqueCustomPayload>();
  const auto meta = encoder::JaggedFeature()
                        .valueEncoding(encoder::DenseFeature().skipNulls())
                        .build();
  detail::TensorSink sink(JaggedRepr::Lengths);
  JaggedFeatureSink* sinks[] = {&sink};
  const int64_t featureIds[] = {encoder::kNoFeatureId};

  expectThrowsWith(
      [&] {
        detail::emitOpaqueInto(
            *velox::OPAQUE<OpaqueCustomPayload>(),
            detail::SourceView<std::shared_ptr<void>>::allNull(),
            *meta.encoding()->jagged(),
            featureIds,
            {0, 1},
            sinks);
      },
      "does not take the Offsets boundaries its encoding declares");
}

TEST_F(OpaqueEncoderTest, encodesDictOutput) {
  // DICT is the shape opaque columns emit: one jagged tensor per feature,
  // flowing through the shared wrapEntries path.
  expectMatchesMaterializedRow(
      featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}}),
      encoder::JaggedFeature()
          .dictOutput()
          .featureIds({100, 200})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build());
}

TEST_F(OpaqueEncoderTest, encodesListOutput) {
  // LIST output flows through the shared, tensor-kind-agnostic wrapEntries
  // path.
  expectMatchesMaterializedRow(
      featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}}),
      encoder::JaggedFeature()
          .listOutput()
          .featureIds({100, 200})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build());
}

TEST_F(OpaqueEncoderTest, encodesSingleOutput) {
  // SINGLE output unwraps to the lone feature's JaggedTensor.
  expectMatchesMaterializedRow(
      featureRows({{100, {{1, 2}, {3}}}}),
      encoder::JaggedFeature()
          .singleOutput()
          .featureIds({100})
          .valueEncoding(encoder::DenseFeature().skipNulls())
          .build());
}

TEST_F(OpaqueEncoderTest, singleOutputThrowsOnMultipleFeatures) {
  // SINGLE requires exactly one feature; two must throw.
  auto column =
      opaqueColumn(featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}}));
  auto meta = encoder::JaggedFeature()
                  .singleOutput()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsNonJaggedLayout) {
  // Opaque columns are only handled under the jagged encoding (encodeJagged);
  // a dense column encoding routes to the dense encoder, which rejects the
  // OPAQUE input rather than silently mis-encoding it.
  auto column = opaqueColumn(featureRows({{100, {{1, 2}, {3}}}}));
  auto meta = encoder::DenseFeature().combinedOutput().build();
  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsDeduplicateFeatureIds) {
  // deduplicateFeatureIds is unsupported for opaque columns. featureIds must be
  // set, or this throws for that reason instead and never reaches the dedup
  // check -- which is how this test passed while the flat path silently
  // accepted dedup.
  auto column = opaqueColumn(featureRows({{100, {{1, 2}, {3}}}}));
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .deduplicateFeatureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsNestedJaggedDeduplicateFeatureIds) {
  auto column = opaqueColumn(nestedFeatureRows({{100, {{{1, 2}}}}}));
  auto metadata = encoder::JaggedFeature()
                      .dictOutput()
                      .featureIds({100})
                      .deduplicateFeatureIds({100})
                      .valueEncoding(
                          encoder::JaggedFeature().valueEncoding(
                              encoder::DenseFeature().skipNulls()))
                      .build();

  EXPECT_THROW(encode(column, &metadata), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsWrongReportedRowCount) {
  // The encoder owns the row window, so the framework checks the count it
  // reports: an encoder that mishandles firstRow/numRows fails loudly instead
  // of silently producing a short or overlong batch.
  encoder::registerOpaqueEncoder<WrongRowCountPayload>();
  auto column = makeFlatVector<std::shared_ptr<void>>(
      2,
      [](int32_t) -> std::shared_ptr<void> {
        return std::make_shared<WrongRowCountPayload>();
      },
      nullptr,
      velox::OPAQUE<WrongRowCountPayload>());
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsUndrivenNestedInnerSink) {
  // Without the guard in TensorSink::takeResult() this segfaults rather than
  // throwing: JaggedTensor's ctor reads values->shape() before validate() can
  // report the null.
  encoder::registerOpaqueEncoder<UndrivenInnerPayload>();
  auto column = makeFlatVector<std::shared_ptr<void>>(
      2,
      [](int32_t) -> std::shared_ptr<void> {
        return std::make_shared<UndrivenInnerPayload>();
      },
      nullptr,
      velox::OPAQUE<UndrivenInnerPayload>());
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

// --- Sink protocol violations ----------------------------------------------
//
// The framework cannot look inside a payload, so the write protocol is the only
// thing it can hold an encoder to. These are caught as the encoder writes,
// which is what makes the streaming path checkable at all -- there is no
// materialised tensor there to inspect afterwards.

// Each of these names a specific check, so each asserts the message rather
// than just that something threw -- three of these violations are caught by
// adjacent checks, and a bare EXPECT_THROW cannot tell them apart.
template <typename Fn>
void expectOpaqueRejection(Fn fn, std::string_view needle) {
  try {
    fn();
    ADD_FAILURE() << "expected a rejection containing: " << needle;
  } catch (const facebook::a11::Error& error) {
    EXPECT_NE(std::string(error.what()).find(needle), std::string::npos)
        << "message was: " << error.what();
  }
}

TEST_F(OpaqueEncoderTest, rejectsEmbeddingValues) {
  // Sinks take 1-D values, so an encoder cannot write [rows, D] embeddings at
  // any depth: before, a flat column emitted its values without their width.
  auto flat = opaqueColumn(featureRows({{100, {{1, 2}, {3, 4}}}}));
  auto flatMeta = encoder::JaggedFeature()
                      .dictOutput()
                      .featureIds({100})
                      .valueEncoding(encoder::DenseFeature().embedding())
                      .build();
  expectOpaqueRejection(
      [&] { encode(flat, &flatMeta); },
      "OPAQUE encoding does not support EMBEDDING values");

  auto nested =
      opaqueColumn(nestedFeatureRows({{100, {{{1, 2}, {3, 4}}, {{5, 6}}}}}));
  auto nestedMeta = encoder::JaggedFeature()
                        .dictOutput()
                        .featureIds({100})
                        .valueEncoding(
                            encoder::JaggedFeature().valueEncoding(
                                encoder::DenseFeature().embedding()))
                        .build();
  expectOpaqueRejection(
      [&] { encode(nested, &nestedMeta); },
      "OPAQUE encoding does not support EMBEDDING values");
}

TEST_F(OpaqueEncoderTest, rejectsDeclaredValueType) {
  // The payload's encoder writes values in whatever types it has, so a value
  // type declared on the leaf would be ignored. It is refused instead: an
  // OPAQUE column's by its EVENT encoding before the payload is read, and by
  // the schema the streaming paths resolve first.
  auto column = opaqueColumn(nestedFeatureRows({{100, {{{1}, {2}}, {{3}}}}}));
  const auto meta = encoder::JaggedFeature()
                        .listOutput()
                        .featureIds({100})
                        .valueEncoding(
                            encoder::JaggedFeature().valueEncoding(
                                encoder::DenseFeature().noMask().valueType(
                                    encoder::TensorDtype::FLOAT64)))
                        .build();

  expectOpaqueRejection(
      [&] { encode(column, &meta); }, "valueType=FLOAT64 is not supported on");
  auto metadata = encoder::EncodingMetadata().addColumn("seq", meta).build();
  auto inputType = velox::ROW({"seq"}, {velox::OPAQUE<OpaqueCustomPayload>()});
  expectOpaqueRejection(
      [&] { RebatchEncoder(2, metadata, inputType); }, "valueType=FLOAT64");
  TensorEncoder batchEncoder(
      std::make_shared<const encoder::TensorEncodingMetadata>(
          std::move(metadata)),
      inputType);
  expectOpaqueRejection(
      [&] { batchEncoder.add(makeRowVector({"seq"}, {column})); },
      "valueType=FLOAT64 is not supported on");

  // A feature group hands its OPAQUE child to the payload's encoder itself,
  // which refuses the declaration there.
  const auto group =
      encoder::FeatureGroup()
          .addFeature(
              100,
              encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::DenseFeature().skipNulls().valueType(
                          encoder::TensorDtype::FLOAT64))
                  .build())
          .build();
  auto groupRow = makeRowVector(
      {"100"}, {opaqueColumn(featureRows({{100, {{1, 2}, {3}}}}))});
  EXPECT_EQ(detail::tryResolveTensorSchema(group, groupRow->type()), nullptr);
  expectOpaqueRejection(
      [&] { encode(groupRow, &group); },
      "valueType=FLOAT64 is not supported on OPAQUE column type");
}

encoder::ColumnMetadata singleFeatureDictMeta() {
  return encoder::JaggedFeature()
      .dictOutput()
      .featureIds({0})
      .valueEncoding(encoder::DenseFeature().skipNulls())
      .build();
}

TEST_F(OpaqueEncoderTest, rejectsDecreasingOffsets) {
  // Offsets are starts, so they may repeat but never go backwards: a row
  // beginning before the previous one ended describes overlapping values.
  encoder::registerOpaqueEncoder<DecreasingOffsetsPayload>();
  auto meta = singleFeatureDictMeta();
  auto column = makeFlatVector<std::shared_ptr<void>>(
      3,
      [](int32_t) -> std::shared_ptr<void> {
        return std::make_shared<DecreasingOffsetsPayload>();
      },
      nullptr,
      velox::OPAQUE<DecreasingOffsetsPayload>());
  expectOpaqueRejection([&] { encode(column, &meta); }, "decreasing offsets");
}

TEST_F(OpaqueEncoderTest, rejectsValuesOfAnUndeclaredType) {
  // The declared types complete the column's output schema, so writing others
  // would emit something other than what the column declares.
  encoder::registerOpaqueEncoder<MistypedPayload>();
  auto meta = singleFeatureDictMeta();
  expectOpaqueRejection(
      [&] { encode(misbehavingColumn<MistypedPayload>(), &meta); },
      "reserved values of a type other than its declared one");
}

TEST_F(OpaqueEncoderTest, rejectsOffsetsThatIgnoreTheSinkBase) {
  // reserveOffsets() hands back the base this feature's rows start at, since a
  // rebatching sink is filling one shared buffer. An encoder that writes from
  // zero instead addresses another feature's region.
  encoder::registerOpaqueEncoder<OffsetsIgnoringBasePayload>();
  auto meta = singleFeatureDictMeta();
  auto column = makeFlatVector<std::shared_ptr<void>>(
      3,
      [](int32_t) -> std::shared_ptr<void> {
        return std::make_shared<OffsetsIgnoringBasePayload>();
      },
      nullptr,
      velox::OPAQUE<OffsetsIgnoringBasePayload>());
  expectOpaqueRejection([&] { encode(column, &meta); }, "did not start");
}

TEST_F(OpaqueEncoderTest, rejectsMisshapenFeature) {
  // An encoder that drives fewer rows than the batch trips the per-feature row
  // check in encodeJaggedOpaqueEntries -- on every output format, not just the
  // one that happened to materialize a fused tensor.
  encoder::registerOpaqueEncoder<MisshapenPayload>();
  auto column = makeFlatVector<std::shared_ptr<void>>(
      2,
      [](int32_t) -> std::shared_ptr<void> {
        return std::make_shared<MisshapenPayload>();
      },
      nullptr,
      velox::OPAQUE<MisshapenPayload>());
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({0})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

// Golden anchor for the nested shape. The cases below compare against the
// materialized ROW path, which cannot catch a fault in code both paths share.
TEST_F(OpaqueEncoderTest, encodesNestedJaggedWindow) {
  auto features = nestedFeatureRows(
      {{100, {{{1, 2}, {3}}, {}, {{4, 5}}}},
       {200, {{{7}}, {{8, 9}, {10}}, {}}}});
  auto metadata = encoder::JaggedFeature()
                      .dictOutput()
                      .featureIds({100, 200})
                      .valueEncoding(
                          encoder::JaggedFeature().valueEncoding(
                              encoder::DenseFeature().skipNulls()))
                      .build();

  auto result = encode(
      opaqueColumn(features),
      &metadata,
      /*inputOffset=*/1,
      /*inputLength=*/2);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_NE(dict, nullptr);

  const auto* outer200 = as<const JaggedTensor>(dict->get(200).get());
  const auto inner200 = as<const JaggedTensor>(outer200->values());
  EXPECT_TRUE(
      outer200->offsets_to_lengths().equal(at::tensor({2, 0}, at::kLong)));
  EXPECT_TRUE(
      inner200->offsets_to_lengths().equal(at::tensor({2, 1}, at::kLong)));
  EXPECT_TRUE(
      as<const DenseTensor>(inner200->values())
          ->tensor()
          .equal(at::tensor({8, 9, 10}, at::kLong)));
}

TEST_F(OpaqueEncoderTest, encodesNestedJaggedRowWindow) {
  // Same window as the golden anchor above, checked against the reference.
  expectMatchesFeatureGroupRow(
      nestedFeatureRows(
          {{100, {{{1, 2}, {3}}, {}, {{4, 5}}}},
           {200, {{{7}}, {{8, 9}, {10}}, {}}}}),
      {100, 200},
      /*addMask=*/false,
      /*inputOffset=*/1,
      /*inputLength=*/2);
}

TEST_F(OpaqueEncoderTest, encodesNestedJaggedSingle) {
  // SINGLE takes the event list directly, so the reference is the feature's
  // ARRAY<ARRAY<T>> child rather than the ROW wrapping it.
  auto features = nestedFeatureRows({{100, {{{1}, {2, 3}}, {}}}});
  auto meta = encoder::JaggedFeature()
                  .singleOutput()
                  .featureIds({100})
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().skipNulls()))
                  .build();

  auto expected = encode(features->childAt(0), &meta);
  auto actual = encode(opaqueColumn(features), &meta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, encodesNestedJaggedList) {
  // Golden: LIST has no materialized reference to compare against, since the
  // feature group path only emits DICT.
  auto features =
      nestedFeatureRows({{100, {{{1}, {2, 3}}, {}}}, {200, {{{7}}, {{8, 9}}}}});
  auto metadata = encoder::JaggedFeature()
                      .listOutput()
                      .featureIds({100, 200})
                      .valueEncoding(
                          encoder::JaggedFeature().valueEncoding(
                              encoder::DenseFeature().skipNulls()))
                      .build();

  auto result = encode(opaqueColumn(features), &metadata);
  const auto* list = as<const ListTensor>(result.get());
  ASSERT_NE(list, nullptr);
  ASSERT_EQ(list->size(), 2u);
  const auto* outer100 = as<const JaggedTensor>(list->at(0).get());
  EXPECT_TRUE(
      outer100->offsets_to_lengths().equal(at::tensor({2, 0}, at::kLong)));
  const auto* outer200 = as<const JaggedTensor>(list->at(1).get());
  EXPECT_TRUE(
      outer200->offsets_to_lengths().equal(at::tensor({1, 1}, at::kLong)));
}

TEST_F(OpaqueEncoderTest, encodesNestedJaggedAddMask) {
  // The nested counterpart of encodesAddMaskNullHandling: the mask lives on the
  // event values, two levels down, and only the encoder can fill it.
  expectMatchesFeatureGroupRow(
      nestedFeatureRows(
          {{100, {{{1, std::nullopt}, {3}}, {{std::nullopt, 4}}}}}),
      {100},
      /*addMask=*/true);
}

TEST_F(OpaqueEncoderTest, encodesNestedJaggedNullCells) {
  // A null cell contributes no events at all, distinct from a row whose event
  // list is present but empty (row 2).
  expectMatchesFeatureGroupRow(
      nestedFeatureRows(
          {{100, {{{1, 2}}, {{3}}, {}}}}, [](int32_t row) { return row == 1; }),
      {100});
}

TEST_F(OpaqueEncoderTest, encodesNestedJaggedEmptyRowWindow) {
  expectMatchesFeatureGroupRow(
      nestedFeatureRows({{100, {{{1, 2}}, {{3}}}}}),
      {100},
      /*addMask=*/false,
      /*inputOffset=*/1,
      /*inputLength=*/0);
}

TEST_F(OpaqueEncoderTest, encodesNestedJaggedMissingFeature) {
  // Golden, and a divergence worth recording: a requested feature the payload
  // does not carry comes out as an empty feature, whereas the materialized ROW
  // path rejects it outright ("featureId 999 not found in ROW children"). The
  // opaque contract is the more permissive of the two.
  auto features = nestedFeatureRows({{100, {{{1, 2}}, {{3}}}}});
  auto metadata = encoder::JaggedFeature()
                      .dictOutput()
                      .featureIds({100, 999})
                      .valueEncoding(
                          encoder::JaggedFeature().valueEncoding(
                              encoder::DenseFeature().skipNulls()))
                      .build();

  auto result = encode(opaqueColumn(features), &metadata);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_EQ(dict->numKeys(), 2);
  const auto* missing = as<const JaggedTensor>(dict->get(999).get());
  ASSERT_NE(missing, nullptr);
  EXPECT_TRUE(
      missing->offsets_to_lengths().equal(at::tensor({0, 0}, at::kLong)));
}

TEST_F(OpaqueEncoderTest, encodesWeightedMissingFeatureGroupElement) {
  auto featureGroupRow = makeRowVector(
      {"100"}, {opaqueColumn(nestedFeatureRows({{100, {{{1}}, {{2}}}}}))});
  auto featureGroup = encoder::FeatureGroup();
  featureGroup.addFeature(
      100,
      encoder::JaggedFeature()
          .valueEncoding(
              encoder::JaggedFeature().valueEncoding(
                  encoder::DenseFeature().skipNulls()))
          .build());
  featureGroup.addFeature(
      999,
      encoder::JaggedFeature()
          .valueEncoding(
              encoder::JaggedFeature().valueEncoding(
                  encoder::DenseFeature().weighted().skipNulls()))
          .build());

  auto metadata = featureGroup.build();
  auto result = encode(featureGroupRow, &metadata);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_NE(dict, nullptr);
  const auto* missing = as<const JaggedTensor>(dict->get(999).get());
  ASSERT_NE(missing, nullptr);
  EXPECT_TRUE(
      missing->offsets_to_lengths().equal(at::tensor({0, 0}, at::kLong)));
  const auto* inner = as<const JaggedTensor>(missing->values().get());
  ASSERT_NE(inner, nullptr);
  EXPECT_NE(try_as<const DenseWeightedTensor>(inner->values().get()), nullptr);
}

TEST_F(OpaqueEncoderTest, rejectsMisshapenNestedFeature) {
  // The outer level commits 2 nested rows per row while the inner supplies 1,
  // so the outer offsets run past the end of the inner tensor. The single-level
  // counterpart is rejectsMisshapenFeature.
  encoder::registerOpaqueEncoder<MisshapenNestedPayload>();
  auto column = makeFlatVector<std::shared_ptr<void>>(
      2,
      [](int32_t) { return std::make_shared<MisshapenNestedPayload>(); },
      nullptr,
      velox::OPAQUE<MisshapenNestedPayload>());
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100})
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().skipNulls()))
                  .build();

  EXPECT_THROW(encode(column, &meta), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsNestedJaggedCombined) {
  // Rejected by encodeJaggedEventCombined, so it is ErrorNotImplemented here
  // just as it is for the flat path (rejectsCombinedOutput).
  auto column = opaqueColumn(nestedFeatureRows({{100, {{{1, 2}}}}}));
  auto metadata = encoder::JaggedFeature()
                      .combinedOutput()
                      .featureIds({100})
                      .valueEncoding(
                          encoder::JaggedFeature().valueEncoding(
                              encoder::DenseFeature().skipNulls()))
                      .build();

  EXPECT_THROW(encode(column, &metadata), facebook::a11::ErrorNotImplemented);
}

TEST_F(OpaqueEncoderTest, encodesOpaqueFeatureGroupWithLengths) {
  auto featureGroupRow = makeRowVector(
      {"100"},
      {opaqueColumn(nestedFeatureRows({{100, {{{1, 2}, {3}}, {{4}}}}}))});
  auto metadata = encoder::FeatureGroup()
                      .addFeature(
                          100,
                          encoder::JaggedFeature()
                              .boundaryRepr(encoder::BoundaryRepr::LENGTHS)
                              .valueEncoding(
                                  encoder::JaggedFeature().valueEncoding(
                                      encoder::DenseFeature().skipNulls()))
                              .build())
                      .build();

  const auto result = encode(featureGroupRow, &metadata);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  ASSERT_NE(dict, nullptr);
  const auto* outer = as<const JaggedTensor>(dict->get(100).get());
  ASSERT_NE(outer, nullptr);
  const auto* inner = as<const JaggedTensor>(outer->values().get());
  ASSERT_NE(inner, nullptr);

  EXPECT_EQ(outer->repr(), JaggedRepr::Lengths);
  EXPECT_EQ(inner->repr(), JaggedRepr::Lengths);
  EXPECT_TRUE(outer->boundaries().equal(at::tensor({2, 1}, at::kLong)));
  EXPECT_TRUE(inner->boundaries().equal(at::tensor({2, 1, 1}, at::kLong)));
  EXPECT_TRUE(
      as<const DenseTensor>(inner->values().get())
          ->tensor()
          .equal(at::tensor({1, 2, 3, 4}, at::kLong)));
}

TEST_F(OpaqueEncoderTest, encodesSingleLevelOpaqueFeatureGroupElement) {
  auto materialized = featureRows({{100, {{1, 2}, {3}}}});
  auto featureGroupRow = makeRowVector({"100"}, {opaqueColumn(materialized)});
  auto jaggedMetadata = encoder::JaggedFeature()
                            .dictOutput()
                            .featureIds({100})
                            .valueEncoding(encoder::DenseFeature().skipNulls())
                            .build();
  auto metadata =
      encoder::FeatureGroup()
          .addFeature(
              100,
              encoder::JaggedFeature()
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build())
          .build();

  const auto expected = encode(materialized, &jaggedMetadata);
  const auto actual = encode(featureGroupRow, &metadata);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, EncodesDenseMaterializedFeatureAlongsideOpaqueChild) {
  auto nested = nestedFeatureRows({{100, {{{1}}}}});
  auto denseValues = makeMapVector<int32_t, float>({{{200, 2.0f}}});
  auto denseChild = makeArrayVector({0}, denseValues);
  auto featureGroupRow =
      makeRowVector({"100", "200"}, {opaqueColumn(nested), denseChild});
  auto metadata = encoder::FeatureGroup()
                      .addFeature(
                          100,
                          encoder::JaggedFeature()
                              .valueEncoding(
                                  encoder::JaggedFeature().valueEncoding(
                                      encoder::DenseFeature().skipNulls()))
                              .build())
                      .addFeature(
                          200,
                          encoder::JaggedFeature()
                              .featureIds({200})
                              .combinedOutput()
                              .valueEncoding(encoder::DenseFeature())
                              .build())
                      .build();

  const auto nestedChild = nested->type()->asRow().getChildIdx("100");
  const auto expected = encode(
      makeRowVector({"100", "200"}, {nested->childAt(nestedChild), denseChild}),
      &metadata);
  const auto actual = encode(featureGroupRow, &metadata);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, rejectsWeightedMaterializedFeatureGroupElement) {
  auto materialized = nestedFeatureRows({{100, {{{1}}}}});
  auto metadata =
      encoder::FeatureGroup()
          .addFeature(
              100,
              encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().weighted().skipNulls()))
                  .build())
          .build();

  EXPECT_THROW(
      encode(materialized, &metadata), facebook::a11::ErrorNotImplemented);
}

TEST_F(OpaqueEncoderTest, DuplicateFeatureNamesUseLastChild) {
  auto featureGroupRow = makeRowVector(
      {"100", "100"},
      {opaqueColumn(nestedFeatureRows({{100, {{{1}}}}})),
       opaqueColumn(nestedFeatureRows({{100, {{{2}}}}}))});
  auto metadata = encoder::FeatureGroup()
                      .addFeature(
                          100,
                          encoder::JaggedFeature()
                              .valueEncoding(
                                  encoder::JaggedFeature().valueEncoding(
                                      encoder::DenseFeature().skipNulls()))
                              .build())
                      .build();

  const auto result = encode(featureGroupRow, &metadata);
  const auto* dict = as<const DictTensor<int64_t>>(result.get());
  const auto* outer = as<const JaggedTensor>(dict->get(100).get());
  const auto* inner = as<const JaggedTensor>(outer->values().get());
  EXPECT_TRUE(
      as<const DenseTensor>(inner->values().get())
          ->tensor()
          .equal(at::tensor({2}, at::kLong)));
}

TEST_F(OpaqueEncoderTest, RejectsNonnumericOpaqueChild) {
  auto featureGroupRow = makeRowVector(
      {"100", "opaque_metadata"},
      {opaqueColumn(nestedFeatureRows({{100, {{{1}}}}})),
       opaqueColumn(nestedFeatureRows({{200, {{{2}}}}}))});
  auto metadata = encoder::FeatureGroup()
                      .addFeature(
                          100,
                          encoder::JaggedFeature()
                              .valueEncoding(
                                  encoder::JaggedFeature().valueEncoding(
                                      encoder::DenseFeature().skipNulls()))
                              .build())
                      .build();

  EXPECT_THROW(encode(featureGroupRow, &metadata), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, RejectsDeduplicationForOpaqueFeatureGroupChild) {
  auto featureGroupRow = makeRowVector(
      {"100"}, {opaqueColumn(nestedFeatureRows({{100, {{{1}}}}}))});
  auto metadata = encoder::FeatureGroup()
                      .addFeature(
                          100,
                          encoder::JaggedFeature()
                              .deduplicateFeatureIds({100})
                              .valueEncoding(
                                  encoder::JaggedFeature().valueEncoding(
                                      encoder::DenseFeature().skipNulls()))
                              .build())
                      .build();

  EXPECT_THROW(encode(featureGroupRow, &metadata), facebook::a11::Error);
}

TEST_F(
    OpaqueEncoderTest,
    rejectsDeduplicationForOpaqueChildAfterFlatFeatureGroupElement) {
  // A flat element ahead of the OPAQUE one: encode() and the rebatcher both
  // reject the OPAQUE child's deduplicateFeatureIds.
  auto featureGroupRow = makeRowVector(
      {"50", "100"},
      {makeArrayVector<int64_t>({{1, 2}}),
       opaqueColumn(nestedFeatureRows({{100, {{{1}}}}}))});
  auto metadata =
      encoder::FeatureGroup()
          .addFeature(
              50,
              encoder::JaggedFeature()
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build())
          .addFeature(
              100,
              encoder::JaggedFeature()
                  .deduplicateFeatureIds({100})
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().skipNulls()))
                  .build())
          .build();
  EXPECT_THROW(encode(featureGroupRow, &metadata), facebook::a11::Error);

  auto columns = encoder::EncodingMetadata().addColumn("seq", metadata).build();
  EXPECT_THROW(
      {
        RebatchEncoder rebatcher(
            4,
            std::move(columns),
            velox::ROW({"seq"}, {featureGroupRow->type()}));
        rebatcher.add(makeRowVector({"seq"}, {featureGroupRow}));
      },
      facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rejectsNonArrayNamedChildInOpaqueFeatureGroupRow) {
  auto featureGroupRow = makeRowVector(
      {"100", "200"},
      {opaqueColumn(nestedFeatureRows({{100, {{{1, 2}}}}})),
       makeFlatVector<int64_t>({3})});
  auto metadata = encoder::FeatureGroup()
                      .addFeature(
                          100,
                          encoder::JaggedFeature()
                              .valueEncoding(
                                  encoder::JaggedFeature().valueEncoding(
                                      encoder::DenseFeature().skipNulls()))
                              .build())
                      .addFeature(
                          200,
                          encoder::JaggedFeature()
                              .valueEncoding(
                                  encoder::JaggedFeature().valueEncoding(
                                      encoder::DenseFeature().skipNulls()))
                              .build())
                      .build();

  EXPECT_THROW(encode(featureGroupRow, &metadata), facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rebatchesAcrossSlices) {
  // OPAQUE is a peer input type, so the rebatcher streams it through
  // encodeJaggedInto() like any other: two 2-row slices flatten straight into
  // one 4-row batch.
  auto colMeta = encoder::JaggedFeature()
                     .dictOutput()
                     .featureIds({100})
                     .valueEncoding(encoder::DenseFeature().skipNulls())
                     .build();
  auto metadata = encoder::EncodingMetadata().addColumn("seq", colMeta).build();
  auto inputType = velox::ROW({"seq"}, {velox::OPAQUE<OpaqueCustomPayload>()});
  RebatchEncoder rebatcher(4, std::move(metadata), inputType);

  auto firstSlice = featureRows({{100, {{1, 2}, {3}}}});
  auto secondSlice = featureRows({{100, {{4, 5, 6}, {7}}}});

  EXPECT_EQ(
      rebatcher.add(makeRowVector({"seq"}, {opaqueColumn(firstSlice)})), 0);
  EXPECT_EQ(
      rebatcher.add(makeRowVector({"seq"}, {opaqueColumn(secondSlice)})), 1);

  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->tensors.size(), 1u);

  const auto* dict = as<const DictTensor<int64_t>>(batch->tensors[0].get());
  ASSERT_NE(dict, nullptr);
  const auto* jagged = as<const JaggedTensor>(dict->get(100).get());
  ASSERT_NE(jagged, nullptr);
  EXPECT_EQ(jagged->batchSize(), 4);
  // Both slices' values land in one buffer, with offsets rebased across them.
  // This column stays on offsets: streaming drives the registered opaque
  // encoder, which writes offsets and has no lengths contract.
  EXPECT_TRUE(jagged->offsets().equal(at::tensor({0, 2, 3, 6}, at::kLong)));
  EXPECT_TRUE(
      as<const DenseTensor>(jagged->values())
          ->tensor()
          .equal(at::tensor({1, 2, 3, 4, 5, 6, 7}, at::kLong)));
  // The second slice rebased onto the first's 3 values, so the encoder really
  // streamed into the batch's buffers rather than falling back to per-slice
  // encode() + cat (which would rebase every slice at 0).
  EXPECT_EQ(maxSinkBase(), 3);

  // Streaming must agree with the allocating path over the concatenation of
  // both slices -- the invariant the rebatcher tests use throughout.
  auto allRows = featureRows({{100, {{1, 2}, {3}, {4, 5, 6}, {7}}}});
  auto expected = encode(opaqueColumn(allRows), &colMeta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(OpaqueEncoderTest, rebatchesDictionaryWrappedColumnAcrossOneInput) {
  // One dictionary-wrapped input cut into three batches: the first slice
  // classifies the column, and the other two stream through the payloads'
  // view built once for the input, which must address each slice's rows
  // through the dictionary.
  auto colMeta = encoder::JaggedFeature()
                     .dictOutput()
                     .featureIds({100})
                     .valueEncoding(encoder::DenseFeature().skipNulls())
                     .build();
  auto metadata = encoder::EncodingMetadata().addColumn("seq", colMeta).build();
  auto inputType = velox::ROW({"seq"}, {velox::OPAQUE<OpaqueCustomPayload>()});
  RebatchEncoder rebatcher(2, std::move(metadata), inputType);

  // Six rows, read in reverse.
  auto features = featureRows({{100, {{1}, {2, 3}, {4}, {5, 6}, {7}, {8, 9}}}});
  auto column = velox::BaseVector::wrapInDictionary(
      nullptr, makeIndices({5, 4, 3, 2, 1, 0}), 6, opaqueColumn(features));
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {column})), 3);

  // Each batch matches encode() of its two rows.
  for (velox::vector_size_t offset = 0; offset < 6; offset += 2) {
    auto batch = rebatcher.takeNext();
    ASSERT_TRUE(batch.has_value());
    auto expected = encode(column, &colMeta, offset, 2);
    EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
        << "rows " << offset << ": "
        << tensorDiff(expected, (*batch).tensors[0]);
  }
}

TEST_F(OpaqueEncoderTest, rebatchesNestedJaggedValuesAcrossSlices) {
  auto metadata = encoder::EncodingMetadata()
                      .addColumn(
                          "seq",
                          encoder::JaggedFeature()
                              .dictOutput()
                              .featureIds({100})
                              .valueEncoding(
                                  encoder::JaggedFeature().valueEncoding(
                                      encoder::DenseFeature().skipNulls()))
                              .build())
                      .build();
  auto inputType = velox::ROW({"seq"}, {velox::OPAQUE<OpaqueCustomPayload>()});
  RebatchEncoder rebatcher(4, std::move(metadata), inputType);

  EXPECT_EQ(
      rebatcher.add(makeRowVector(
          {"seq"},
          {opaqueColumn(
              nestedFeatureRows({{100, {{{1, 2}}, {{3}, {4, 5}}}}}))})),
      0);
  EXPECT_EQ(
      rebatcher.add(makeRowVector(
          {"seq"}, {opaqueColumn(nestedFeatureRows({{100, {{{6}}, {}}}}))})),
      1);

  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict = as<const DictTensor<int64_t>>((*batch).tensors[0].get());
  const auto* outer = as<const JaggedTensor>(dict->get(100).get());
  const auto inner = as<const JaggedTensor>(outer->values());
  EXPECT_TRUE(
      outer->offsets_to_lengths().equal(at::tensor({1, 2, 1, 0}, at::kLong)));
  EXPECT_TRUE(
      inner->offsets_to_lengths().equal(at::tensor({2, 1, 2, 1}, at::kLong)));
  EXPECT_TRUE(
      as<const DenseTensor>(inner->values())
          ->tensor()
          .equal(at::tensor({1, 2, 3, 4, 5, 6}, at::kLong)));
  EXPECT_EQ(maxOuterSinkBase(), 3);
  EXPECT_EQ(maxInnerSinkBase(), 5);
}

// --- ROW children carrying one feature each as an OPAQUE payload -----------
//
// The DAG delivers ROW<OPAQUE, ...> where every OPAQUE child holds a single
// feature and is named after it, exactly as an ARRAY child is. Each case
// compares against the same data as a plain ROW, so an OPAQUE child has to
// produce what materializing that feature would.

// --- feature group ROW children carried as OPAQUE payloads ---

TEST_F(OpaqueEncoderTest, streamsFeatureGroupRowOpaqueChildAcrossSlices) {
  // The streaming counterpart: the rebatcher writes both slices into one set
  // of buffers, so the payload's second drive must rebase onto the first's
  // running counts rather than restarting. A non-zero base is what proves the
  // feature group path streamed instead of falling back to encode().
  auto colMeta = featureGroupEventMeta({100});
  auto metadata = encoder::EncodingMetadata().addColumn("seq", colMeta).build();
  auto inputType = velox::ROW(
      {"seq"}, {velox::ROW({"100"}, {velox::OPAQUE<OpaqueCustomPayload>()})});
  RebatchEncoder rebatcher(4, std::move(metadata), inputType);

  auto firstSlice = nestedFeatureRows({{100, {{{1, 2}}, {{3}, {4, 5}}}}});
  auto secondSlice = nestedFeatureRows({{100, {{{6}}, {}}}});

  EXPECT_EQ(
      rebatcher.add(makeRowVector(
          {"seq"}, {makeRowVector({"100"}, {opaqueColumn(firstSlice)})})),
      0);
  EXPECT_EQ(
      rebatcher.add(makeRowVector(
          {"seq"}, {makeRowVector({"100"}, {opaqueColumn(secondSlice)})})),
      1);

  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  EXPECT_EQ(maxOuterSinkBase(), 3);
  EXPECT_EQ(maxInnerSinkBase(), 5);

  auto allRows =
      nestedFeatureRows({{100, {{{1, 2}}, {{3}, {4, 5}}, {{6}}, {}}}});
  auto expected = encode(allRows, &colMeta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(OpaqueEncoderTest, streamsFeatureGroupRowMixingOpaqueAndArrayChildren) {
  // Both emit routes into one batch: the framework streams the ARRAY child
  // while the payload streams the OPAQUE one, each rebasing onto its own
  // feature's running counts.
  auto colMeta = featureGroupEventMeta({100, 200});
  auto metadata = encoder::EncodingMetadata().addColumn("seq", colMeta).build();
  auto inputType = velox::ROW(
      {"seq"},
      {velox::ROW(
          {"100", "200"},
          {velox::OPAQUE<OpaqueCustomPayload>(),
           velox::ARRAY(velox::ARRAY(velox::BIGINT()))})});
  RebatchEncoder rebatcher(4, std::move(metadata), inputType);

  const auto slice = [&](const NestedFeatureRows& rows) {
    auto features = nestedFeatureRows(rows);
    const auto arrayIdx = features->type()->asRow().getChildIdx("200");
    return makeRowVector(
        {"seq"},
        {makeRowVector(
            {"100", "200"},
            {opaqueColumn(features), features->childAt(arrayIdx)})});
  };

  EXPECT_EQ(
      rebatcher.add(slice({{100, {{{1, 2}}, {{3}}}}, {200, {{{7}}, {{8}}}}})),
      0);
  EXPECT_EQ(
      rebatcher.add(slice({{100, {{{4}}, {{5, 6}}}}, {200, {{{9}}, {{10}}}}})),
      1);

  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  // Without these the case passes on the encode() fallback too, since that
  // produces the same tensor -- only a non-zero base shows it streamed.
  EXPECT_EQ(maxOuterSinkBase(), 2);
  EXPECT_EQ(maxInnerSinkBase(), 3);

  auto allRows = nestedFeatureRows(
      {{100, {{{1, 2}}, {{3}}, {{4}}, {{5, 6}}}},
       {200, {{{7}}, {{8}}, {{9}}, {{10}}}}});
  auto expected = encode(allRows, &colMeta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

// A WEIGHTED inner encoding is A11_NYI on the materialized feature group path
// (encodeFeatureGroupJaggedInner), but an OPAQUE child never reaches that code:
// the payload owns the layout, so WEIGHTED is simply its to honour. The two
// paths deliberately differ, and this pins the OPAQUE side -- the element's
// encoding is enforced, by the validator rather than by a dispatch refusal.
TEST_F(
    OpaqueEncoderTest,
    featureGroupOpaqueChildHoldsAWeightedElementToItsWeights) {
  auto featureGroup = encoder::FeatureGroup();
  featureGroup.addFeature(
      100,
      encoder::JaggedFeature()
          .valueEncoding(
              encoder::JaggedFeature().valueEncoding(
                  encoder::DenseFeature().weighted().skipNulls()))
          .build());
  auto colMeta = featureGroup.build();

  auto features = nestedFeatureRows({{100, {{{1, 2}}, {{3}}}}});
  auto column = makeRowVector({"100"}, {opaqueColumn(features)});

  // The example payload writes no weights, so it is held to the encoding
  // rather than the encoding being refused.
  expectOpaqueRejection(
      [&] { encode(column, &colMeta); },
      "opaque encoder did not write matching weights for feature 100");
}

TEST_F(OpaqueEncoderTest, encodesFeatureGroupRowWithOpaqueChildren) {
  // The shape the DAG emits for EVENT features: a feature group ROW whose
  // children are OPAQUE. The payload owns both jagged levels, so unlike the
  // ARRAY case the framework builds no outer offsets of its own.
  expectMatchesFeatureGroupOpaqueChildren(
      nestedFeatureRows(
          {{100, {{{1, 2}, {3}}, {{4}}}}, {200, {{{7}}, {{8, 9}, {10}}}}}),
      {100, 200});
}

TEST_F(OpaqueEncoderTest, encodesFeatureGroupRowMixingOpaqueAndArrayChildren) {
  // One feature still materialized, one carried as a payload, in the same
  // feature group column -- the framework encodes the first and the payload the
  // second, into the same output.
  auto features = nestedFeatureRows(
      {{100, {{{1, 2}, {3}}, {{4}}}}, {200, {{{7}}, {{8, 9}, {10}}}}});
  auto featureGroupMeta = featureGroupEventMeta({100, 200});
  auto expected = encode(features, &featureGroupMeta);

  const auto arrayIdx = features->type()->asRow().getChildIdx("200");
  auto mixed = makeRowVector(
      {"100", "200"}, {opaqueColumn(features), features->childAt(arrayIdx)});

  auto actual = encode(mixed, &featureGroupMeta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, encodesFeatureGroupRowOpaqueChildRowWindow) {
  // The payload addresses rows positionally, so a window that does not start
  // at zero is where an off-by-one in the composed view would show.
  expectMatchesFeatureGroupOpaqueChildren(
      nestedFeatureRows({{100, {{{1, 2}, {3}}, {{4}}, {{5, 6}}}}}),
      {100},
      /*inputOffset=*/1,
      /*inputLength=*/2);
}

TEST_F(OpaqueEncoderTest, encodesFeatureGroupRowOpaqueChildEmptyWindow) {
  expectMatchesFeatureGroupOpaqueChildren(
      nestedFeatureRows({{100, {{{1, 2}, {3}}, {{4}}}}}),
      {100},
      /*inputOffset=*/1,
      /*inputLength=*/0);
}

TEST_F(OpaqueEncoderTest, featureGroupOpaqueChildHonoursDictionaryEncodedRows) {
  // The ROW's mapping is composed into the stream the payload reads, so a
  // reordered parent must reach the right payload rows. The reference ROW is
  // wrapped in the same indices, so the two agree only if that composition is
  // right -- an encoder assuming an identity mapping reads the wrong rows.
  auto features = nestedFeatureRows({{100, {{{1, 2}, {3}}, {{4}}, {{5, 6}}}}});
  auto featureGroupMeta = featureGroupEventMeta({100});
  auto indices = makeIndices({2, 0, 1});

  auto expected = encode(
      velox::BaseVector::wrapInDictionary(nullptr, indices, 3, features),
      &featureGroupMeta);
  auto actual = encode(
      velox::BaseVector::wrapInDictionary(
          nullptr,
          indices,
          3,
          makeRowVector({"100"}, {opaqueColumn(features)})),
      &featureGroupMeta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, featureGroupOpaqueChildHonoursNullParentRows) {
  // A null feature group row reads as null through the composed view, so the
  // payload sees no events for it without knowing a parent exists.
  auto features = nestedFeatureRows(
      {{100, {{{1, 2}, {3}}, {{4}}, {{5, 6}}}}},
      [](int32_t row) { return row == 1; });
  auto featureGroupMeta = featureGroupEventMeta({100});

  auto expected = encode(features, &featureGroupMeta);
  auto actual = encode(
      makeRowVector(
          {"100"},
          {opaqueColumn(features)},
          [](int32_t row) { return row == 1; }),
      &featureGroupMeta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, encodesOpaqueRowChildAlongsideArrayChildren) {
  auto features = featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}});
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  auto expected = encode(features, &meta);

  // 200 stays an array; 100 becomes an OPAQUE child of the same name, reading
  // out of the very same vectors so nothing can drift between the two sides.
  const auto arrayIdx = features->type()->asRow().getChildIdx("200");
  auto mixed = makeRowVector(
      {"100", "200"}, {opaqueColumn(features), features->childAt(arrayIdx)});

  auto actual = encode(mixed, &meta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(
    OpaqueEncoderTest,
    streamsOpaqueRowChildAlongsideArrayChildrenAcrossSlices) {
  // The rebatcher streams the ARRAY child and hands the OPAQUE child to its
  // payload, whose second drive must rebase onto the first's values.
  auto colMeta = encoder::JaggedFeature()
                     .dictOutput()
                     .featureIds({100, 200})
                     .valueEncoding(encoder::DenseFeature().skipNulls())
                     .build();
  auto metadata = encoder::EncodingMetadata().addColumn("seq", colMeta).build();
  auto inputType = velox::ROW(
      {"seq"},
      {velox::ROW(
          {"100", "200"},
          {velox::OPAQUE<OpaqueCustomPayload>(),
           velox::ARRAY(velox::BIGINT())})});
  RebatchEncoder rebatcher(4, std::move(metadata), inputType);

  const auto slice = [&](const FeatureRows& rows) {
    auto features = featureRows(rows);
    const auto arrayIdx = features->type()->asRow().getChildIdx("200");
    return makeRowVector(
        {"seq"},
        {makeRowVector(
            {"100", "200"},
            {opaqueColumn(features), features->childAt(arrayIdx)})});
  };
  EXPECT_EQ(
      rebatcher.add(slice({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}})), 0);
  EXPECT_EQ(rebatcher.add(slice({{100, {{4}, {5, 6}}}, {200, {{10}, {}}}})), 1);

  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  // Only a streamed second drive rebases above zero.
  EXPECT_EQ(maxSinkBase(), 3);

  auto expected = encode(
      featureRows(
          {{100, {{1, 2}, {3}, {4}, {5, 6}}}, {200, {{7}, {8, 9}, {10}, {}}}}),
      &colMeta);
  EXPECT_TRUE(tensorEquals(expected, (*batch).tensors[0]))
      << tensorDiff(expected, (*batch).tensors[0]);
}

TEST_F(OpaqueEncoderTest, encodesEveryRowChildAsOpaque) {
  // Every child OPAQUE, which is the shape the DAG actually emits. This is
  // also the case with no ARRAY child at all, which the empty-tensor
  // prototype used to demand.
  auto features = featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}});
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  auto expected = encode(features, &meta);

  auto allOpaque = makeRowVector(
      {"100", "200"}, {opaqueColumn(features), opaqueColumn(features)});

  auto actual = encode(allOpaque, &meta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, encodesOpaqueRowChildForWeightedFeatures) {
  // The FLAT_WEIGHTED variant: MAP children rather than ARRAY, so it covers
  // an OPAQUE child of a weighted binding, which reads it as a payload, not as
  // arrays of keys and weights.
  auto features = weightedFeatureRows(
      {{100, {{{1, 0.5f}, {2, 0.25f}}, {{3, 0.75f}}}},
       {200, {{{7, 1.5f}}, {{8, 2.5f}, {9, 3.5f}}}}});
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().weighted().skipNulls())
                  .build();
  auto expected = encode(features, &meta);

  const auto mapIdx = features->type()->asRow().getChildIdx("200");
  auto mixed = makeRowVector(
      {"100", "200"}, {opaqueColumn(features), features->childAt(mapIdx)});

  auto actual = encode(mixed, &meta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, opaqueRowChildRejectsCombinedOutput) {
  // COMBINED fuses by reading the children's own vectors, which an OPAQUE
  // child cannot offer. Not implemented rather than invalid.
  auto features = featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}});
  const auto arrayIdx = features->type()->asRow().getChildIdx("200");
  auto mixed = makeRowVector(
      {"100", "200"}, {opaqueColumn(features), features->childAt(arrayIdx)});
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  EXPECT_THROW(encode(mixed, &meta), facebook::a11::ErrorNotImplemented);
}

TEST_F(OpaqueEncoderTest, opaqueRowChildStreamsKeyedJagged) {
  // The rebatcher streams a COMBINED column with an OPAQUE child per key, as
  // it does ARRAY children, though encode() rejects it: a 2-row slice
  // streams, the next completes the 4-row batch straight into the
  // KeyedJaggedTensor, and its last row starts the flushed batch.
  auto meta = encoder::JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  auto metadata = encoder::EncodingMetadata().addColumn("seq", meta).build();
  auto inputType = velox::ROW(
      {"seq"},
      {velox::ROW(
          {"100", "200"},
          {velox::OPAQUE<OpaqueCustomPayload>(),
           velox::ARRAY(velox::BIGINT())})});
  RebatchEncoder rebatcher(4, std::move(metadata), inputType);

  // Each slice's feature 100 as an OPAQUE child, and its feature 200 as an
  // ARRAY child.
  const auto slice = [&](const velox::RowVectorPtr& features) {
    const auto arrayIdx = features->type()->asRow().getChildIdx("200");
    return makeRowVector(
        {"seq"},
        {makeRowVector(
            {"100", "200"},
            {opaqueColumn(features), features->childAt(arrayIdx)})});
  };
  EXPECT_EQ(
      rebatcher.add(
          slice(featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {}}}}))),
      0);
  EXPECT_EQ(
      rebatcher.add(slice(featureRows(
          {{100, {{4}, {}, {5, 6}}}, {200, {{8, 9}, {10}, {11}}}}))),
      1);

  // Each batch matches encode() over the same rows with ARRAY children only.
  const auto expectBatch = [&](std::optional<EncodedBatch> batch,
                               const velox::RowVectorPtr& features) {
    ASSERT_TRUE(batch.has_value());
    ASSERT_EQ(batch->tensors.size(), 1u);
    auto expected = encode(features, &meta);
    EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
        << tensorDiff(expected, batch->tensors[0]);
  };
  expectBatch(
      rebatcher.takeNext(),
      featureRows(
          {{100, {{1, 2}, {3}, {4}, {}}}, {200, {{7}, {}, {8, 9}, {10}}}}));
  expectBatch(rebatcher.flush(), featureRows({{100, {{5, 6}}}, {200, {{11}}}}));
}

TEST_F(OpaqueEncoderTest, opaqueRowChildCarryingOnlyItsOwnFeature) {
  // The cases above give each OPAQUE child the whole feature vector and ask it
  // for one of them, which exercises the framework's routing but not a payload
  // that genuinely holds a single feature. Here the child's payload carries
  // only feature 100, as the DAG's per-feature children do: asked for anything
  // else it finds nothing rather than another feature's data.
  auto features = featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}});
  const auto opaqueIdx = features->type()->asRow().getChildIdx("100");
  const auto arrayIdx = features->type()->asRow().getChildIdx("200");
  auto ownFeatureOnly = makeRowVector({"100"}, {features->childAt(opaqueIdx)});

  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();
  auto expected = encode(features, &meta);

  auto mixed = makeRowVector(
      {"100", "200"},
      {opaqueColumn(ownFeatureOnly), features->childAt(arrayIdx)});

  auto actual = encode(mixed, &meta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, opaqueRowChildEmitsEmptyForAFeatureItDoesNotCarry) {
  // A child named for a feature its payload does not hold -- a schema/config
  // mismatch. It must emit empty rather than the data it does happen to carry,
  // and the framework must still get its sink driven. Only reachable with a
  // single-feature payload; a child holding every feature can never miss.
  auto features = featureRows({{100, {{1, 2}, {3}}}});
  const auto opaqueIdx = features->type()->asRow().getChildIdx("100");
  auto ownFeatureOnly = makeRowVector({"100"}, {features->childAt(opaqueIdx)});

  auto mismatched = makeRowVector({"999"}, {opaqueColumn(ownFeatureOnly)});
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({999})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  auto result = encode(mismatched, &meta);
  const auto* dict = asDict(result);
  ASSERT_NE(dict, nullptr);
  EXPECT_EQ(valuesOf(dict, 999).numel(), 0);
  // Empty, not merely absent: the sink was driven, one empty row per batch row.
  EXPECT_EQ(lengthsOf(dict, 999).numel(), 2);
  EXPECT_EQ(lengthsOf(dict, 999).sum().item<int64_t>(), 0);
}

TEST_F(OpaqueEncoderTest, opaqueRowChildSupportsPostHocDeduplication) {
  auto features =
      featureRows({{100, {{1, 2}, {3}, {1, 2}}}, {200, {{7}, {8}, {9}}}});
  const auto opaqueIdx = features->type()->asRow().getChildIdx("100");
  const auto arrayIdx = features->type()->asRow().getChildIdx("200");
  auto metadata = encoder::JaggedFeature()
                      .dictOutput()
                      .featureIds({100, 200})
                      .deduplicateFeatureIds({100})
                      .valueEncoding(encoder::DenseFeature().skipNulls())
                      .build();

  auto materialized = makeRowVector(
      {"100", "200"},
      {features->childAt(opaqueIdx), features->childAt(arrayIdx)});
  auto mixed = makeRowVector(
      {"100", "200"}, {opaqueColumn(features), features->childAt(arrayIdx)});

  const auto expected = encode(materialized, &metadata);
  const auto actual = encode(mixed, &metadata);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);
}

TEST_F(OpaqueEncoderTest, opaqueRowChildHonoursDictionaryEncodedRows) {
  // The parent's mapping is composed into the stream the payload reads, so an
  // OPAQUE child lands on the same rows its ARRAY sibling does. The sibling
  // resolves the permutation through its row ranges; the payload never learns
  // a parent exists.
  auto features =
      featureRows({{100, {{1, 2}, {3}, {4, 5}}}, {200, {{7}, {8}, {9}}}});
  const auto opaqueIdx = features->type()->asRow().getChildIdx("100");
  const auto arrayIdx = features->type()->asRow().getChildIdx("200");
  auto indices = makeIndices({2, 0, 1});
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  auto plain = makeRowVector(
      {"100", "200"},
      {features->childAt(opaqueIdx), features->childAt(arrayIdx)});
  auto mixed = makeRowVector(
      {"100", "200"}, {opaqueColumn(features), features->childAt(arrayIdx)});

  auto expected = encode(
      velox::BaseVector::wrapInDictionary(nullptr, indices, 3, plain), &meta);
  auto actual = encode(
      velox::BaseVector::wrapInDictionary(nullptr, indices, 3, mixed), &meta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);

  // Guard against a vacuous comparison: the permutation has to change the
  // output, so a child read positionally would produce the unwrapped result.
  EXPECT_FALSE(tensorEquals(expected, encode(mixed, &meta)));
}

TEST_F(OpaqueEncoderTest, opaqueRowChildHonoursNullParentRows) {
  // A null parent row makes every feature empty for that row. The ARRAY path
  // gets that from its row ranges; the payload gets it because the parent's
  // nulls are merged into the stream it reads -- note the payload's own cell
  // at that row is NOT null, so only the merge can produce the empty.
  auto features = featureRows({{100, {{1, 2}, {3}}}, {200, {{7}, {8, 9}}}});
  const auto opaqueIdx = features->type()->asRow().getChildIdx("100");
  const auto arrayIdx = features->type()->asRow().getChildIdx("200");
  const auto isNull = [](velox::vector_size_t row) { return row == 1; };
  auto meta = encoder::JaggedFeature()
                  .dictOutput()
                  .featureIds({100, 200})
                  .valueEncoding(encoder::DenseFeature().skipNulls())
                  .build();

  auto plain = makeRowVector(
      {"100", "200"},
      {features->childAt(opaqueIdx), features->childAt(arrayIdx)},
      isNull);
  auto mixed = makeRowVector(
      {"100", "200"},
      {opaqueColumn(features), features->childAt(arrayIdx)},
      isNull);

  auto expected = encode(plain, &meta);
  auto actual = encode(mixed, &meta);
  EXPECT_TRUE(tensorEquals(expected, actual)) << tensorDiff(expected, actual);

  // Guard against vacuity: the null has to change the output, so a payload
  // that ignored it would produce the null-free result.
  auto nullFree = makeRowVector(
      {"100", "200"}, {opaqueColumn(features), features->childAt(arrayIdx)});
  EXPECT_FALSE(tensorEquals(expected, encode(nullFree, &meta)));
}

TEST_F(OpaqueEncoderTest, rebatchesDictionaryWrappedFeatureGroupRow) {
  auto metadata =
      encoder::EncodingMetadata()
          .addColumn(
              "seq",
              encoder::FeatureGroup()
                  .addFeature(
                      100,
                      encoder::JaggedFeature()
                          .valueEncoding(
                              encoder::JaggedFeature().valueEncoding(
                                  encoder::DenseFeature().skipNulls()))
                          .build())
                  .build())
          .build();
  auto featureGroupType =
      velox::ROW({"100"}, {velox::OPAQUE<OpaqueCustomPayload>()});
  auto inputType = velox::ROW({"seq"}, {featureGroupType});
  RebatchEncoder rebatcher(4, std::move(metadata), inputType);

  auto featureGroupRow = makeRowVector(
      {"100"},
      {opaqueColumn(nestedFeatureRows(
          {{100, {{{10}}, {{20, 21}, {22}}, {{30, 31, 32}}}}}))});
  const std::array<velox::vector_size_t, 4> mappedRows{2, 0, 2, 1};
  auto indices = velox::test::makeIndices(
      mappedRows.size(),
      [&](velox::vector_size_t row) { return mappedRows[row]; },
      pool());
  auto mappedFeatureGroupRow = velox::BaseVector::wrapInDictionary(
      nullptr, indices, mappedRows.size(), featureGroupRow);

  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {mappedFeatureGroupRow})), 1);
  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict = as<const DictTensor<int64_t>>(batch->tensors[0].get());
  const auto* outer = as<const JaggedTensor>(dict->get(100).get());
  const auto inner = as<const JaggedTensor>(outer->values());
  EXPECT_TRUE(
      outer->offsets_to_lengths().equal(at::tensor({1, 1, 1, 2}, at::kLong)));
  EXPECT_TRUE(inner->offsets_to_lengths().equal(
      at::tensor({3, 1, 3, 2, 1}, at::kLong)));
  EXPECT_TRUE(
      as<const DenseTensor>(inner->values())
          ->tensor()
          .equal(
              at::tensor({30, 31, 32, 10, 30, 31, 32, 20, 21, 22}, at::kLong)));
}

TEST_F(OpaqueEncoderTest, rebatchesHybridFeatureGroupAcrossDistinctInputs) {
  auto featureGroupMetadata =
      encoder::FeatureGroup()
          .addFeature(
              100,
              encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().skipNulls()))
                  .build())
          .addFeature(
              200,
              encoder::JaggedFeature()
                  .valueEncoding(
                      encoder::JaggedFeature().valueEncoding(
                          encoder::DenseFeature().skipNulls()))
                  .build())
          .build();

  auto firstMaterialized = nestedFeatureRows({{200, {{{7}}, {{8, 9}}}}});
  auto first = makeRowVector(
      {"100", "200"},
      {opaqueColumn(nestedFeatureRows({{100, {{{1}}, {{2, 3}}}}})),
       firstMaterialized->childAt(0)});
  auto secondMaterialized = nestedFeatureRows({{200, {{{10, 11}}, {}}}});
  auto second = makeRowVector(
      {"100", "200"},
      {opaqueColumn(nestedFeatureRows({{100, {{{4, 5}}, {}}}})),
       secondMaterialized->childAt(0)});

  auto metadata = encoder::EncodingMetadata()
                      .addColumn("seq", featureGroupMetadata)
                      .build();
  RebatchEncoder rebatcher(
      4, std::move(metadata), velox::ROW({"seq"}, {first->type()}));
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {first})), 0);
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {second})), 1);

  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto expected = encode(
      nestedFeatureRows(
          {{100, {{{1}}, {{2, 3}}, {{4, 5}}, {}}},
           {200, {{{7}}, {{8, 9}}, {{10, 11}}, {}}}}),
      &featureGroupMetadata);
  EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
      << tensorDiff(expected, batch->tensors[0]);
}

TEST_F(OpaqueEncoderTest, rebatchingStreamsFeatureGroupElementMissingLater) {
  // Feature 200 is in the first input and missing from the second, where it
  // streams as no events, of the type it was first bound with.
  auto featureGroup = encoder::FeatureGroup();
  for (const auto featureId : {100, 200}) {
    featureGroup.addFeature(
        featureId,
        encoder::JaggedFeature()
            .valueEncoding(
                encoder::JaggedFeature().valueEncoding(
                    encoder::DenseFeature().skipNulls()))
            .build());
  }
  auto metadata = encoder::EncodingMetadata()
                      .addColumn("seq", featureGroup.build())
                      .build();

  auto materialized =
      nestedFeatureRows({{100, {{{1}}, {{2}}}}, {200, {{{7}}, {{8, 9}}}}});
  const auto feature200 = materialized->type()->asRow().getChildIdx("200");
  auto first = makeRowVector(
      {"100", "200"},
      {opaqueColumn(nestedFeatureRows({{100, {{{1}}, {{2}}}}})),
       materialized->childAt(feature200)});
  auto second = makeRowVector(
      {"100"}, {opaqueColumn(nestedFeatureRows({{100, {{{3}}, {{4}}}}}))});

  RebatchEncoder rebatcher(
      4, std::move(metadata), velox::ROW({"seq"}, {first->type()}));
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {first})), 0);
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {second})), 1);

  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict = as<const DictTensor<int64_t>>(batch->tensors[0].get());
  const auto* outer = as<const JaggedTensor>(dict->get(200).get());
  const auto* inner = as<const JaggedTensor>(outer->values().get());
  EXPECT_TRUE(
      outer->offsets_to_lengths().equal(at::tensor({1, 1, 0, 0}, at::kLong)));
  EXPECT_TRUE(inner->offsets_to_lengths().equal(at::tensor({1, 2}, at::kLong)));
  EXPECT_TRUE(
      as<const DenseTensor>(inner->values())
          ->tensor()
          .equal(at::tensor({7, 8, 9}, at::kLong)));
}

TEST_F(
    OpaqueEncoderTest,
    rebatchingStreamsSingleLevelOpaqueElementMissingLater) {
  // Single-level OPAQUE feature 100 is in the first input and missing from the
  // second, where it streams as empty rows.
  auto metadata =
      encoder::EncodingMetadata()
          .addColumn(
              "seq",
              encoder::FeatureGroup()
                  .addFeature(
                      100,
                      encoder::JaggedFeature()
                          .valueEncoding(encoder::DenseFeature().skipNulls())
                          .build())
                  .addFeature(
                      200,
                      encoder::JaggedFeature()
                          .valueEncoding(
                              encoder::JaggedFeature().valueEncoding(
                                  encoder::DenseFeature().skipNulls()))
                          .build())
                  .build())
          .build();
  auto first = makeRowVector(
      {"100", "200"},
      {opaqueColumn(featureRows({{100, {{1, 2}, {3}}}})),
       nestedFeatureRows({{200, {{{7}}, {{8, 9}}}}})->childAt(0)});
  auto second = makeRowVector(
      {"200"}, {nestedFeatureRows({{200, {{{1}}, {{2}}}}})->childAt(0)});

  // Both inputs fill one batch.
  RebatchEncoder rebatcher(
      4, std::move(metadata), velox::ROW({"seq"}, {first->type()}));
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {first})), 0);
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {second})), 1);

  // Feature 100's rows of the first input, then two empty ones.
  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  const auto* dict = as<const DictTensor<int64_t>>(batch->tensors[0].get());
  const auto* feature = as<const JaggedTensor>(dict->get(100).get());
  EXPECT_TRUE(
      feature->offsets_to_lengths().equal(at::tensor({2, 1, 0, 0}, at::kLong)));
  EXPECT_TRUE(
      as<const DenseTensor>(feature->values())
          ->tensor()
          .equal(at::tensor({1, 2, 3}, at::kLong)));
}

TEST_F(OpaqueEncoderTest, rebatchingRejectsDeduplicationForOpaqueGroupChild) {
  // An OPAQUE child cannot deduplicate its ids: the rebatcher rejects the
  // column, as encode() does.
  auto featureGroupRow = makeRowVector(
      {"100"}, {opaqueColumn(nestedFeatureRows({{100, {{{1}}}}}))});
  auto metadata =
      encoder::EncodingMetadata()
          .addColumn(
              "seq",
              encoder::FeatureGroup()
                  .addFeature(
                      100,
                      encoder::JaggedFeature()
                          .deduplicateFeatureIds({100})
                          .valueEncoding(
                              encoder::JaggedFeature().valueEncoding(
                                  encoder::DenseFeature().skipNulls()))
                          .build())
                  .build())
          .build();

  EXPECT_THROW(
      {
        RebatchEncoder rebatcher(
            4,
            std::move(metadata),
            velox::ROW({"seq"}, {featureGroupRow->type()}));
        rebatcher.add(makeRowVector({"seq"}, {featureGroupRow}));
      },
      facebook::a11::Error);
}

TEST_F(OpaqueEncoderTest, rebatchingRejectsEventFeatureTurningOpaque) {
  // Features 10 and 20 are EVENT arrays. The second input puts 20 first and
  // turns 10 OPAQUE: the rebatcher rejects it, as the old binding did, and
  // reads a third input, of the first's type, by id.
  const auto featureGroupMetadata = featureGroupEventMeta({10, 20});
  auto first = nestedFeatureRows({{10, {{{1}}, {{2, 3}}}}, {20, {{{7}}, {}}}});
  auto second = makeRowVector(
      {"20", "10"},
      {nestedFeatureRows({{20, {{{8}}}}})->childAt(0),
       opaqueColumn(nestedFeatureRows({{10, {{{4}}}}}))});
  auto third = nestedFeatureRows({{10, {{{4}}, {}}}, {20, {{{8, 9}}, {{10}}}}});

  // The first input encodes, the second throws.
  auto metadata = encoder::EncodingMetadata()
                      .addColumn("seq", featureGroupMetadata)
                      .build();
  RebatchEncoder rebatcher(
      4, std::move(metadata), velox::ROW({"seq"}, {first->type()}));
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {first})), 0);
  EXPECT_THROW(
      rebatcher.add(makeRowVector({"seq"}, {second})), facebook::a11::Error);

  // The third completes a batch of the first's rows and its own.
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {third})), 1);
  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto expected = encode(
      nestedFeatureRows(
          {{10, {{{1}}, {{2, 3}}, {{4}}, {}}},
           {20, {{{7}}, {}, {{8, 9}}, {{10}}}}}),
      &featureGroupMetadata);
  EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
      << tensorDiff(expected, batch->tensors[0]);
}

TEST_F(OpaqueEncoderTest, rebatchingRejectsMissingEventFeatureAppearingScalar) {
  // Feature 20 is missing from the first input and BIGINT in an empty second
  // one: the rebatcher rejects the second, though it has no rows to encode,
  // and binds 20 as EVENT arrays in a third.
  const auto featureGroupMetadata = featureGroupEventMeta({10, 20});
  auto first = nestedFeatureRows({{10, {{{1}}, {{2}}}}});
  auto second = makeRowVector(
      {"10", "20"},
      {first->childAt(0)->slice(0, 0),
       makeFlatVector<int64_t>(std::vector<int64_t>{})});
  auto third = nestedFeatureRows({{10, {{{3}}, {}}}, {20, {{{8}}, {{9}}}}});

  // The first input encodes, the second throws.
  auto metadata = encoder::EncodingMetadata()
                      .addColumn("seq", featureGroupMetadata)
                      .build();
  RebatchEncoder rebatcher(
      4, std::move(metadata), velox::ROW({"seq"}, {first->type()}));
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {first})), 0);
  EXPECT_THROW(
      rebatcher.add(makeRowVector({"seq"}, {second})), facebook::a11::Error);

  // The third completes a batch of the first's rows and its own.
  EXPECT_EQ(rebatcher.add(makeRowVector({"seq"}, {third})), 1);
  auto batch = rebatcher.takeNext();
  ASSERT_TRUE(batch.has_value());
  auto expected = encode(
      nestedFeatureRows(
          {{10, {{{1}}, {{2}}, {{3}}, {}}}, {20, {{}, {}, {{8}}, {{9}}}}}),
      &featureGroupMetadata);
  EXPECT_TRUE(tensorEquals(expected, batch->tensors[0]))
      << tensorDiff(expected, batch->tensors[0]);
}

} // namespace
} // namespace facebook::a11
