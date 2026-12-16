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

#include "a11/fuzzer/TensorFuzzerInvariants.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "a11/Casts.h"
#include "a11/Cat.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/JaggedTensor.h"
#include "a11/StartEndOffsetTensor.h"
#include "a11/TensorSerialization.h"
#include "a11/TensorShape.h"
#include "a11/fuzzer/TensorEquals.h"

namespace facebook::a11 {
namespace {

int64_t randInt(std::mt19937& rng, int64_t lo, int64_t hi) {
  return std::uniform_int_distribution<int64_t>(lo, hi)(rng);
}

JaggedRepr randomRepr(std::mt19937& rng) {
  return randInt(rng, 0, 1) == 0 ? JaggedRepr::Lengths : JaggedRepr::Offsets;
}

at::ScalarType randomBoundaryDtype(std::mt19937& rng) {
  return randInt(rng, 0, 1) == 0 ? at::kInt : at::kLong;
}

// Draws from the seeded fuzzer RNG: at::rand() would use ATen's global
// generator, which the logged seed does not replay.
at::Tensor randomUnitFloats(std::mt19937& rng, int64_t count) {
  std::uniform_real_distribution<float> unit(0.0F, 1.0F);
  std::vector<float> values(static_cast<size_t>(count));
  std::generate(values.begin(), values.end(), [&] { return unit(rng); });
  return at::tensor(values, at::kFloat);
}

// One 2D {F, B} jagged fragment: its int64 row lengths, its boundaries in the
// representation and dtype under test, and the range each feature's values
// occupy in its flat values tensor.
struct Jagged2DLayout {
  at::Tensor lengths;
  at::Tensor boundaries;
  std::vector<int64_t> featureValueStarts;
  std::vector<int64_t> featureValueCounts;
  int64_t totalValues{0};
};

// rowLength(feature, row) returns the number of values in that row.
template <typename RowLengthFn>
Jagged2DLayout makeJagged2DLayout(
    int64_t numFeatures,
    int64_t batchSize,
    JaggedRepr repr,
    at::ScalarType dtype,
    RowLengthFn&& rowLength) {
  Jagged2DLayout layout;
  std::vector<int64_t> lengths;
  std::vector<int64_t> offsets;
  lengths.reserve(numFeatures * batchSize);
  offsets.reserve(numFeatures * batchSize);
  for (int64_t f = 0; f < numFeatures; ++f) {
    layout.featureValueStarts.push_back(layout.totalValues);
    for (int64_t row = 0; row < batchSize; ++row) {
      const int64_t length = rowLength(f, row);
      lengths.push_back(length);
      offsets.push_back(layout.totalValues);
      layout.totalValues += length;
    }
    layout.featureValueCounts.push_back(
        layout.totalValues - layout.featureValueStarts.back());
  }
  layout.lengths =
      at::tensor(lengths, at::kLong).reshape({numFeatures, batchSize});
  layout.boundaries =
      at::tensor(repr == JaggedRepr::Lengths ? lengths : offsets, dtype)
          .reshape({numFeatures, batchSize});
  return layout;
}

// The non-empty value ranges of every fragment's feature 0, then of every
// fragment's feature 1, and so on: the order 2D cat() packs values in.
std::vector<TensorPtr> featureMajorValueSlices(
    std::span<const TensorPtr> fragments,
    std::span<const Jagged2DLayout> layouts,
    int64_t numFeatures) {
  std::vector<TensorPtr> slices;
  for (int64_t f = 0; f < numFeatures; ++f) {
    for (size_t t = 0; t < fragments.size(); ++t) {
      const int64_t count = layouts[t].featureValueCounts[f];
      if (count > 0) {
        slices.push_back(
            as<const JaggedTensor>(fragments[t].get())
                ->values()
                ->slice(layouts[t].featureValueStarts[f], count));
      }
    }
  }
  return slices;
}

at::Tensor concatenatedLengths(std::span<const Jagged2DLayout> layouts) {
  std::vector<at::Tensor> lengths;
  lengths.reserve(layouts.size());
  for (const auto& layout : layouts) {
    lengths.push_back(layout.lengths);
  }
  return at::cat(lengths, /*dim=*/1);
}

void checkJagged2DCatResult(
    const TensorPtr& result,
    JaggedRepr expectedRepr,
    at::ScalarType expectedBoundaryDtype,
    const at::Tensor& expectedLengths,
    const TensorPtr& expectedValues,
    std::string_view context) {
  const auto* jagged = as<const JaggedTensor>(result.get());
  A11_CHECK_EQ(jagged->repr(), expectedRepr, "{}: repr mismatch", context);
  A11_CHECK_EQ(
      jagged->numFeatures(),
      expectedLengths.size(0),
      "{}: numFeatures mismatch",
      context);
  A11_CHECK_EQ(
      jagged->batchSize(),
      expectedLengths.size(1),
      "{}: batchSize mismatch",
      context);
  A11_CHECK_EQ(
      jagged->boundaries().scalar_type(),
      expectedBoundaryDtype,
      "{}: boundary dtype mismatch",
      context);
  A11_CHECK(
      jagged->offsets_to_lengths().to(at::kLong).equal(expectedLengths),
      "{}: lengths mismatch",
      context);
  const auto valuesDiff = tensorDiff(jagged->values(), expectedValues);
  A11_CHECK(valuesDiff.empty(), "{}: values mismatch: {}", context, valuesDiff);
}

} // namespace

// Invariant: slice-cat round trip.
//
// For any tensor T with batchSize N, partitioning the batch dimension into
// contiguous slices S_0, S_1, ..., S_k (where their lengths sum to N) and
// concatenating them back must produce a tensor equal to the original:
//
//   cat(T.slice(0, n0), T.slice(n0, n1), ...) == T
//
// This tests that slice() and cat() are inverses along the batch dimension
// for all tensor types in the tree (dense, jagged offsets, dedup indices,
// dict entries).
void TensorFuzzerInvariants::verifySliceCatRoundTrip(
    const TensorShapePtr& shape,
    int64_t batchSize) {
  auto tensor = generator_.generateTensor(shape, batchSize);

  if (batchSize < 2) {
    // Can't split a tensor with fewer than 2 rows.
    auto fullSlice = tensor->slice(0, batchSize);
    auto diff = tensorDiff(tensor, fullSlice);
    A11_CHECK(
        diff.empty(),
        "Slice-cat round trip failed for single row (shape={}, batchSize={}): {}",
        shape->toString(),
        batchSize,
        diff);
    return;
  }

  // Generate random split points to partition [0, batchSize) into slices.
  auto numSlices = std::uniform_int_distribution<int64_t>(
      2, std::min<int64_t>(5, batchSize))(generator_.rng());

  std::vector<int64_t> splitPoints;
  splitPoints.reserve(numSlices - 1);
  for (int64_t i = 0; i < numSlices - 1; ++i) {
    splitPoints.push_back(
        std::uniform_int_distribution<int64_t>(
            1, batchSize - 1)(generator_.rng()));
  }
  std::sort(splitPoints.begin(), splitPoints.end());
  splitPoints.erase(
      std::unique(splitPoints.begin(), splitPoints.end()), splitPoints.end());

  // Build the slice boundaries: [0, sp0), [sp0, sp1), ..., [spN, batchSize).
  std::vector<std::pair<int64_t, int64_t>> sliceBounds;
  int64_t prev = 0;
  for (auto sp : splitPoints) {
    if (sp > prev) {
      sliceBounds.emplace_back(prev, sp - prev);
      prev = sp;
    }
  }
  if (prev < batchSize) {
    sliceBounds.emplace_back(prev, batchSize - prev);
  }

  // Slice and cat back together (sequential binary cat and N-way cat, with and
  // without explicit TensorCatOptions).
  A11_CHECK(!sliceBounds.empty(), "No slice bounds generated");
  std::vector<TensorPtr> slices;
  slices.reserve(sliceBounds.size());
  for (const auto& [offset, length] : sliceBounds) {
    slices.push_back(tensor->slice(offset, length));
  }
  A11_CHECK(!slices.empty(), "No slices generated");

  TensorPtr reconstructed = slices[0];
  for (size_t i = 1; i < slices.size(); ++i) {
    reconstructed = reconstructed->cat(slices[i]);
  }

  auto diff = tensorDiff(tensor, reconstructed);
  A11_CHECK(
      diff.empty(),
      "Slice-cat round trip failed (shape={}, batchSize={}): {}",
      shape->toString(),
      batchSize,
      diff);

  // batchSize >= 2 and every split point lies in [1, batchSize - 1], so there
  // are always at least two slices.
  const auto rest = std::span<const TensorPtr>(slices).subspan(1);
  for (bool withOpts : {false, true}) {
    TensorCatOptions opts;
    if (withOpts) {
      opts.tensorOptions = at::TensorOptions();
    }
    auto nWay = slices[0]->cat(rest, opts);
    diff = tensorDiff(tensor, nWay);
    A11_CHECK(
        diff.empty(),
        "N-way slice-cat round trip failed (shape={}, batchSize={}, "
        "withOpts={}): {}",
        shape->toString(),
        batchSize,
        withOpts,
        diff);
  }

  // An empty slice anywhere in an N-way cat, first included, must not change
  // the result.
  const auto emptyAt =
      std::uniform_int_distribution<size_t>(0, slices.size())(generator_.rng());
  const int64_t emptyOffset =
      emptyAt < sliceBounds.size() ? sliceBounds[emptyAt].first : batchSize;
  auto slicesWithEmpty = slices;
  slicesWithEmpty.insert(
      slicesWithEmpty.begin() + static_cast<std::ptrdiff_t>(emptyAt),
      tensor->slice(emptyOffset, 0));
  diff = tensorDiff(tensor, cat(slicesWithEmpty));
  A11_CHECK(
      diff.empty(),
      "N-way slice-cat round trip with an empty slice at {} failed (shape={}, "
      "batchSize={}): {}",
      emptyAt,
      shape->toString(),
      batchSize,
      diff);
}

// Invariant: cat associativity.
//
// Concatenation along the batch dimension must be associative. For any three
// tensors A, B, C with compatible shapes (same inner dimensions, same tensor
// type tree):
//
//   (A.cat(B)).cat(C) == A.cat(B.cat(C))
//
// To guarantee compatible inner dimensions, we generate one large tensor and
// slice it into three parts rather than generating three independent tensors
// (which would have independently randomized inner dimension sizes).
void TensorFuzzerInvariants::verifyCatAssociativity(
    const TensorShapePtr& shape) {
  auto bsA = std::uniform_int_distribution<int64_t>(1, 16)(generator_.rng());
  auto bsB = std::uniform_int_distribution<int64_t>(1, 16)(generator_.rng());
  auto bsC = std::uniform_int_distribution<int64_t>(1, 16)(generator_.rng());
  auto totalBs = bsA + bsB + bsC;

  auto combined = generator_.generateTensor(shape, totalBs);
  auto a = combined->slice(0, bsA);
  auto b = combined->slice(bsA, bsB);
  auto c = combined->slice(bsA + bsB, bsC);

  // (a.cat(b)).cat(c)
  auto ab_c = a->cat(b)->cat(c);

  // a.cat(b.cat(c))
  auto a_bc = a->cat(b->cat(c));

  auto diff = tensorDiff(ab_c, a_bc);
  A11_CHECK(
      diff.empty(),
      "Cat associativity failed (shape={}, batchSizes={},{},{}): {}",
      shape->toString(),
      bsA,
      bsB,
      bsC,
      diff);
}

// Invariant: serialization round trip.
//
// Converting a tensor to its wire format via toIValue() and deserializing it
// back via tensorFromIValue() must produce a tensor equal to the original:
//
//   tensorFromIValue(T.toIValue()) == T
//
// This validates that the tagged-tuple serialization format preserves all
// tensor data, shapes, masks, offsets, indices, and dict keys through the
// IValue representation.
void TensorFuzzerInvariants::verifySerializationRoundTrip(
    const TensorShapePtr& shape,
    int64_t batchSize) {
  auto tensor = generator_.generateTensor(shape, batchSize);
  auto ivalue = tensor->toIValue();
  auto recovered = tensorFromIValue(ivalue);

  auto diff = tensorDiff(tensor, recovered);
  A11_CHECK(
      diff.empty(),
      "Serialization round trip failed (shape={}, batchSize={}): {}",
      shape->toString(),
      batchSize,
      diff);
}

// Invariant: slice boundary conditions.
//
// Tests three boundary properties of slice():
//
// 1. Identity: slicing the entire tensor (offset=0, length=batchSize)
//    must return a tensor equal to the original.
//      T.slice(0, N) == T
//
// 2. Unit slices: every single-row slice must have batchSize == 1.
//      T.slice(i, 1).batchSize() == 1   for all i in [0, N)
//
// 3. Row-level round trip: slicing each row individually and concatenating
//    them all back together must reproduce the original tensor.
//      cat(T.slice(0,1), T.slice(1,1), ..., T.slice(N-1,1)) == T
void TensorFuzzerInvariants::verifySliceBoundary(
    const TensorShapePtr& shape,
    int64_t batchSize) {
  auto tensor = generator_.generateTensor(shape, batchSize);

  // Full slice should equal the original.
  auto fullSlice = tensor->slice(0, batchSize);
  auto diff = tensorDiff(tensor, fullSlice);
  A11_CHECK(
      diff.empty(),
      "Full slice not equal to original (shape={}, batchSize={}): {}",
      shape->toString(),
      batchSize,
      diff);

  // Each single-element slice should have batchSize == 1.
  for (int64_t i = 0; i < batchSize; ++i) {
    auto single = tensor->slice(i, 1);
    A11_CHECK_EQ(
        single->batchSize(),
        static_cast<int64_t>(1),
        "Single-element slice has wrong batchSize (shape={}, row={})",
        shape->toString(),
        i);
  }

  // Cat all single-element slices should reconstruct the original.
  TensorPtr reconstructed = tensor->slice(0, 1);
  for (int64_t i = 1; i < batchSize; ++i) {
    reconstructed = reconstructed->cat(tensor->slice(i, 1));
  }
  diff = tensorDiff(tensor, reconstructed);
  A11_CHECK(
      diff.empty(),
      "Single-element slice-cat round trip failed (shape={}, batchSize={}): {}",
      shape->toString(),
      batchSize,
      diff);
}

// Invariant: batchSize consistency.
//
// The batchSize reported by tensors must be consistent across operations:
//
// 1. Generation: a tensor generated with batchSize N must report
//    batchSize() == N.
//
// 2. Slice: slicing with (offset, length) must produce a tensor with
//    batchSize() == length.
//
// 3. Cat: concatenating two tensors with batchSizes M and N must produce
//    a tensor with batchSize() == M + N.
void TensorFuzzerInvariants::verifyBatchSizeConsistency(
    const TensorShapePtr& shape,
    int64_t batchSize) {
  auto tensor = generator_.generateTensor(shape, batchSize);
  A11_CHECK_EQ(
      tensor->batchSize(),
      batchSize,
      "Generated tensor has wrong batchSize (shape={})",
      shape->toString());

  // Slice preserves expected batch size.
  auto offset = std::uniform_int_distribution<int64_t>(
      0, batchSize - 1)(generator_.rng());
  auto length = std::uniform_int_distribution<int64_t>(
      1, batchSize - offset)(generator_.rng());
  auto sliced = tensor->slice(offset, length);
  A11_CHECK_EQ(
      sliced->batchSize(),
      length,
      "Sliced tensor has wrong batchSize (shape={}, offset={}, length={})",
      shape->toString(),
      offset,
      length);

  // Cat produces sum of batch sizes — use slices from same tensor for
  // compatible inner dimensions.
  auto other = tensor->slice(0, batchSize);
  auto catted = tensor->cat(other);
  A11_CHECK_EQ(
      catted->batchSize(),
      batchSize + batchSize,
      "Catted tensor has wrong batchSize (shape={})",
      shape->toString());
}

void TensorFuzzerInvariants::verifyJagged2DCatMany() {
  enum class ValueKind {
    Dense1D,
    Dense1DSliced,
    Dense1DStrided,
    DenseMultiDim,
    DenseBatchDim1,
    DenseMasked,
    DenseWeighted,
    StartEndOffset, // Last: bounds the random pick below.
  };

  auto& rng = generator_.rng();
  const auto repr = randomRepr(rng);
  const int64_t numFeatures = randInt(rng, 0, 6);
  const auto numFragments = static_cast<size_t>(randInt(rng, 2, 5));
  const bool mixedDtypes = randInt(rng, 0, 1) == 1;
  const auto baseDtype = randomBoundaryDtype(rng);
  const auto kind = static_cast<ValueKind>(
      randInt(rng, 0, static_cast<int64_t>(ValueKind::StartEndOffset)));
  // Every fragment has batch size 0 in about one iteration in ten.
  const bool emptyBatches = randInt(rng, 0, 9) == 0;
  // Fixed inner width shared across fragments for DenseMultiDim/DenseBatchDim1
  // (including 0 for DenseMultiDim to exercise zero-width trailing dims).
  const int64_t innerWidth = (kind == ValueKind::DenseMultiDim)
      ? randInt(rng, 0, 6)
      : randInt(rng, 1, 5);

  auto makeValues = [&](int64_t totalValues, int64_t baseValue) -> TensorPtr {
    switch (kind) {
      case ValueKind::Dense1D:
        return std::make_shared<DenseTensor>(
            at::arange(baseValue, baseValue + totalValues, at::kLong), 0);
      case ValueKind::Dense1DSliced: {
        const int64_t pad = randInt(rng, 1, 5);
        auto padded = at::cat(
            {at::full({pad}, -7L, at::kLong),
             at::arange(baseValue, baseValue + totalValues, at::kLong)});
        return std::make_shared<DenseTensor>(
            padded.narrow(0, pad, totalValues), 0);
      }
      case ValueKind::Dense1DStrided: {
        // Step 2 views every other element: a non-contiguous tensor that the
        // memcpy gather must not take. Fragments mix both steps.
        const int64_t step = randInt(rng, 1, 2);
        return std::make_shared<DenseTensor>(
            at::arange(baseValue, baseValue + step * totalValues, at::kLong)
                .slice(0, 0, step * totalValues, step),
            0);
      }
      case ValueKind::DenseMultiDim: {
        auto vals = (at::arange(totalValues * innerWidth, at::kFloat) +
                     static_cast<float>(baseValue))
                        .reshape({totalValues, innerWidth})
                        .contiguous();
        return std::make_shared<DenseTensor>(std::move(vals), 0);
      }
      case ValueKind::DenseBatchDim1: {
        auto vals = (at::arange(innerWidth * totalValues, at::kFloat) +
                     static_cast<float>(baseValue))
                        .reshape({innerWidth, totalValues})
                        .contiguous();
        return std::make_shared<DenseTensor>(std::move(vals), 1);
      }
      case ValueKind::DenseMasked:
        return std::make_shared<DenseMaskedTensor>(
            at::arange(baseValue, baseValue + totalValues, at::kLong),
            randomUnitFloats(rng, totalValues) > 0.3,
            0);
      case ValueKind::DenseWeighted:
        return std::make_shared<DenseWeightedTensor>(
            at::arange(baseValue, baseValue + totalValues, at::kLong),
            randomUnitFloats(rng, totalValues),
            0);
      case ValueKind::StartEndOffset: {
        if (totalValues == 0) {
          return std::make_shared<StartEndOffsetTensor>(
              at::zeros({0, 2}, at::kLong));
        }
        std::vector<int64_t> pairs;
        pairs.reserve(static_cast<size_t>(totalValues) * 2);
        int64_t pos = randInt(rng, 0, 3);
        for (int64_t i = 0; i < totalValues; ++i) {
          const int64_t segLen = randInt(rng, 0, 3);
          pairs.push_back(pos);
          pairs.push_back(pos + segLen);
          pos += segLen;
        }
        return std::make_shared<StartEndOffsetTensor>(
            at::tensor(pairs, at::kLong).reshape({totalValues, 2}));
      }
    }
    A11_FAIL("Unknown ValueKind");
  };

  std::vector<TensorPtr> fragments;
  std::vector<Jagged2DLayout> layouts;
  fragments.reserve(numFragments);
  layouts.reserve(numFragments);
  for (size_t t = 0; t < numFragments; ++t) {
    const int64_t batchSize = emptyBatches ? 0 : randInt(rng, 0, 6);
    const auto dtype = mixedDtypes ? randomBoundaryDtype(rng) : baseDtype;
    // Some fragments, and some features of the others, hold no values.
    const bool allZero = randInt(rng, 0, 5) == 0;
    std::vector<int64_t> maxRowLength(numFeatures);
    for (auto& maxLength : maxRowLength) {
      maxLength = (allZero || randInt(rng, 0, 3) == 0) ? 0 : 4;
    }
    auto layout = makeJagged2DLayout(
        numFeatures, batchSize, repr, dtype, [&](int64_t f, int64_t /*row*/) {
          return randInt(rng, 0, maxRowLength[f]);
        });
    fragments.push_back(
        std::make_shared<JaggedTensor>(
            makeValues(layout.totalValues, static_cast<int64_t>(t) * 1000),
            layout.boundaries,
            repr));
    layouts.push_back(std::move(layout));
  }
  A11_CHECK(!fragments.empty(), "Expected at least one fragment");

  // Build ground-truth values in (feature, fragment) order via TensorPtr::cat.
  const auto expectedSlices =
      featureMajorValueSlices(fragments, layouts, numFeatures);
  TensorPtr expectedValues;
  if (expectedSlices.empty()) {
    expectedValues =
        as<const JaggedTensor>(fragments[0].get())->values()->slice(0, 0);
  } else if (expectedSlices.size() == 1) {
    expectedValues = expectedSlices[0];
  } else {
    expectedValues = expectedSlices[0]->cat(
        std::span<const TensorPtr>(expectedSlices).subspan(1));
  }
  const auto expectedLengths = concatenatedLengths(layouts);
  // cat() emits the first fragment's boundary dtype.
  const auto expectedDtype =
      as<const JaggedTensor>(fragments[0].get())->boundaries().scalar_type();

  // Every fragment shares its non-batch sizes, so the padding options must not
  // change the result; callers that always pass them mostly hit this case.
  std::vector<std::pair<std::string_view, TensorCatOptions>> variants = {
      {"verifyJagged2DCatMany(default)", {}},
      {"verifyJagged2DCatMany(tensorOptions)",
       {.tensorOptions = at::TensorOptions()}},
      {"verifyJagged2DCatMany(padZeroWidthNonBatchDims)",
       {.padZeroWidthNonBatchDims = true}},
  };
  // StartEndOffsetTensor::cat() rejects padNonBatchDims.
  if (kind != ValueKind::StartEndOffset) {
    variants.emplace_back(
        "verifyJagged2DCatMany(padNonBatchDims)",
        TensorCatOptions{.padNonBatchDims = true});
  }
  const auto rest = std::span<const TensorPtr>(fragments).subspan(1);
  for (const auto& [context, options] : variants) {
    checkJagged2DCatResult(
        fragments[0]->cat(rest, options),
        repr,
        expectedDtype,
        expectedLengths,
        expectedValues,
        context);
  }
}

void TensorFuzzerInvariants::verifyJagged2DPaddingCatMany(
    bool verifyUnpaddedThrows) {
  auto& rng = generator_.rng();
  const auto repr = randomRepr(rng);
  const int64_t numFeatures = randInt(rng, 1, 4);
  const auto numFragments = static_cast<size_t>(randInt(rng, 2, 4));
  const auto dtype = randomBoundaryDtype(rng);
  const bool zeroWidthMode = randInt(rng, 0, 1) == 1;

  std::vector<int64_t> widths;
  widths.reserve(numFragments);
  if (zeroWidthMode) {
    const int64_t positiveWidth = randInt(rng, 1, 6);
    const bool firstZero = randInt(rng, 0, 1) == 0;
    // Guarantee both a zero-width and a positive-width fragment.
    widths.push_back(firstZero ? 0 : positiveWidth);
    widths.push_back(firstZero ? positiveWidth : 0);
    for (size_t t = 2; t < numFragments; ++t) {
      widths.push_back(randInt(rng, 0, 1) == 0 ? 0 : positiveWidth);
    }
  } else {
    const int64_t firstWidth = randInt(rng, 1, 7);
    const int64_t secondWidth = randInt(rng, 1, 7);
    // Guarantee at least two distinct widths.
    widths.push_back(firstWidth);
    widths.push_back(
        secondWidth == firstWidth ? (firstWidth % 7) + 1 : secondWidth);
    for (size_t t = 2; t < numFragments; ++t) {
      widths.push_back(randInt(rng, 1, 7));
    }
  }

  // Masked values take DenseMaskedTensor's padding path, which pads the mask.
  const bool masked = randInt(rng, 0, 1) == 1;

  std::vector<TensorPtr> fragments;
  std::vector<Jagged2DLayout> layouts;
  std::vector<at::Tensor> fragmentData;
  std::vector<at::Tensor> fragmentMasks;
  fragments.reserve(numFragments);
  layouts.reserve(numFragments);
  fragmentData.reserve(numFragments);
  fragmentMasks.reserve(numFragments);
  for (size_t t = 0; t < numFragments; ++t) {
    const int64_t batchSize = randInt(rng, 1, 4);
    // Ensure at least one element in feature 0 row 0 so every fragment
    // contributes a non-empty slice with its width.
    auto layout = makeJagged2DLayout(
        numFeatures, batchSize, repr, dtype, [&](int64_t f, int64_t row) {
          return randInt(rng, (f == 0 && row == 0) ? 1 : 0, 3);
        });
    // Values start at 1, so only padding is zero.
    auto data = (at::arange(layout.totalValues * widths[t], at::kFloat) +
                 static_cast<float>(t * 1000 + 1))
                    .reshape({layout.totalValues, widths[t]});
    at::Tensor mask;
    TensorPtr values;
    if (masked) {
      mask = randomUnitFloats(rng, data.numel()).reshape(data.sizes()) > 0.3;
      values = std::make_shared<DenseMaskedTensor>(data, mask, 0);
    } else {
      values = std::make_shared<DenseTensor>(data, 0);
    }
    fragments.push_back(
        std::make_shared<JaggedTensor>(
            std::move(values), layout.boundaries, repr));
    fragmentData.push_back(std::move(data));
    fragmentMasks.push_back(std::move(mask));
    layouts.push_back(std::move(layout));
  }
  A11_CHECK(!fragments.empty(), "Expected at least one fragment");

  TensorCatOptions padOpts;
  if (zeroWidthMode) {
    padOpts.padZeroWidthNonBatchDims = true;
  } else {
    padOpts.padNonBatchDims = true;
  }

  // Ground truth built without cat(): the rows of every fragment's feature 0,
  // then of every fragment's feature 1, and so on, each zero-padded (the mask
  // with false) on the right to the widest fragment.
  const int64_t maxWidth = *std::max_element(widths.begin(), widths.end());
  int64_t totalRows = 0;
  for (const auto& layout : layouts) {
    totalRows += layout.totalValues;
  }
  auto expectedData = at::zeros({totalRows, maxWidth}, at::kFloat);
  auto expectedMask = at::zeros({totalRows, maxWidth}, at::kBool);
  int64_t row = 0;
  for (int64_t f = 0; f < numFeatures; ++f) {
    for (size_t t = 0; t < numFragments; ++t) {
      const auto& layout = layouts.at(t);
      const int64_t start = layout.featureValueStarts[f];
      const int64_t count = layout.featureValueCounts[f];
      expectedData.narrow(0, row, count)
          .narrow(1, 0, widths.at(t))
          .copy_(fragmentData.at(t).narrow(0, start, count));
      if (masked) {
        expectedMask.narrow(0, row, count)
            .narrow(1, 0, widths.at(t))
            .copy_(fragmentMasks.at(t).narrow(0, start, count));
      }
      row += count;
    }
  }
  const TensorPtr expectedValues = masked
      ? TensorPtr(
            std::make_shared<DenseMaskedTensor>(
                std::move(expectedData), std::move(expectedMask), 0))
      : TensorPtr(std::make_shared<DenseTensor>(std::move(expectedData), 0));

  const auto rest = std::span<const TensorPtr>(fragments).subspan(1);
  checkJagged2DCatResult(
      fragments[0]->cat(rest, padOpts),
      repr,
      dtype,
      concatenatedLengths(layouts),
      expectedValues,
      "verifyJagged2DPaddingCatMany");

  // Without padding options, mismatched widths across non-empty slices must
  // throw rather than silently misinterpreting raw bytes.
  if (verifyUnpaddedThrows) {
    bool threw = false;
    try {
      (void)fragments[0]->cat(rest);
    } catch (const Error&) {
      threw = true;
    }
    A11_CHECK(
        threw,
        "verifyJagged2DPaddingCatMany: expected unpadded cat to reject "
        "mismatched widths");
  }
}

} // namespace facebook::a11
