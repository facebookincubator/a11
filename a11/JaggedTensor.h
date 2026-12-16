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

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <ATen/ATen.h>

#include "a11/Casts.h"
#include "a11/Cat.h" // IWYU pragma: keep
#include "a11/Exceptions.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// What a jagged boundary buffer holds.  Fixed at construction and never changed
// afterwards: the producer (the encoder, for everything on the fused path)
// decides which representation it writes, and no consumer converts a tensor
// from one to the other.  Offsets are cumulative row boundaries; Lengths are
// per-row counts, the form some legacy wire formats want.
//
// At namespace scope with a fixed underlying type so a header that only names
// the representation can forward-declare it instead of including this one.
enum class JaggedRepr : uint8_t { Offsets, Lengths };

inline std::string_view toString(JaggedRepr repr) {
  switch (repr) {
    case JaggedRepr::Offsets:
      return "Offsets";
    case JaggedRepr::Lengths:
      return "Lengths";
  }
  A11_FAIL("unknown JaggedRepr {}", static_cast<int>(repr));
}

// JaggedRepr as it crosses a boundary that has no enum type: the serialization
// tuple and the TorchScript constructor both carry the integer code.
inline JaggedRepr jaggedReprFromCode(int64_t code) {
  A11_CHECK(
      code == static_cast<int64_t>(JaggedRepr::Offsets) ||
          code == static_cast<int64_t>(JaggedRepr::Lengths),
      "JAGGED repr must be Offsets({}) or Lengths({}), got {}",
      static_cast<int64_t>(JaggedRepr::Offsets),
      static_cast<int64_t>(JaggedRepr::Lengths),
      code);
  return static_cast<JaggedRepr>(code);
}

// Jagged tensor wrapper holding a TensorBase for values and int32 or int64
// boundary tensor. Boundaries are stored exactly as provided: either 1D {B} for
// single-feature data or 2D {F, B} for multi-feature data, where F is the
// number of features and B is the batch size. {0, B} represents zero features
// while retaining the logical batch size.
class JaggedTensor : public TensorBase {
 public:
  JaggedTensor(
      JaggedShapePtr shape,
      TensorPtr values,
      at::Tensor boundaries,
      JaggedRepr repr = JaggedRepr::Offsets)
      : TensorBase(shape),
        values_(std::move(values)),
        boundaries_(std::move(boundaries)),
        repr_(repr) {
    validate();
  }

  JaggedTensor(
      TensorPtr values,
      at::Tensor boundaries,
      JaggedRepr repr = JaggedRepr::Offsets)
      : TensorBase(JAGGED(values->shape())),
        values_(std::move(values)),
        boundaries_(std::move(boundaries)),
        repr_(repr) {
    validate();
  }

  int64_t batchSize() const override {
    return boundaries_.dim() == 1 ? boundaries_.size(0) : boundaries_.size(1);
  }

  int64_t numFeatures() const {
    return boundaries_.dim() == 1 ? 1 : boundaries_.size(0);
  }

  const TensorPtr& values() const {
    return values_;
  }

  const at::Tensor& offsets() const {
    A11_CHECK(
        repr_ == JaggedRepr::Offsets,
        "offsets() called on a JaggedTensor whose boundaries are lengths");
    return boundaries_;
  }

  // Per-row lengths, when that is what the producer stored.  The strict
  // counterpart of offsets(); use offsets_to_lengths() to accept either.
  const at::Tensor& lengths() const {
    A11_CHECK(
        repr_ == JaggedRepr::Lengths,
        "lengths() called on a JaggedTensor whose boundaries are offsets");
    return boundaries_;
  }

  // Per-row lengths.
  //
  // When the producer already encoded lengths -- a column whose metadata
  // carries BoundaryRepr::LENGTHS_* -- this hands back the stored buffer with
  // no arithmetic and no allocation, which is the point of letting the encoder
  // choose.  Otherwise it derives them from the cumulative offsets into a
  // FRESH buffer: boundaries_ is never rewritten, so repr() keeps describing
  // what is actually stored.
  //
  // `allocOptions` places the result (device, pinned memory); it forces a copy
  // even on the no-arithmetic path, since the stored buffer may not satisfy it.
  at::Tensor offsets_to_lengths(
      const std::optional<at::TensorOptions>& allocOptions =
          std::nullopt) const;

  // The raw boundary buffer, whichever representation repr() reports.  For
  // machinery that copies or measures the buffer without interpreting it (the
  // rebatch stream); prefer offsets() or offsets_to_lengths() elsewhere so the
  // representation is checked.
  const at::Tensor& boundaries() const {
    return boundaries_;
  }

  JaggedRepr repr() const {
    return repr_;
  }

  // Bring in the convenience cat(const TensorPtr&) from TensorBase —
  // without this, the cat(span) override below hides all base overloads.
  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override {
    A11_CHECK(!tensors.empty(), "cat requires at least one tensor");
    // Every input must carry the same kind of boundary; the result carries it
    // too.  Mixing them would silently concatenate offsets onto lengths.
    for (const auto& t : tensors) {
      const auto* other = as<const JaggedTensor>(t.get());
      A11_CHECK(
          other->repr() == repr_,
          "cat: all inputs must have the same boundary representation");
      A11_CHECK_EQ(
          boundaries_.dim(),
          other->boundaries().dim(),
          "cat: offset dimensionality must match (both 1D or both 2D)");
    }
    if (boundaries_.dim() == 1) {
      // N-way cat: collect all values and boundaries, then cat once.  Offsets
      // are cumulative, so each input's are shifted past the values already
      // emitted; lengths are per-row and concatenate as-is.
      std::vector<TensorPtr> allValues;
      std::vector<at::Tensor> allBoundaries;
      allValues.reserve(tensors.size() + 1);
      allBoundaries.reserve(tensors.size() + 1);

      allValues.push_back(values_);
      allBoundaries.push_back(boundaries_);
      int64_t shift = values_->batchSize();

      for (const auto& t : tensors) {
        const auto* other = as<const JaggedTensor>(t.get());
        allValues.push_back(other->values());
        // Not a ternary: the lengths branch would copy the boundary tensor,
        // where pushing it directly moves the shared_ptr-backed handle.
        if (repr_ == JaggedRepr::Offsets) {
          allBoundaries.push_back(other->boundaries() + shift);
        } else {
          allBoundaries.push_back(other->boundaries());
        }
        shift += other->values()->batchSize();
      }

      auto catValues = allValues[0]->cat(
          std::span<const TensorPtr>(allValues).subspan(1), options);
      auto catBoundaries =
          catWithOptions(allBoundaries, 0, options.tensorOptions);

      return std::make_shared<JaggedTensor>(
          as<const JaggedShape>(shape()),
          std::move(catValues),
          std::move(catBoundaries),
          repr_);
    }
    // 2D multi-feature N-way cat repacks the feature-major value ranges.
    // catMany derives those ranges from either cumulative offsets or lengths.
    return catMany(*this, tensors, options);
  }

  TensorPtr slice(int64_t start, int64_t length) const override;

  at::Tensor collate() const override {
    A11_NYI("JaggedTensor::collate()");
  }

  // The representation travels with the buffer.  Without it the reader cannot
  // tell offsets from lengths and would have to guess, which is how the
  // pre-JaggedRepr code ended up converting on the consumer side.  Readers
  // older than this field see a 3-element tuple; see tensorFromIValueImpl.
  std::string_view serializationTag() const override {
    return kJaggedTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override;

  std::vector<uint64_t> hashRows() const override;

  c10::IValue toIValue() const override {
    return c10::ivalue::Tuple::create({
        serializationTag(),
        values_->toIValue(),
        boundaries_,
        static_cast<int64_t>(repr_),
    });
  }

  std::string toString() const override {
    return fmt::format(
        "JaggedTensor(batchSize={}, numFeatures={}, values={})",
        batchSize(),
        numFeatures(),
        values_->toString());
  }

  int64_t estimatedMemorySize() const override {
    return values_->estimatedMemorySize() +
        static_cast<int64_t>(boundaries_.nbytes());
  }

 private:
  // Returns a 2D view of boundaries_. Zero-copy for both 1D and 2D.
  at::Tensor offsets2D() const {
    return boundaries_.dim() == 1 ? boundaries_.unsqueeze(0) : boundaries_;
  }

  // Returns {F} tensor of per-feature end boundaries in the flat values tensor.
  // For feature f, the end is offsets[f+1][0]; for the last feature, it's
  // totalValues.
  static at::Tensor featureEndOffsets(
      const at::Tensor& offs2D,
      int64_t totalValues) {
    auto numFeat = offs2D.size(0);
    if (numFeat == 0) {
      // Preserve the feature dimension for {0, B} offsets. Returning the
      // single totalValues boundary here would incorrectly turn zero features
      // into one during offsets-to-lengths, cat, and slice calculations.
      return at::empty({0}, offs2D.options());
    }
    if (numFeat == 1) {
      return at::tensor({totalValues}, offs2D.options());
    }
    if (offs2D.size(1) == 0) {
      return at::zeros({numFeat}, offs2D.options());
    }
    return at::cat(
        {offs2D.slice(0, 1).select(1, 0),
         at::tensor({totalValues}, offs2D.options())});
  }

  static TensorPtr catMany(
      const JaggedTensor& first,
      std::span<const TensorPtr> rest,
      const TensorCatOptions& options);

  void validate() const {
    A11_CHECK(values_, "Values must not be null");
    A11_CHECK(
        boundaries_.dim() == 1 || boundaries_.dim() == 2,
        "Offsets tensor must be 1D or 2D, got {}D",
        boundaries_.dim());
    A11_CHECK(
        boundaries_.scalar_type() == at::kInt ||
            boundaries_.scalar_type() == at::kLong,
        "Offsets tensor must be int32 or int64, got {}",
        fmt::underlying(boundaries_.scalar_type()));

    // For 2D offsets, validate packed contiguous layout: each feature's
    // values must occupy a contiguous, non-overlapping range in the flat
    // values tensor, ordered by feature index. This is required because
    // slice() and catMany() use offsets[f+1][0] as the end boundary for
    // feature f's values — violating this produces wrong slices silently.
    // The invariant applies only to cumulative offsets.  A Lengths buffer
    // stores per-row counts without cross-feature ordering; slice()/cat()
    // interpret those counts directly, so skip the offsets-layout check for it.
    if (repr_ == JaggedRepr::Offsets && boundaries_.dim() == 2 &&
        boundaries_.size(1) > 0) {
      const auto numFeat = boundaries_.size(0);
      const auto batch = boundaries_.size(1);
      if (numFeat > 1) {
        // The start of feature f+1 must be >= the last offset of feature f.
        // Since offsets are cumulative within a feature, the "end" of feature f
        // for its last batch element is bounded by offsets[f+1][0]. Check the
        // whole invariant with a single vectorized comparison (fast path),
        // falling back to a per-feature accessor scan only on failure to
        // produce the precise error message.
        const auto starts =
            boundaries_.select(1, 0).slice(0, 1, numFeat); // feature f+1 start
        const auto ends = boundaries_.select(1, batch - 1)
                              .slice(0, 0, numFeat - 1); // feat f end
        if (!(starts >= ends).all().item<bool>()) {
          const auto startsCpu = starts.to(at::kLong).cpu().contiguous();
          const auto endsCpu = ends.to(at::kLong).cpu().contiguous();
          const auto startsAcc = startsCpu.accessor<int64_t, 1>();
          const auto endsAcc = endsCpu.accessor<int64_t, 1>();
          for (int64_t f = 0; f + 1 < numFeat; f++) {
            A11_CHECK(
                startsAcc[f] >= endsAcc[f],
                "2D offsets: feature {} end ({}) exceeds feature {} start ({})",
                f,
                endsAcc[f],
                f + 1,
                startsAcc[f]);
          }
        }
      }
    }
  }

  TensorPtr values_;
  at::Tensor boundaries_;
  // Whether boundaries_ holds cumulative offsets or per-row lengths.  Fixed at
  // construction: the producer chooses the representation and nothing mutates
  // it afterwards.
  const JaggedRepr repr_{JaggedRepr::Offsets};
};

} // namespace facebook::a11
