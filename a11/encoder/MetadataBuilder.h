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

#include <map>
#include <optional>

#include <folly/container/F14Map.h>
#include <string>
#include <vector>

#include "a11/Exceptions.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"

namespace facebook::a11::encoder {

// Fluent builders for a11 encoder metadata (TensorEncoderMetadata.thrift).
//
// Constructing encoder metadata from raw thrift types requires creating inner
// structs, setting fields one-by-one, then wrapping them in the ColumnMetadata
// union — typically 5-12 lines per column. These builders reduce that to a
// single chained composable expression while preserving thrift defaults.
//
// Each builder is single-use: build() may only be called once.
//
// Examples:
//
//   // Dense column with feature IDs in column-major layout:
//   auto col = DenseFeature()
//       .combinedOutput()
//       .featureIds({10, 20, 30})
//       .columnMajor()
//       .build();
//
//   // Jagged flat with dict format:
//   auto col = JaggedFeature()
//       .dictOutput()
//       .featureIds({100, 200})
//       .valueEncoding(DenseFeature())
//       .build();
//
//   // Jagged nested (event) with scalar inner values:
//   auto col = JaggedFeature()
//       .combinedOutput()
//       .valueEncoding(
//           JaggedFeature()
//               .valueEncoding(DenseFeature().noMask()))
//       .build();
//
//   // Full encoding metadata composing multiple columns:
//   auto meta = EncodingMetadata()
//       .addColumn("dense", DenseFeature()
//           .featureIds({1, 2, 3})
//           .columnMajor()
//           .build())
//       .addColumn("jagged", JaggedFeature()
//           .valueEncoding(DenseFeature().weighted().skipNulls())
//           .build())
//       .build();

/// CRTP base for feature builders that produce ColumnMetadata.
///
/// Provides the common outputFormat/featureIds fluent setters and build()
/// logic. Derived classes store the encoding-specific metadata and implement
/// setEncoding() to write it into the ColumnMetadata. Do not instantiate
/// this class directly.
template <typename Derived>
class FeatureBuilderBase {
 public:
  Derived& outputFormat(FeatureOutputFormat f) {
    outputFormat_ = f;
    return self();
  }

  Derived& featureIds(std::vector<int64_t> ids) {
    featureIds_ = std::move(ids);
    return self();
  }

  /// Sets the descriptor->id map for inputs whose ROW child names are not
  /// integer feature-id strings (e.g. descriptor strings). See
  /// ColumnMetadata.featureNameToId in TensorEncoderMetadata.thrift.
  Derived& featureNameToId(
      std::initializer_list<std::pair<std::string_view, int64_t>> nameToId) {
    folly::F14FastMap<std::string, int64_t> resolved;
    for (const auto& [name, id] : nameToId) {
      resolved.emplace(name, id);
    }
    featureNameToId_ = std::move(resolved);
    return self();
  }

  Derived& dictOutput() {
    return outputFormat(FeatureOutputFormat::DICT);
  }
  Derived& singleOutput() {
    return outputFormat(FeatureOutputFormat::SINGLE);
  }
  Derived& combinedOutput() {
    return outputFormat(FeatureOutputFormat::COMBINED);
  }
  Derived& listOutput() {
    return outputFormat(FeatureOutputFormat::LIST);
  }

  bool hasExplicitOutputFormat() const {
    return outputFormat_.has_value();
  }
  bool hasExplicitFeatureIds() const {
    return featureIds_.has_value();
  }
  bool hasExplicitFeatureNameToId() const {
    return featureNameToId_.has_value();
  }

  ColumnMetadata build() {
    A11_CHECK(!built_, "build() called more than once");
    built_ = true;
    ColumnMetadata col;
    col.outputFormat() = outputFormat_.value_or(FeatureOutputFormat::SINGLE);
    if (featureIds_.has_value()) {
      col.featureIds() = std::move(*featureIds_);
    }
    if (featureNameToId_.has_value()) {
      col.featureNameToId() = std::move(*featureNameToId_);
    }
    self().setEncoding(col);
    return col;
  }

 private:
  Derived& self() {
    return static_cast<Derived&>(*this);
  }

  std::optional<FeatureOutputFormat> outputFormat_;
  std::optional<std::vector<int64_t>> featureIds_;
  std::optional<folly::F14FastMap<std::string, int64_t>> featureNameToId_;
  bool built_ = false;
};

/// Builds a DenseFeatureMetadata wrapped in a ColumnMetadata.
/// Defaults to SINGLE outputFormat. Use combinedOutput() or dictOutput()
/// for multi-feature inputs.
class DenseFeature : public FeatureBuilderBase<DenseFeature> {
 public:
  DenseFeature& columnMajor(bool v = true) {
    meta_.isColumnMajor() = v;
    return *this;
  }

  DenseFeature& nullHandling(NullHandling nh) {
    meta_.nullHandling() = nh;
    return *this;
  }

  DenseFeature& addMask() {
    return nullHandling(NullHandling::ADD_MASK);
  }

  DenseFeature& noMask() {
    return nullHandling(NullHandling::NO_MASK);
  }

  DenseFeature& skipNulls() {
    return nullHandling(NullHandling::SKIP);
  }

  DenseFeature& featureType(DenseFeatureType t) {
    meta_.featureType() = t;
    return *this;
  }

  DenseFeature& valueType(TensorDtype dtype) {
    meta_.valueType() = dtype;
    return *this;
  }

  DenseFeature& embedding() {
    return featureType(DenseFeatureType::EMBEDDING);
  }

  DenseFeature& embedding(TensorDtype dtype) {
    return embedding().valueType(dtype);
  }

  DenseFeature& weighted() {
    return featureType(DenseFeatureType::WEIGHTED);
  }

 private:
  friend class FeatureBuilderBase<DenseFeature>;
  void setEncoding(ColumnMetadata& col) {
    col.encoding()->set_dense(std::move(meta_));
  }

  DenseFeatureMetadata meta_;
};

/// Writes `repr` onto every level of a jagged chain.
///
/// The representation belongs to the COLUMN, but a nested encoding is a chain
/// of JaggedFeatureMetadata -- so each level carries the same value and can be
/// read on its own, instead of the encoder threading the outermost's choice
/// down its call stack past levels that hold nothing.
inline void stampBoundaryRepr(JaggedFeatureMetadata& meta, BoundaryRepr repr) {
  meta.boundaryRepr() = repr;
  if (meta.valueEncoding().has_value() &&
      meta.valueEncoding()->getType() == FeatureValueEncoding::Type::jagged) {
    stampBoundaryRepr(*meta.valueEncoding()->jagged_ref(), repr);
  }
}

/// Writes `repr` onto a built column's jagged chain, for a producer that
/// decides the representation after the fluent builders have run.  A column
/// with no jagged encoding has no boundaries to describe, so asking for
/// LENGTHS there is a bug rather than a no-op.
inline void setColumnBoundaryRepr(ColumnMetadata& col, BoundaryRepr repr) {
  if (col.encoding()->getType() == FeatureValueEncoding::Type::jagged) {
    stampBoundaryRepr(*col.encoding()->jagged_ref(), repr);
    return;
  }
  A11_CHECK(
      repr == BoundaryRepr::OFFSETS,
      "boundaryRepr=LENGTHS on a column whose encoding is not jagged");
}

/// Writes `type` onto a built column's top-level jagged encoding, for a
/// producer that decides it after the fluent builders have run.  Only a flat
/// COMBINED column whose valueEncoding is dense SCALAR or WEIGHTED with SKIP
/// null handling encodes to a KeyedJaggedTensor and reads it, so SCHEMA on any
/// other shape is a bug rather than a no-op.  There is no fluent setter: the
/// builders' setters run in any order, so a setter could not check the shape.
/// See JaggedFeatureMetadata.indexType.
inline void setColumnKjtIndexType(ColumnMetadata& col, KjtIndexType type) {
  const bool isJagged =
      col.encoding()->getType() == FeatureValueEncoding::Type::jagged;
  if (type == KjtIndexType::INT64) {
    if (isJagged) {
      col.encoding()->jagged_ref()->indexType() = type;
    }
    return;
  }
  A11_CHECK(
      isJagged, "indexType=SCHEMA on a column whose encoding is not jagged");
  auto& jagged = *col.encoding()->jagged_ref();
  A11_CHECK(
      *col.outputFormat() == FeatureOutputFormat::COMBINED,
      "indexType=SCHEMA requires COMBINED output, got outputFormat {}",
      static_cast<int>(*col.outputFormat()));
  A11_CHECK(
      jagged.valueEncoding().has_value() &&
          jagged.valueEncoding()->getType() ==
              FeatureValueEncoding::Type::dense,
      "indexType=SCHEMA requires a dense valueEncoding; a nested or bitmask "
      "jagged column does not encode to a flat KeyedJaggedTensor");
  const auto& dense = *jagged.valueEncoding()->dense();
  A11_CHECK(
      *dense.featureType() == DenseFeatureType::SCALAR ||
          *dense.featureType() == DenseFeatureType::WEIGHTED,
      "indexType=SCHEMA requires a SCALAR or WEIGHTED valueEncoding, got "
      "featureType {}",
      static_cast<int>(*dense.featureType()));
  A11_CHECK(
      *dense.nullHandling() == NullHandling::SKIP,
      "indexType=SCHEMA requires SKIP null handling, got nullHandling {}",
      static_cast<int>(*dense.nullHandling()));
  jagged.indexType() = type;
}

/// Builds a JaggedFeatureMetadata wrapped in a ColumnMetadata.
///
/// valueEncoding is mandatory and determines the nesting level:
///   dense valueEncoding  → flat (single level of offsets).
///   jagged valueEncoding → nested/event (two levels of offsets).
class JaggedFeature : public FeatureBuilderBase<JaggedFeature> {
 public:
  JaggedFeature& maskShortFeatures(bool v = true) {
    meta_.maskShortFeatures() = v;
    return *this;
  }

  JaggedFeature& deduplicateFeatureIds(std::vector<int64_t> ids) {
    meta_.deduplicateFeatureIds() = std::move(ids);
    return *this;
  }

  /// What this column's boundary buffers hold, at every level of the chain.
  /// Set it from the sink the column unwraps to, so the encoder writes that
  /// buffer directly.  build() stamps it onto every nested level, so each one
  /// answers for itself.  See JaggedFeatureMetadata.boundaryRepr.
  JaggedFeature& boundaryRepr(BoundaryRepr repr) {
    meta_.boundaryRepr() = repr;
    return *this;
  }

  /// Cumulative row boundaries (the default).
  JaggedFeature& offsets() {
    return boundaryRepr(BoundaryRepr::OFFSETS);
  }

  /// Per-row counts, at every jagged level of this column.
  JaggedFeature& lengths() {
    return boundaryRepr(BoundaryRepr::LENGTHS);
  }

  JaggedFeature& listOutput() {
    return outputFormat(FeatureOutputFormat::LIST);
  }

  template <typename Builder>
  JaggedFeature& valueEncoding(Builder builder) {
    A11_CHECK(
        !builder.hasExplicitOutputFormat(),
        "nested valueEncoding must not set outputFormat");
    A11_CHECK(
        !builder.hasExplicitFeatureIds(),
        "nested valueEncoding must not set featureIds");
    A11_CHECK(
        !builder.hasExplicitFeatureNameToId(),
        "nested valueEncoding must not set featureNameToId");
    auto col = builder.build();
    // The outermost jagged owns every level of the chain and build() stamps its
    // choice down, so a repr set here would just be overwritten.  Reject it
    // rather than let it read as if it applied.
    if (col.encoding()->getType() == FeatureValueEncoding::Type::jagged) {
      A11_CHECK(
          *col.encoding()->jagged()->boundaryRepr() == BoundaryRepr::OFFSETS,
          "nested valueEncoding must not set boundaryRepr; set it on the "
          "outermost jagged column");
    }
    meta_.valueEncoding() = std::move(*col.encoding());
    return *this;
  }

 private:
  friend class FeatureBuilderBase<JaggedFeature>;
  void setEncoding(ColumnMetadata& col) {
    A11_CHECK(
        meta_.valueEncoding().has_value(),
        "JaggedFeature requires valueEncoding to be set");
    // Stamped here rather than in boundaryRepr(): the fluent setters accept any
    // order, so valueEncoding() may already have run when the repr is chosen.
    stampBoundaryRepr(meta_, *meta_.boundaryRepr());

    col.encoding()->set_jagged(std::move(meta_));
  }

  JaggedFeatureMetadata meta_;
};

/// Builds a FeatureGroupMetadata wrapped in a ColumnMetadata union.
class FeatureGroup {
 public:
  FeatureGroup& addFeature(int64_t featureId, ColumnMetadata inner) {
    FeatureGroupElementMetadata elem;
    elem.featureId() = featureId;
    elem.metadata() = std::move(inner);
    meta_.features()->push_back(std::move(elem));
    return *this;
  }

  // A group sets neither an output format nor feature ids of its own; its
  // elements name the features. Lets JaggedFeature::valueEncoding() take one.
  bool hasExplicitOutputFormat() const {
    return false;
  }
  bool hasExplicitFeatureIds() const {
    return false;
  }
  bool hasExplicitFeatureNameToId() const {
    return false;
  }

  ColumnMetadata build() {
    A11_CHECK(!built_, "FeatureGroup::build() called more than once");
    built_ = true;
    ColumnMetadata col;
    // No column-level boundaryRepr: a feature group's elements can disagree,
    // so each addFeature() metadata carries its own and the encoder reads them
    // per element.
    col.encoding()->set_group(std::move(meta_));
    return col;
  }

 private:
  FeatureGroupMetadata meta_;
  bool built_ = false;
};

/// Builds a GenericNonTensorMetadata wrapped in a ColumnMetadata.
/// Defaults to SINGLE outputFormat. VARCHAR inputs become string IValues.
/// DICT and LIST outputs require explicit featureIds and accept MAP<int, V> or
/// a flat ROW of V children, V a VARCHAR or an ARRAY<VARCHAR> (one list of
/// optional strings per row), producing one GenericNonTensor per feature in
/// metadata order. SINGLE with exactly one featureId reads that feature the
/// same way and produces its GenericNonTensor alone.
class GenericFeature : public FeatureBuilderBase<GenericFeature> {
 private:
  friend class FeatureBuilderBase<GenericFeature>;
  void setEncoding(ColumnMetadata& col) {
    col.encoding()->set_generic_non_tensor(std::move(meta_));
  }

  GenericNonTensorMetadata meta_;
};

/// Builds a BitmaskFeatureMetadata.  Only valid as the valueEncoding of a
/// COMBINED JaggedFeature; see BitmaskFeatureMetadata in
/// TensorEncoderMetadata.thrift.
class BitmaskFeature : public FeatureBuilderBase<BitmaskFeature> {
 private:
  friend class FeatureBuilderBase<BitmaskFeature>;
  void setEncoding(ColumnMetadata& col) {
    col.encoding()->set_bitmask(BitmaskFeatureMetadata{});
  }
};

/// Builds a WeightedStringFeatureMetadata. Only valid as the valueEncoding
/// of a JaggedFeature; see WeightedStringFeatureMetadata in
/// TensorEncoderMetadata.thrift.
class WeightedStringFeature : public FeatureBuilderBase<WeightedStringFeature> {
 private:
  friend class FeatureBuilderBase<WeightedStringFeature>;
  void setEncoding(ColumnMetadata& col) {
    col.encoding()->set_weighted_string(WeightedStringFeatureMetadata{});
  }
};

/// Builds a synthesized GenericNonTensor pass-through encoding. Pass-through
/// columns always preserve one complete input value per row and do not support
/// feature selectors or a configurable output layout; output is fixed to
/// SINGLE.
class PassthroughFeature {
 public:
  ColumnMetadata build() {
    A11_CHECK(!built_, "PassthroughFeature::build() called more than once");
    built_ = true;
    ColumnMetadata col;
    col.encoding()->set_passthrough(PassthroughMetadata{});
    return col;
  }

 private:
  bool built_ = false;
};

/// Builds a TensorEncodingMetadata mapping column names to ColumnMetadata.
class EncodingMetadata {
 public:
  EncodingMetadata& addColumn(std::string name, ColumnMetadata col) {
    meta_.columns()->emplace(std::move(name), std::move(col));
    return *this;
  }

  TensorEncodingMetadata build() {
    A11_CHECK(!built_, "EncodingMetadata::build() called more than once");
    built_ = true;
    return std::move(meta_);
  }

 private:
  TensorEncodingMetadata meta_;
  bool built_ = false;
};

} // namespace facebook::a11::encoder
