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

#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include <c10/core/ScalarType.h>

#include "a11/Exceptions.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureKeyIndex.h"
#include "a11/encoder/InputStream.h"
#include "velox/type/Type.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {

/// Where a requested feature the ROW lacks takes its element type from. Each
/// encoding keeps the rule its encode() has.
enum class MissingFeatureType {
  /// The ROW's ARRAY children, whose element types must agree; float when it
  /// has none.
  kAgreed,
  /// The first requested ARRAY child, else the ROW's first ARRAY child; an
  /// error when it has none. A MAP child, for its key and weight types, when
  /// the arrays are a MAP's keys weighted by its values.
  kFirstArray,
  /// The same, but float when the ROW has no ARRAY child.
  kFirstArrayElseFloat,
  /// The ROW's first child's type; only for scalar features, the child being
  /// scalar too.
  kFirstChild,
  /// Float, whatever the ROW holds.
  kFloat,
  /// None: a requested feature the ROW lacks is an error.
  kRejected,
};

/// What a feature is: an ARRAY, a single value per row, a single OPAQUE
/// payload per row, which the encoder registered for its type reads, or a ROW,
/// read as its own input stream. A binding's features are all `rules.values`,
/// except a ROW child that is OPAQUE where `rules.opaqueChildren` allows it.
enum class FeatureValues : uint8_t { kArrays, kScalars, kOpaque, kRows };

/// Whether an ARRAY feature's elements carry weights: none; for a MAP read as
/// arrays of its keys, its values (ArrayInputStream::weights()); or pairs, a
/// MAP's or an ARRAY<ROW<K, V>>'s, whose second fields weigh the first.
enum class ArrayWeights { kNone, kMapValues, kPairs };

/// What an ARRAY feature's elements are: scalars, or arrays, an EVENT feature's
/// events (ArrayInputStream::getElementArrays()), whose own elements give the
/// feature's element type.
enum class ArrayElements { kScalars, kArrays };

/// What happens to a ROW child whose name is not a feature id, when the column
/// lists its ids: skipped, as no id can select it, or rejected, so a misnamed
/// column fails rather than encoding its features as missing.
enum class NonFeatureChildren { kSkipped, kRejected };

/// What a ROW binding does with an id the column lists more than once: each
/// listing reads the id's child, or only the last does and earlier ones read as
/// missing. A MAP binding is always last-wins, whatever its rules say: its
/// key-to-feature map keeps an id's last listing (FeatureKeyIndex).
enum class DuplicateFeatureIds { kEachRead, kLastWins };

/// Whether a ROW child may carry its feature as an OPAQUE payload, named after
/// the feature like any other child.
enum class OpaqueChildren { kRejected, kAllowed };

/// What a MAP binding does with a key repeated within one map: rejected, or
/// each entry read, so the feature reads every array it keys in that row.
enum class RepeatedKeys { kRejected, kEachRead };

/// The rules an encoding's encode() applies to its features, passed to every
/// shape so each encoding states them once (see bindEmbeddingFeatures).
struct FeatureBindingRules {
  /// What each feature is.
  FeatureValues values;
  /// Whether an ARRAY feature's elements carry weights.
  ArrayWeights weights;
  /// What an ARRAY feature's elements are.
  ArrayElements elements;
  /// Where a requested feature a ROW lacks takes its types from.
  MissingFeatureType missingType;
  /// What happens to a ROW child that is not named for a feature.
  NonFeatureChildren nonFeatureChildren;
  /// What a ROW binding does with an id the column lists more than once; a MAP
  /// binding is always kLastWins.
  DuplicateFeatureIds duplicateIds;
  /// Whether a ROW child may be OPAQUE (kOpaque).
  OpaqueChildren opaqueChildren;
  /// What a MAP binding does with a key repeated within one map.
  RepeatedKeys repeatedKeys;
  /// Names the encoding in errors. A binding keeps its rules, so this must
  /// outlive it: a string literal.
  std::string_view context;
};

/// A column's features bound to one input shape: resolved against the
/// input type once, then each slice's arrays and rows for every feature, read
/// through input streams decoded once per input.
///
/// A streaming column is built in layers, top down:
///   - Its column encoder (RebatchEncoder.cpp) owns the output and, for a
///     column with features, the binding of its input's shape, built by a
///     bind*Features() overload when the column's type is known. A column
///     without features (a dense primitive, a single ARRAY, an OPAQUE column)
///     owns an input stream instead.
///   - The binding resolves the features, works out each feature's rows per
///     slice, and hands out each feature's reads. It owns the input stream it
///     reads through, and nothing else reads that stream.
///   - The input stream (InputStream.h) decodes its vector once per input and
///     builds the views kernels read. It knows nothing of features.
///   - A kernel reads views at rows.
///
/// A read is a view and where to read it: a scalar feature's values at the
/// slice (getView<T>(f, range)). An ARRAY feature is to be read the same way,
/// as the view of its arrays' flattened elements at each row's run of them
/// (getArrayElementsView<T>(f) at rows(f) in element positions), and a
/// weighted feature's weights as a view at the same positions. For now it hands
/// out the ARRAY's input stream instead (getArrayInputStream(f)), read at
/// rows(f) in array positions, as today's kernels take its decodes.
///
/// A ROW binds each feature to a child, a MAP to a key. Each shape is its own
/// class (RowFeatureBinding, MapFeatureBinding), and every shape has the same
/// members:
///   - beginInput(column): starts a new input, decoding it once for all of its
///     slices.
///   - beginSlice(range): works out each feature's rows in `range` of the
///     input.
///   - getArrayInputStream(f): feature f's arrays' input stream, or nullptr
///     when the input has none for it.
///   - rows(f): feature f's rows in the current slice.
/// A ROW binding reads a scalar or OPAQUE feature with getView<T>(f, range)
/// instead: its values in `range` of the input, all null when the input has
/// none for it. Each feature says what it is (featureValues(f)). A caller knows
/// its column's shape when it binds, so it binds and holds that shape's class,
/// and whatever encodes the features is a template over it, written once for
/// every shape.
class FeatureBinding {
 public:
  /// How many features there are.
  size_t numFeatures() const {
    return featureIds_.size();
  }

  /// Each feature's id, in output order: the keys of the DictTensor or
  /// ListTensor the features encode to.
  std::span<const int64_t> featureIds() const {
    return featureIds_;
  }

  /// Feature f's id.
  int64_t featureId(size_t f) const {
    return featureIds_[f];
  }

  /// Feature f's element type: an ARRAY's elements, or its arrays' elements
  /// under ArrayElements::kArrays, a MAP's keys, or a value's own. Undefined
  /// for an OPAQUE feature, whose types only its encoder knows.
  at::ScalarType scalarType(size_t f) const {
    return scalarTypes_[f];
  }

  /// What feature f is.
  FeatureValues featureValues(size_t f) const {
    return featureValues_[f];
  }

  /// Whether the features' arrays carry weights (`rules.weights`).
  bool weighted() const {
    return rules_.weights != ArrayWeights::kNone;
  }

  /// The type of the weights feature f's elements carry, a MAP's values; only
  /// when weighted().
  at::ScalarType weightType(size_t f) const {
    A11_CHECK(weighted(), "{} features carry no weights", rules_.context);
    return weightTypes_[f];
  }

 protected:
  explicit FeatureBinding(const FeatureBindingRules& rules) : rules_{rules} {}

  // Throws unless feature f is `expected`.
  void checkValues(size_t f, FeatureValues expected) const {
    if (featureValues_[f] != expected) {
      failValues(featureValues_[f], expected);
    }
  }

  [[noreturn]] void failValues(FeatureValues actual, FeatureValues expected)
      const;

  // Checks, in debug builds, that each per-feature vector has an entry for
  // every feature, and weightTypes_ only when weighted().
  void checkAligned() const;

  FeatureBindingRules rules_;
  // One entry per feature in each, in output order; weightTypes_ only when
  // weighted().
  std::vector<int64_t> featureIds_;
  std::vector<at::ScalarType> scalarTypes_;
  std::vector<FeatureValues> featureValues_;
  std::vector<at::ScalarType> weightTypes_;
};

/// A ROW with one child per feature: an ARRAY<T> per feature, or a MAP<K, V>
/// per feature read as arrays of its keys weighted by its values, read with
/// getArrayInputStream(f), or a scalar per feature, read with getView<T>(f,
/// range), per `rules.values` and `rules.weights`, and an OPAQUE child where
/// `rules.opaqueChildren` allows it, read with
/// getView<std::shared_ptr<void>>(f, range). Every feature shares the slice's
/// rows; a requested feature missing from the ROW reads as nothing, and takes
/// its types per `rules.missingType`.
class RowFeatureBinding : public FeatureBinding {
 public:
  RowFeatureBinding(
      velox::RowTypePtr rowType,
      const FeatureSelection& selection,
      const FeatureBindingRules& rules);

  /// Starts a new input. With listed ids, one whose ROW lists its children
  /// differently, in another order or with others missing, rebinds each
  /// feature to its child in it. Without, the features are the first ROW's
  /// children by position, so an input must list the same children in the same
  /// order: any other would read other children under them. Either way it must
  /// resolve the same feature ids, and a feature's element type stays the one
  /// it was first bound with: a child of another type is an error.
  void beginInput(const velox::BaseVector& column);

  /// Starts a new input read through `input`, a stream another binding's
  /// feature hands out (getRowInputStream()), as beginInput(column) does. Its
  /// slices are that binding's, so this one begins none. `input` must outlive
  /// the reads.
  void beginInput(RowInputStream& input);

  /// Works out the slice's rows; only for a binding that reads its own input.
  void beginSlice(VectorRange range);

  /// Feature f's arrays' input stream, or nullptr when the ROW lacks it; only
  /// for ARRAY features.
  ArrayInputStream* getArrayInputStream(size_t f) {
    checkValues(f, FeatureValues::kArrays);
    return childIndices_[f].has_value()
        ? &input().getChildArrays(*childIndices_[f])
        : nullptr;
  }

  /// Feature f's ROW's input stream, or nullptr when the ROW lacks it; only
  /// for ROW features. Its rows follow this binding's slices.
  RowInputStream* getRowInputStream(size_t f) {
    checkValues(f, FeatureValues::kRows);
    return childIndices_[f].has_value()
        ? &input().getChildRows(*childIndices_[f])
        : nullptr;
  }

  /// The current slice's rows, which every ARRAY feature shares; only for an
  /// ARRAY feature, as only a binding with one works out rows.
  RowRangesView rows(size_t f) const {
    checkValues(f, FeatureValues::kArrays);
    return input().rows();
  }

  /// Feature f's values in `range` of the input, as T, or all null when the
  /// ROW lacks it: a scalar feature's values, or an OPAQUE feature's payloads
  /// as std::shared_ptr<void>. The view is in the input's rows, merged with
  /// the mapping and nulls of the ROW and of any ROW above it. It lives until
  /// the next input, except that one of a `range` covering the whole input is
  /// built just for that read: it lives only until the next getView() or
  /// getViews() covering the whole input, so read it before taking another.
  template <typename T>
  SourceView<T> getView(size_t f, VectorRange range) {
    checkValues(
        f,
        std::is_same_v<T, std::shared_ptr<void>> ? FeatureValues::kOpaque
                                                 : FeatureValues::kScalars);
    if (!childIndices_[f].has_value()) {
      return SourceView<T>::allNull();
    }
    return input().getChildView<T>(*childIndices_[f], range);
  }

  /// Every scalar feature's view in `range`, indexed by feature: for a kernel
  /// that reads every feature together. Each is as getView()'s, in the input's
  /// rows, so a `range` of {1, 2} reads positions 1 and 2, and every present
  /// feature must be of type T, or this throws. A feature the ROW lacks reads
  /// all null. Views of a `range` covering the whole input all live until the
  /// next getView() or getViews() covering it; others until the next input.
  template <typename T>
  std::vector<SourceView<T>> getViews(VectorRange range) {
    for (size_t f = 0; f < childIndices_.size(); ++f) {
      checkValues(f, FeatureValues::kScalars);
    }
    return input().getChildViews<T>(range, childIndices_);
  }

  /// The type of feature f's child in the type the features are bound to, the
  /// current input's once one begins: for an OPAQUE feature, the type its
  /// encoder is registered under. Not for a feature the ROW lacks.
  const velox::Type& childType(size_t f) const {
    A11_CHECK(
        childIndices_.at(f).has_value(),
        "Feature {} is missing",
        featureIds_[f]);
    return *rowType_->childAt(*childIndices_[f]);
  }

 private:
  // Binds each feature to its child in `rowType`.
  void bind(const velox::RowType& rowType);

  // Rebinds the features to an input of `type` when it differs from the
  // bound one.
  void rebindTo(const velox::TypePtr& type);

  RowInputStream& input() {
    return borrowedInput_ != nullptr ? *borrowedInput_ : ownInput_;
  }

  const RowInputStream& input() const {
    return borrowedInput_ != nullptr ? *borrowedInput_ : ownInput_;
  }

  FeatureSelection selection_;
  // The type the features are bound to.
  velox::RowTypePtr rowType_;
  // Without listed ids, the first ROW's children, which every input lists.
  std::vector<std::string> childNames_;
  // The child each feature reads, or nullopt when the ROW lacks it.
  std::vector<std::optional<velox::column_index_t>> childIndices_;
  // Whether the features are bound, which a ROW without children leaves no
  // other trace of.
  bool bound_{false};
  // Whether any feature reads arrays or a ROW, which need the slice's rows.
  bool readsRows_{false};
  // The input read through: this binding's own, or another binding's feature's
  // when borrowed.
  RowInputStream ownInput_;
  RowInputStream* borrowedInput_{nullptr};
};

/// A MAP<int, ARRAY<T>>, a MAP<int, MAP<K, V>> or a MAP<int, T>, per
/// `rules.values` and `rules.weights`. With ARRAY or MAP values, every feature
/// reads the map's values as arrays, a MAP's of its keys weighted by its
/// values; its rows are the slice's entries with its key, from
/// collectPerFeatureRangesInto(), skipping null keys and values, and a key
/// repeated within a map is read or rejected per `rules.repeatedKeys`. With
/// scalar values, a scatter of the map's entries reads them whole: each entry's
/// key gives its feature (featureIndexByKey()).
class MapFeatureBinding : public FeatureBinding {
 public:
  /// A MAP's features are never missing, so it applies only `rules.values`,
  /// `rules.weights`, `rules.repeatedKeys` and `rules.context`. An id listed
  /// twice is last-wins, whatever `rules.duplicateIds` says.
  MapFeatureBinding(
      const velox::MapType& mapType,
      const FeatureSelection& selection,
      const FeatureBindingRules& rules);

  void beginInput(const velox::BaseVector& column);

  void beginSlice(VectorRange range);

  /// Feature f's arrays' input stream: the map's values, read at rows(f);
  /// only for ARRAY features.
  ArrayInputStream* getArrayInputStream(size_t f) {
    checkValues(f, FeatureValues::kArrays);
    return &input_.getValueArrays();
  }

  /// Feature f's entries in the current slice; only for ARRAY features, as a
  /// binding of scalar features works out no rows.
  RowRangesView rows(size_t f) const {
    checkValues(f, FeatureValues::kArrays);
    return featureRows_[f];
  }

  /// The column's input stream, whose decoded keys and values a scatter of its
  /// entries reads; only for scalar features. Like getArrayInputStream(), it
  /// becomes views once the kernels read views.
  const MapInputStream& getInputStream() const {
    if (rules_.values != FeatureValues::kScalars) {
      failValues(rules_.values, FeatureValues::kScalars);
    }
    return input_;
  }

  /// Each requested feature's index, by its key: the column a scatter writes
  /// an entry with that key to. Resolved once, when the binding is built.
  const FeatureKeyIndex& featureIndexByKey() const {
    return featureIdToIdx_;
  }

 private:
  velox::TypeKind keyKind_;
  FeatureKeyIndex featureIdToIdx_;

  MapInputStream input_;

  // Reset by beginSlice().
  std::vector<RowRanges> featureRows_;
};

/// The binding for a dense EMBEDDING column of `rowType`, a ROW of ARRAY
/// features, or of `mapType`, a MAP<int, ARRAY<T>>, with the rules its
/// encode() has: a missing feature takes the element type the ARRAY children
/// agree on (kAgreed), and no child may be OPAQUE.
RowFeatureBinding bindEmbeddingFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);
MapFeatureBinding bindEmbeddingFeatures(
    const velox::MapType& mapType,
    const FeatureSelection& selection);

/// The binding for a jagged column with an EMBEDDING leaf of `rowType`, a ROW
/// of ARRAY<ARRAY<T>> features, each row a list of candidates per feature,
/// with the rules its encode() has: a requested feature the ROW lacks is an
/// error (kRejected), and no child may be OPAQUE.
RowFeatureBinding bindEventEmbeddingFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);

/// The binding for a dense scalar column of `rowType`, a ROW of scalar
/// features, or of `mapType`, a MAP<int, T>, with the rules its encode() has:
/// a feature missing from a ROW takes its first child's type (kFirstChild), a
/// ROW child not named for a feature is rejected, and an id listed twice reads
/// only at its last listing, as on a MAP.
RowFeatureBinding bindDenseFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);
MapFeatureBinding bindDenseFeatures(
    const velox::MapType& mapType,
    const FeatureSelection& selection);

/// The binding for a flat jagged column of `rowType`, a ROW of ARRAY features,
/// or of `mapType`, a MAP<int, ARRAY<T>>, with the rules its encode() has: a
/// feature missing from a ROW takes the first requested ARRAY child's element
/// type (kFirstArray), a ROW child may be OPAQUE, and a key repeated within a
/// map reads each of its entries.
RowFeatureBinding bindJaggedFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);
MapFeatureBinding bindJaggedFeatures(
    const velox::MapType& mapType,
    const FeatureSelection& selection);

/// The binding for a flat weighted jagged column of `rowType`, a ROW of MAP
/// features, or of `mapType`, a MAP<int, MAP<K, V>>: each feature's maps read
/// as arrays of their keys, the ids, weighted by their values. With the rules
/// its encode() has: a feature missing from a ROW takes the first requested MAP
/// child's key and weight types (kFirstArray), a ROW child may be OPAQUE, and a
/// key repeated within a map reads each of its entries.
RowFeatureBinding bindJaggedWeightedFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);
MapFeatureBinding bindJaggedWeightedFeatures(
    const velox::MapType& mapType,
    const FeatureSelection& selection);

/// As bindJaggedWeightedFeatures(), for a weighted KeyedJaggedTensor column of
/// `rowType`, whose features may also be ARRAY<ROW<K, V>>, read as a MAP's
/// keys and values: a pair's own null leaves its fields to be read.
RowFeatureBinding bindKeyedJaggedWeightedFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);

/// The binding for a feature group of EVENT features over `rowType`, a ROW
/// with an ARRAY<ARRAY<T>> child per feature, each read as arrays of its
/// events, with the rules its encode() has: a ROW child may be OPAQUE, every
/// child must be named for a feature, and a feature missing from the ROW takes
/// the first requested ARRAY child's innermost element type, float when there
/// is none (kFirstArrayElseFloat).
RowFeatureBinding bindFeatureGroupEvents(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);

/// The binding for an EVENT COMBINED column over `rowType`, a ROW with an
/// ARRAY<ARRAY<T>> child per feature, each read as arrays of its events, with
/// the rules its encode() has: every feature present, as its output schema
/// requires, and no OPAQUE child, as COMBINED reads none.
RowFeatureBinding bindEventCombinedFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);

/// The binding for a grouped bitmask column's groups over `rowType`, a ROW
/// with a ROW child per group, each read as its own input stream
/// (getRowInputStream()), with the rules its encode() has: every requested
/// group present, and a child named for no group skipped.
RowFeatureBinding bindBitmaskGroups(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);

/// The binding for one bitmask group's features over `rowType`, a ROW with an
/// ARRAY or OPAQUE child per feature, with the rules its encode() has: every
/// requested feature present, and a child named for no feature skipped. A
/// grouped column's group reads all of its children, through its group's
/// stream.
RowFeatureBinding bindBitmaskFeatures(
    velox::RowTypePtr rowType,
    const FeatureSelection& selection);

/// The element type a feature missing from `rowType` takes under `rules`, as a
/// binding with them gives it, `childIndices` the column's requested children.
/// For a column encoded without its binding, whose missing features take the
/// same type.
at::ScalarType missingFeatureType(
    const velox::RowType& rowType,
    const std::vector<std::optional<velox::column_index_t>>& childIndices,
    const FeatureBindingRules& rules);

/// The rules a feature group element's child binds with, by the element's
/// `encoding`: an EVENT element's, as bindFeatureGroupEvents() binds them, or a
/// flat jagged element's, of dense values, which is float when missing.
const FeatureBindingRules& featureGroupElementRules(
    const encoder::FeatureValueEncoding& encoding);

} // namespace facebook::a11::detail
