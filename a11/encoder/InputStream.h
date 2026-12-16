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

#include <memory>
#include <optional>
#include <span>
#include <typeinfo>
#include <utility>
#include <vector>

#include "a11/Exceptions.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/SourceArena.h"
#include "a11/encoder/SourceView.h"
#include "a11/encoder/SourceViewAdapter.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::a11::detail {

// Input streams, one class per Velox container kind, nested as the vector is:
// InputStream for a leaf, ArrayInputStream, RowInputStream and MapInputStream.
// A stream decodes its vector once per input and builds the views kernels read;
// it knows nothing of features or metadata. Only its owner reads it: a feature
// binding (FeatureBinding.h), or a column encoder whose column has no features.

/// One input stream: the vector an input supplies for it, and the view a
/// kernel reads it through, built by the first slice that reads the stream and
/// reused by the input's later slices.
///
/// A rebatching encoder cuts one input into several output-sized slices. Each
/// slice reads a window of the same stream, so building its view -- unpacking a
/// bit-packed bool, expanding a constant, merging a parent's nulls -- happens
/// once per input here rather than once per slice.
///
/// LIFETIME: the stream borrows its vector rather than owning it, and the view
/// borrows that vector's buffers and this stream's arena. Both stay valid
/// until the next reset(), and only while the input is alive; a rebatching
/// encoder reads every slice of an input within the add() that brought it.
class InputStream {
 public:
  /// Starts a new input reading `vector`, which may be null when every view is
  /// built by a supplied builder. Drops the previous input's view; the arena
  /// keeps its buffers for the next materialized stream.
  void reset(const velox::BaseVector* vector) {
    vector_ = vector;
    type_ = nullptr;
    arena_.reset();
  }

  const velox::BaseVector& vector() const {
    A11_CHECK(vector_ != nullptr, "InputStream read without an input");
    return *vector_;
  }

  /// The view over the whole stream, decoded from this stream's vector.
  template <typename T>
  SourceView<T> getView() {
    return getView<T>([&](SourceArena& arena) {
      velox::DecodedVector decoded(vector());
      return sourceViewFromDecoded<T>(decoded, vector_->size(), arena);
    });
  }

  /// The view over the whole stream, built with `build(arena)` for a stream
  /// that is not one vector: a ROW child's view merges in its parent's nulls
  /// and mapping. `build` returns a SourceView<T> and allocates any stream it
  /// materializes from `arena`. The first call after reset() builds; later
  /// calls return the same view.
  template <typename T, typename TBuild>
  SourceView<T> getView(TBuild&& build) {
    if (type_ == nullptr) {
      view_ = std::forward<TBuild>(build)(arena_);
      type_ = &typeid(T);
    }
    A11_CHECK(*type_ == typeid(T), "InputStream view built for another type");
    return SourceView<T>(view_);
  }

 private:
  const velox::BaseVector* vector_{nullptr};
  SourceViewBase view_;
  // The element type `view_` was built as, so it is never read back as another
  // of the same width; null until built. Not `view_`'s values, which an
  // all-null view legitimately leaves null.
  const std::type_info* type_{nullptr};
  SourceArena arena_;
};

/// One ARRAY input's decodes, made once per input and shared by every slice of
/// it: the array itself, and a view of its elements. A MAP reads the same way,
/// as arrays of its keys, its values the keys' weights (hasWeights()): Velox
/// lays both out as offsets and sizes over their entries (ArrayVectorBase). So
/// does an ARRAY of ROW<K, V> pairs, by its pairs' fields; a pair's own null
/// leaves its fields to be read.
class ArrayInputStream {
 public:
  ArrayInputStream() = default;

  explicit ArrayInputStream(const velox::BaseVector& array) {
    reset(array);
  }

  /// Starts a new input reading `array`, an ARRAY or MAP vector, possibly
  /// wrapped: decodes it and, for a MAP, its weights; its elements decode on
  /// first read. The decoders keep their buffers for this input.
  void reset(const velox::BaseVector& array) {
    // Decode the array: its rows' nulls and mapping onto the vector underneath.
    array_ = &array;
    decoded_.decode(array);

    // Its elements, an ARRAY's own or a MAP's keys, and a MAP's values as
    // their weights. Told apart by type kind: a dynamic_cast that fails, as
    // as<MapVector>() does on every ARRAY, walks the class tree comparing
    // type names.
    const auto* base = decoded_.base();
    const velox::BaseVector* weightsVector = nullptr;
    if (base->typeKind() == velox::TypeKind::MAP) {
      const auto* map = base->asUnchecked<velox::MapVector>();
      base_ = map;
      elementsVector_ = map->mapKeys().get();
      weightsVector = map->mapValues().get();
    } else {
      A11_CHECK(
          base->typeKind() == velox::TypeKind::ARRAY,
          "ArrayInputStream requires an ARRAY or MAP vector, got: {}",
          base->type()->toString());
      const auto* arrayVector = base->asUnchecked<velox::ArrayVector>();
      base_ = arrayVector;
      elementsVector_ = arrayVector->elements().get();

      // Pairs: their first fields weighted by their second.
      if (elementsVector_->typeKind() == velox::TypeKind::ROW) {
        const auto* pairs = elementsVector_->asChecked<velox::RowVector>();
        A11_CHECK_GE(pairs->childrenSize(), 2, "pairs need two fields");
        elementsVector_ = pairs->childAt(0).get();
        weightsVector = pairs->childAt(1).get();
      }
    }

    // The elements decode, and their view and their arrays build, on first
    // read; decode the weights.
    elementsDecoded_ = false;
    elementArraysDecoded_ = false;
    elementsStream_.reset(elementsVector_);
    hasWeights_ = weightsVector != nullptr;
    if (hasWeights_) {
      weights_.decode(*weightsVector);
    }
    weightedEntriesHaveNulls_.reset();

    // Cached rather than asked per slice: hasNulls() scans for the first null
    // and rescans on every call when there is one.
    hasNulls_ = decoded_.hasNulls();
  }

  /// The array's decode: its rows' nulls and their mapping onto the ArrayVector
  /// or MapVector underneath.
  const velox::DecodedVector& decoded() const {
    checkInput();
    return decoded_;
  }

  bool hasNulls() const {
    checkInput();
    return hasNulls_;
  }

  /// The ArrayVector or MapVector the decode maps onto: its offsets and sizes,
  /// indexed by the decode's indices.
  const velox::ArrayVectorBase& base() const {
    checkInput();
    return *base_;
  }

  /// The decode of the elements, an ARRAY's own or a MAP's keys, indexed by
  /// element, for a reader that copies through the decode rather than
  /// elementsView(). Non-const: DecodedVector::hasNulls() caches what it
  /// scans.
  velox::DecodedVector& elements() {
    checkInput();
    if (!elementsDecoded_) {
      elements_.decode(*elementsVector_);
      elementsDecoded_ = true;
    }
    return elements_;
  }

  /// The elements read as arrays, for ARRAY elements: an ARRAY<ARRAY<T>>'s
  /// inner arrays, decoded by the first slice that reads them and kept for the
  /// input's later slices.
  ArrayInputStream& getElementArrays() {
    checkInput();
    if (!elementArraysDecoded_) {
      // Built on the first read ever, and reset for each input after that, so
      // its decoders keep their buffers.
      if (elementArrays_ == nullptr) {
        elementArrays_ = std::make_unique<ArrayInputStream>();
      }
      elementArrays_->reset(*elementsVector_);
      elementArraysDecoded_ = true;
    }
    return *elementArrays_;
  }

  /// Whether each element carries a weight: a MAP's values.
  bool hasWeights() const {
    checkInput();
    return hasWeights_;
  }

  /// The decode of the weights, indexed by element as the elements are; only
  /// when hasWeights(). Non-const for the same reason as elements().
  velox::DecodedVector& weights() {
    checkInput();
    A11_CHECK(hasWeights_, "ArrayInputStream input has no weights");
    return weights_;
  }

  /// Whether any element or its weight is null, an entry a weighted kernel
  /// skips; only when hasWeights(). Scanned on the first call after reset()
  /// and kept for the input's later slices, as a MAP's features all read the
  /// same entries.
  bool weightedEntriesHaveNulls() {
    if (!weightedEntriesHaveNulls_.has_value()) {
      weightedEntriesHaveNulls_ = weights().hasNulls() || elements().hasNulls();
    }
    return *weightedEntriesHaveNulls_;
  }

  /// The view of the elements as T, indexed by element, built on the first call
  /// after reset() and shared by later ones.
  template <typename T>
  SourceView<T> elementsView() {
    checkInput();
    return elementsStream_.getView<T>([&](SourceArena& arena) {
      return sourceViewFromDecoded<T>(
          elements(), elementsVector_->size(), arena);
    });
  }

 private:
  void checkInput() const {
    A11_CHECK(array_ != nullptr, "ArrayInputStream read without an input");
  }

  const velox::BaseVector* array_{nullptr};
  velox::DecodedVector decoded_;
  bool hasNulls_{false};
  const velox::ArrayVectorBase* base_{nullptr};
  const velox::BaseVector* elementsVector_{nullptr};
  velox::DecodedVector elements_;
  bool elementsDecoded_{false};
  InputStream elementsStream_;
  // Only readers of ARRAY elements as arrays build one: a pointer, as a class
  // cannot hold itself.
  std::unique_ptr<ArrayInputStream> elementArrays_;
  bool elementArraysDecoded_{false};
  bool hasWeights_{false};
  velox::DecodedVector weights_;
  // Reset by reset(); see weightedEntriesHaveNulls().
  std::optional<bool> weightedEntriesHaveNulls_;
};

/// A ROW column's input: the ROW vector, its decode, and its children's
/// streams, all built once per input rather than once per slice.
///
/// The ROW's mapping and nulls apply to each child's top level: a null ROW row
/// is a null value of a leaf child and a null array of an ARRAY child, whose
/// elements stay the child's own. A leaf child gets that merged into its view
/// (getChildView), since a kernel reads one value per row positionally. An
/// ARRAY child gets it as the slice's rows (rows()), which every ARRAY child
/// shares and reads through its own decode, rather than a composed index per
/// child. A ROW child gets it as its own stream's rows (getChildRows()), and
/// that stream's leaf children get every ROW level's merged into theirs.
///
/// LIFETIME: as InputStream -- borrowed from the input, valid until the next
/// reset().
class RowInputStream {
 public:
  RowInputStream() = default;

  explicit RowInputStream(const velox::BaseVector& row) {
    reset(row);
  }

  /// Starts a new input reading `row`, a ROW vector, possibly wrapped: decodes
  /// it and hands each child stream its vector. Drops the previous input's
  /// child views; the decoder and arenas keep their buffers for this input.
  void reset(const velox::BaseVector& row) {
    row_ = &row;
    decoded_.decode(row);
    // Cached rather than asked per child: hasNulls() scans for the first
    // null, rescanning per child a ROW whose first null is late. hasNulls()
    // rather than mayHaveNulls(), which is also true for a null buffer with no
    // bit set -- the common "flagged clean" shape -- and would select null
    // handling for null-free input.
    rowHasNull_ = decoded_.hasNulls();
    const auto& base = *decoded_.base()->asChecked<velox::RowVector>();
    childInputStreams_.resize(base.childrenSize());
    for (velox::column_index_t child = 0; child < base.childrenSize();
         ++child) {
      childInputStreams_[child].reset(base.childAt(child).get());
    }

    // The ARRAY and ROW children decode on first read; and a ROW that maps
    // its rows one-to-one with no nulls addresses every slice as is.
    childArraysDecoded_.assign(base.childrenSize(), false);
    childRowsDecoded_.assign(base.childrenSize(), false);
    contiguous_ = decoded_.isIdentityMapping() && !rowHasNull_;
    inputSize_ = decoded_.size();
    wrapArena_.reset();
    inputWrap_.reset();
    sliceBegun_ = false;
  }

  /// The ROW's type. The vector may be wrapped; its type is the ROW's either
  /// way.
  const velox::RowType& rowType() const {
    return type()->asRow();
  }

  /// The same type, shared.
  const velox::TypePtr& type() const {
    A11_CHECK(row_ != nullptr, "RowInputStream read without an input");
    return row_->type();
  }

  /// The view of child `childIdx` for a slice reading `rows`, merged with the
  /// ROW's nulls and mapping: those of every ROW level for a nested stream,
  /// whose view is in the top-level input's rows too.
  ///
  /// An input read in one slice has no later slice to reuse a view, so each
  /// child's view is built just for this read into one arena all children
  /// share, rewound by every whole-input getChildView() or getChildViews():
  /// only one child's view is live at a time, as for a one-shot encode.
  /// Otherwise the view is built over the whole input by the first slice that
  /// reads the child and kept for the input's later slices. Either way a child
  /// no slice reads is never built.
  template <typename T>
  SourceView<T> getChildView(velox::column_index_t childIdx, VectorRange rows) {
    A11_CHECK_LT(childIdx, childInputStreams_.size(), "No such ROW child");
    if (isSingleSlice(rows)) {
      singleSliceArena_.reset();
      return buildChildView<T>(childIdx, rows.size, singleSliceArena_);
    }
    return getCachedChildView<T>(childIdx);
  }

  /// The views of `children` for a slice reading `rows`, in the top-level
  /// input's rows as getChildView()'s: view i reads child children[i], or is
  /// all null where that is nullopt. For a kernel that reads many columns
  /// together: unlike getChildView(), an input read in one slice builds every
  /// view into the shared arena at once, so all stay live until the next
  /// whole-input getChildView() or getChildViews(). Otherwise they are the
  /// cached views, live until the next input. A view keeps any indices it reads
  /// through, as the input's later slices keep each child's cached view anyway.
  template <typename T>
  std::vector<SourceView<T>> getChildViews(
      VectorRange rows,
      std::span<const std::optional<velox::column_index_t>> children) {
    checkInput();
    std::vector<SourceView<T>> views(children.size(), SourceView<T>::allNull());

    // An input read in one slice builds every view into one arena, reset once
    // rather than per child so all of them stay live.
    const bool singleSlice = isSingleSlice(rows);
    if (singleSlice) {
      singleSliceArena_.reset();
    }

    // Each present child's view, built or cached.
    for (size_t i = 0; i < children.size(); ++i) {
      if (!children[i].has_value()) {
        continue;
      }
      A11_CHECK_LT(
          *children[i], childInputStreams_.size(), "No such ROW child");
      views[i] = singleSlice
          ? buildChildView<T>(*children[i], rows.size, singleSliceArena_)
          : getCachedChildView<T>(*children[i]);
    }
    return views;
  }

  /// The arrays of ARRAY child `childIdx`, decoded by the first slice that
  /// reads them and kept for the input's later slices. Read at rows().
  ArrayInputStream& getChildArrays(velox::column_index_t childIdx) {
    checkInput();
    A11_CHECK_LT(childIdx, childInputStreams_.size(), "No such ROW child");

    // Allocate ARRAY state only when a child is read as arrays.
    if (!childArraysDecoded_[childIdx]) {
      childArrays_.resize(childInputStreams_.size());
      childArrays_[childIdx].reset(childInputStreams_[childIdx].vector());
      childArraysDecoded_[childIdx] = true;
    }
    return childArrays_[childIdx];
  }

  /// The stream of ROW child `childIdx`, created and reset by the first read in
  /// an input and kept for the input's later slices. Its rows are this
  /// stream's rows, each mapped through the child's decode, a null child row
  /// dropped and each keeping its output row; or this stream's rows as they
  /// are when the child maps its rows one-to-one with no nulls. Each
  /// beginSlice() of this stream works them out again. Its children read as
  /// this stream's do.
  RowInputStream& getChildRows(velox::column_index_t childIdx) {
    checkInput();
    A11_CHECK_LT(childIdx, childInputStreams_.size(), "No such ROW child");

    // Allocate ROW state only when a child is read as rows.
    if (!childRowsDecoded_[childIdx]) {
      const auto& childVector = childInputStreams_[childIdx].vector();
      A11_CHECK(
          childVector.typeKind() == velox::TypeKind::ROW,
          "ROW child {} read as rows is a {}",
          childIdx,
          childVector.type()->toString());
      childRows_.resize(childInputStreams_.size());
      auto& child = childRows_[childIdx];
      if (child == nullptr) {
        child = std::make_unique<RowInputStream>();
      }
      child->reset(childVector);
      child->parent_ = this;
      child->inputSize_ = inputSize_;
      if (sliceBegun_) {
        child->beginNestedSlice(rows());
      }
      childRowsDecoded_[childIdx] = true;
    }
    return *childRows_[childIdx];
  }

  /// Works out the rows of `range` of the input, which every ARRAY child
  /// reads: the slice itself when the ROW is contiguous, else the slice's
  /// non-null rows, each owning its base position. Only for a top-level ROW;
  /// a ROW child's slice is its parent's.
  void beginSlice(VectorRange range) {
    checkInput();
    A11_CHECK(parent_ == nullptr, "A nested ROW reads its parent's slice");
    range_ = range;
    if (!contiguous_) {
      collectRowRangesInto(rows_, decoded_, range);
    }
    beginChildSlices();
  }

  /// The current slice's rows.
  RowRangesView rows() const {
    if (!contiguous_) {
      return RowRangesView(rows_);
    }
    return parent_ != nullptr ? parentRows_
                              : RowRangesView::implicitOutputRows(
                                    std::span<const VectorRange>(&range_, 1));
  }

 private:
  void checkInput() const {
    A11_CHECK(row_ != nullptr, "RowInputStream read without an input");
  }

  // Which of this ROW's base positions each top-level input row reads, and
  // which rows are null at this level or any above it: the level above's wrap
  // composed with this level's own, none when every level maps its rows
  // one-to-one with no nulls. Built once per input by the first read that
  // needs it, into wrapArena_.
  WrapView inputWrap() {
    if (!inputWrap_.has_value()) {
      const auto own = wrapOf(
          decoded_,
          decoded_.size(),
          decoded_.isIdentityMapping(),
          rowHasNull_,
          wrapArena_);
      inputWrap_ = parent_ == nullptr ? own
                                      : composeWraps(
                                            parent_->inputWrap(),
                                            inputSize_,
                                            own,
                                            decoded_.size(),
                                            wrapArena_);
    }
    return *inputWrap_;
  }

  // Works out a ROW child's rows from its parent's, `parentRows`, which are in
  // the parent's base positions.
  void beginNestedSlice(RowRangesView parentRows) {
    // A contiguous child shares its parent's rows; the parent works them out
    // again before they change.
    if (contiguous_) {
      parentRows_ = parentRows;
      beginChildSlices();
      return;
    }

    // Otherwise each parent row maps through this decode, null rows dropped.
    rows_.reset(parentRows.numRows);
    const auto addRow = [&](int64_t outputRow, vector_size_t index) {
      rows_.push_back(static_cast<vector_size_t>(outputRow), {index, 1});
    };
    if (rowHasNull_) {
      forEachPresentRow<false, true>(parentRows, decoded_, addRow);
    } else {
      forEachPresentRow<false, false>(parentRows, decoded_, addRow);
    }
    beginChildSlices();
  }

  // Hands this slice's rows to the ROW children read so far.
  void beginChildSlices() {
    sliceBegun_ = true;
    for (size_t child = 0; child < childRowsDecoded_.size(); ++child) {
      if (childRowsDecoded_[child]) {
        childRows_[child]->beginNestedSlice(rows());
      }
    }
  }

  // An input read in one slice has no later slice to reuse a view.
  bool isSingleSlice(VectorRange rows) const {
    return rows.offset == 0 && rows.size == inputSize_;
  }

  // Child `childIdx`'s view over the first `rowsEnd` rows, merged with the
  // ROW's nulls and mapping, with any stream it materializes in `arena`.
  template <typename T>
  SourceView<T> buildChildView(
      velox::column_index_t childIdx,
      int32_t rowsEnd,
      SourceArena& arena) {
    childDecoded_.decode(childInputStreams_[childIdx].vector());
    return sourceViewFromRowChild<T>(
        childDecoded_, inputWrap(), rowsEnd, arena);
  }

  // Child `childIdx`'s view over the whole input, built by the first slice
  // that reads it and kept for the input's later slices. Over the top-level
  // input's length rather than the child's: a mapped ROW reads its child
  // through the ROW's indices, and need not be as long.
  template <typename T>
  SourceView<T> getCachedChildView(velox::column_index_t childIdx) {
    return childInputStreams_[childIdx].getView<T>([&](SourceArena& arena) {
      return buildChildView<T>(childIdx, inputSize_, arena);
    });
  }

  const velox::BaseVector* row_{nullptr};
  velox::DecodedVector decoded_;
  bool rowHasNull_{false};
  // Shared by every child: a view does not borrow the decoder that built it.
  velox::DecodedVector childDecoded_;
  std::vector<InputStream> childInputStreams_;
  // Backs the child views of an input read in one slice; see getChildView()
  // and getChildViews().
  SourceArena singleSliceArena_;
  // The ARRAY children read so far this input; see getChildArrays().
  std::vector<ArrayInputStream> childArrays_;
  std::vector<bool> childArraysDecoded_;
  // The ROW children read so far this input; see getChildRows().
  std::vector<std::unique_ptr<RowInputStream>> childRows_;
  std::vector<bool> childRowsDecoded_;
  bool contiguous_{false};
  // A ROW child's stream's parent, whose rows its own come from; null for a
  // top-level stream.
  RowInputStream* parent_{nullptr};
  // The top-level input's length, which every level's views span.
  vector_size_t inputSize_{0};
  // See inputWrap(). It borrows from decoded_ and from the levels above, and a
  // leaf child's view borrows from it, so all live as long as the input's
  // views.
  SourceArena wrapArena_;
  std::optional<WrapView> inputWrap_;

  // Reset by beginSlice(), or by the parent's for a nested stream.
  bool sliceBegun_{false};
  VectorRange range_{0, 0};
  RowRanges rows_;
  // A contiguous nested stream's rows: its parent's.
  RowRangesView parentRows_;
};

/// A MAP column's input: the map vector's decode and the decodes of its keys
/// and values, built once per input rather than once per slice. A dense MAP
/// encode scatters (row, key, value) entries, reading them through these
/// decoders rather than through a positional view, so this holds decodes where
/// InputStream holds a view. ARRAY values can also be read as arrays
/// (getValueArrays). Null keys are each consumer's call: keysHaveNulls() says
/// whether there are any.
///
/// LIFETIME: as InputStream -- borrowed from the input, valid until the next
/// reset().
class MapInputStream {
 public:
  MapInputStream() = default;

  explicit MapInputStream(const velox::BaseVector& map) {
    reset(map);
  }

  /// Starts a new input reading `map`, a MAP vector, possibly wrapped: decodes
  /// it, its keys and its values. The decoders keep their buffers for this
  /// input.
  void reset(const velox::BaseVector& map) {
    map_ = &map;
    decoded_.decode(map);
    const auto& base = *decoded_.base()->asChecked<velox::MapVector>();
    keys_.decode(*base.mapKeys());
    values_.decode(*base.mapValues());
    // Cached rather than asked per slice: hasNulls() scans for the first null
    // and rescans on every call when there is one.
    keysHaveNulls_ = keys_.hasNulls();
    valuesHaveNulls_ = values_.hasNulls();

    // The values as arrays decode on first read.
    valueArraysDecoded_ = false;
  }

  /// The map's decode: its rows' nulls and their mapping onto the MapVector
  /// underneath.
  const velox::DecodedVector& decoded() const {
    checkInput();
    return decoded_;
  }

  /// Decodes of the MapVector's keys and values, indexed by entry. Keys may be
  /// null: a consumer that cannot take a null key checks keysHaveNulls().
  const velox::DecodedVector& keys() const {
    checkInput();
    return keys_;
  }

  const velox::DecodedVector& values() const {
    checkInput();
    return values_;
  }

  bool keysHaveNulls() const {
    checkInput();
    return keysHaveNulls_;
  }

  bool valuesHaveNulls() const {
    checkInput();
    return valuesHaveNulls_;
  }

  /// The values read as arrays, for ARRAY values, or as arrays of their keys
  /// weighted by their values, for MAP values: decoded by the first slice that
  /// reads them and kept for the input's later slices.
  ArrayInputStream& getValueArrays() {
    checkInput();
    if (!valueArraysDecoded_) {
      // Built on the first read ever, and reset for each input after that, so
      // its decoders keep their buffers.
      if (!valueArrays_.has_value()) {
        valueArrays_.emplace();
      }
      valueArrays_->reset(
          *decoded_.base()->asChecked<velox::MapVector>()->mapValues());
      valueArraysDecoded_ = true;
    }
    return *valueArrays_;
  }

 private:
  void checkInput() const {
    A11_CHECK(map_ != nullptr, "MapInputStream read without an input");
  }

  const velox::BaseVector* map_{nullptr};
  velox::DecodedVector decoded_;
  velox::DecodedVector keys_;
  velox::DecodedVector values_;
  bool keysHaveNulls_{false};
  bool valuesHaveNulls_{false};
  // Only consumers that read ARRAY values as arrays build one.
  std::optional<ArrayInputStream> valueArrays_;
  bool valueArraysDecoded_{false};
};

} // namespace facebook::a11::detail
