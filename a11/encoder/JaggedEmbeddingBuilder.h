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
#include <utility>
#include <vector>

#include <ATen/ATen.h>

#include "a11/JaggedTensor.h"
#include "a11/TensorBase.h"
#include "a11/encoder/DenseEmbeddingFeature.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"
#include "velox/type/Type.h"

namespace facebook::a11::detail {

/// A jagged column with an EMBEDDING leaf (candidates per row), built
/// slice by slice across a batch from each feature's candidate lists: each row
/// holds a list of candidates per feature, and each candidate an embedding.
/// The lists come from a binding over the input (append()), a ROW of
/// ARRAY<ARRAY<T>> features or a bare ARRAY<ARRAY<T>>, one feature, or from a
/// caller that reads them itself (appendLists()).
///
/// Every feature shares the batch's per-row candidate counts, the longest of
/// the row's lists, and has its own [C, D] tensor, where C is the batch's
/// candidate total and D the widest embedding among the feature's candidates.
/// A candidate past a feature's list, or in a null list, is padding. Each
/// feature's tensor is a DenseEmbeddingFeature, so it widens when a later
/// slice has wider embeddings, and grows when the batch has more candidates
/// than it was sized for.
class JaggedEmbeddingBuilder {
 public:
  /// A feature: the id its tensor is keyed by, its input embeddings' element
  /// type, and optionally the declared output type (unset keeps `scalarType`).
  struct Feature {
    int64_t id{};
    at::ScalarType scalarType{at::ScalarType::Undefined};
    std::optional<at::ScalarType> outputScalarType = std::nullopt;
  };

  /// A column of `features`. `repr` is what the shared boundary buffer holds;
  /// `addMask` adds each feature's mask.
  JaggedEmbeddingBuilder(
      std::vector<Feature> features,
      JaggedRepr repr,
      bool addMask);

  /// The features `binding` reads from a ROW of `rowType`, as `selection` picks
  /// them, keyed as encode() keys them: by the column's ids, or for a column
  /// listing none, by each child's name, mapped or as an integer, else its
  /// position. `valueType`, when set, sets each feature's output type and
  /// checks that every input element type widens to it without loss.
  static std::vector<Feature> rowFeatures(
      const velox::RowType& rowType,
      const FeatureSelection& selection,
      const RowFeatureBinding& binding,
      std::optional<encoder::TensorDtype> valueType = std::nullopt);

  /// Whether this class encodes a column of `type` with `encoding` and
  /// `outputFormat`: a ROW input with an EMBEDDING leaf under its candidates,
  /// to LIST or DICT, or a bare ARRAY<ARRAY<T>> with one there, to SINGLE, or
  /// with a flat EMBEDDING leaf, to any format but COMBINED and without
  /// deduplicated ids.
  static bool handles(
      const encoder::FeatureValueEncoding& encoding,
      encoder::FeatureOutputFormat outputFormat,
      const velox::Type& type);

  /// Whether the EMBEDDING leaf of `encoding`, which handles() accepted, masks
  /// its padding.
  static bool addsMask(const encoder::FeatureValueEncoding& encoding);

  /// The declared value type of the EMBEDDING leaf of `encoding`, which
  /// handles() accepted; nullopt when unset.
  static std::optional<encoder::TensorDtype> valueType(
      const encoder::FeatureValueEncoding& encoding);

  /// Starts a batch of at most `numRows` rows, sized for `numCandidates`
  /// candidates but each feature for no more elements than its previous batch
  /// held. A batch may have no appends.
  void beginBatch(int64_t numRows, int64_t numCandidates);

  /// Appends rows `range` of the input `binding` reads, one candidate list per
  /// feature: a RowFeatureBinding, or a one-feature binding of a bare ARRAY.
  template <typename TBinding>
  void append(TBinding& binding, VectorRange range);

  /// Appends a slice's rows, read at `rows` (as countEventCandidates() takes
  /// them) of each feature's candidate `lists`.
  void appendLists(
      RowRangesView rows,
      std::span<ArrayInputStream* const> lists);

  /// The column's features.
  size_t numFeatures() const {
    return features_.size();
  }

  /// The rows appended since beginBatch().
  int64_t numRows() const {
    return numRows_;
  }

  /// The candidates appended since beginBatch().
  int64_t numCandidates() const {
    return numCandidates_;
  }

  /// Each feature's JaggedTensor, keyed by its id. Ends the batch.
  std::vector<std::pair<int64_t, TensorPtr>> finishBatch();

 private:
  // Each feature's id.
  std::vector<int64_t> featureIds_;
  const JaggedRepr repr_;
  // One per feature: its candidates' embeddings.
  std::vector<DenseEmbeddingFeature> features_;

  // Reset by beginBatch().
  at::Tensor boundaries_;
  int64_t numRows_{0};
  int64_t numCandidates_{0};

  // Per-slice scratch: each feature's candidate lists, each row's candidate
  // count, and one feature's candidates.
  std::vector<ArrayInputStream*> lists_;
  std::vector<int64_t> candidateCounts_;
  RowRanges candidateRows_;
};

template <typename TBinding>
void JaggedEmbeddingBuilder::append(TBinding& binding, VectorRange range) {
  // Each feature's candidate lists in the slice.
  binding.beginSlice(range);
  for (size_t f = 0; f < features_.size(); ++f) {
    lists_[f] = binding.getArrayInputStream(f);
  }

  // The rows they are read at: the slice's own for a column without features,
  // which reads none.
  const auto rows = features_.empty()
      ? RowRangesView::implicitOutputRows(
            std::span<const VectorRange>(&range, 1))
      : binding.rows(0);
  appendLists(rows, lists_);
}

} // namespace facebook::a11::detail
