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

#include "a11/encoder/JaggedEmbeddingBuilder.h"

#include "a11/Exceptions.h"
#include "a11/encoder/EventCandidates.h"
#include "a11/encoder/MetadataView.h"

namespace facebook::a11::detail {

namespace {

// Whether `type` is an ARRAY<ARRAY<T>>, a bare EMBEDDING column's input.
bool isArrayOfArrays(const velox::Type& type) {
  return type.kind() == velox::TypeKind::ARRAY &&
      type.childAt(0)->kind() == velox::TypeKind::ARRAY;
}

} // namespace

JaggedEmbeddingBuilder::JaggedEmbeddingBuilder(
    std::vector<Feature> features,
    JaggedRepr repr,
    bool addMask)
    : repr_{repr} {
  // One embedding tensor per feature, keyed by its id.
  featureIds_.reserve(features.size());
  features_.reserve(features.size());
  for (const auto& feature : features) {
    featureIds_.push_back(feature.id);
    features_.emplace_back(
        feature.scalarType, addMask, feature.outputScalarType);
  }
  lists_.resize(features.size());
}

std::vector<JaggedEmbeddingBuilder::Feature>
JaggedEmbeddingBuilder::rowFeatures(
    const velox::RowType& rowType,
    const FeatureSelection& selection,
    const RowFeatureBinding& binding,
    std::optional<encoder::TensorDtype> valueType) {
  // A column that lists no ids reads every child, so it needs one.
  A11_CHECK(
      selection.hasIds() || binding.numFeatures() > 0,
      "Jagged EMBEDDING encoding requires at least one child");

  // Each feature's id and type; a column listing none reads its children in
  // order.
  std::vector<Feature> features;
  features.reserve(binding.numFeatures());
  for (size_t f = 0; f < binding.numFeatures(); ++f) {
    features.push_back(
        {.id = selection.hasIds()
             ? binding.featureId(f)
             : selection.resolveChildIdOrPosition(
                   rowType.nameOf(f), static_cast<velox::column_index_t>(f)),
         .scalarType = binding.scalarType(f),
         .outputScalarType = leafValueType(valueType, binding.scalarType(f))});
  }
  return features;
}

bool JaggedEmbeddingBuilder::handles(
    const encoder::FeatureValueEncoding& encoding,
    encoder::FeatureOutputFormat outputFormat,
    const velox::Type& type) {
  const encoder::MetadataView view{encoding};

  // A ROW's features, to LIST or DICT.
  if (type.kind() == velox::TypeKind::ROW) {
    return (outputFormat == encoder::FeatureOutputFormat::LIST ||
            outputFormat == encoder::FeatureOutputFormat::DICT) &&
        view.jaggedValues(2).isEmbedding();
  }

  // Neither a ROW nor a bare ARRAY.
  if (!isArrayOfArrays(type)) {
    return false;
  }

  // A bare ARRAY's one feature under candidates, to SINGLE.
  if (view.jaggedValues(2).isEmbedding()) {
    return outputFormat == encoder::FeatureOutputFormat::SINGLE;
  }

  // A flat bare ARRAY, as encode() takes it: not to COMBINED, and without
  // deduplicated ids.
  return view.jaggedValues().isEmbedding() &&
      outputFormat != encoder::FeatureOutputFormat::COMBINED &&
      !deduplicatesIds(view.asJagged());
}

bool JaggedEmbeddingBuilder::addsMask(
    const encoder::FeatureValueEncoding& encoding) {
  return encoder::MetadataView{encoding}.jaggedLeaf().addsMask();
}

std::optional<encoder::TensorDtype> JaggedEmbeddingBuilder::valueType(
    const encoder::FeatureValueEncoding& encoding) {
  return encoder::MetadataView{encoding}
      .jaggedLeaf()
      .asDense()
      .valueType()
      .to_optional();
}

void JaggedEmbeddingBuilder::beginBatch(
    int64_t numRows,
    int64_t numCandidates) {
  boundaries_ = at::empty({numRows}, at::kLong);
  numRows_ = 0;
  numCandidates_ = 0;
  for (auto& feature : features_) {
    feature.beginBatch(numCandidates, feature.lastBatchElements());
  }
}

void JaggedEmbeddingBuilder::appendLists(
    RowRangesView rows,
    std::span<ArrayInputStream* const> lists) {
  A11_CHECK_EQ(lists.size(), features_.size());
  A11_CHECK_LE(numRows_ + rows.numRows, boundaries_.size(0));

  // Each row's candidates, shared by every feature.
  const auto sliceCandidates =
      countEventCandidates(rows, lists, candidateCounts_);
  writeEventBoundaries(
      candidateCounts_,
      numCandidates_,
      repr_,
      boundaries_.data_ptr<int64_t>() + numRows_);

  // Each feature's candidates' embeddings, in their rows' slots.
  for (size_t f = 0; f < features_.size(); ++f) {
    mapEventCandidates(
        rows, *lists[f], candidateCounts_, sliceCandidates, candidateRows_);
    features_[f].write(lists[f]->getElementArrays(), candidateRows_);
  }
  numRows_ += rows.numRows;
  numCandidates_ += sliceCandidates;
}

std::vector<std::pair<int64_t, TensorPtr>>
JaggedEmbeddingBuilder::finishBatch() {
  // Cut the boundaries to the rows appended; every feature shares them.
  auto boundaries = numRows_ == boundaries_.size(0)
      ? std::move(boundaries_)
      : boundaries_.narrow(0, 0, numRows_);
  boundaries_ = at::Tensor();

  // Each feature's candidates, over the shared boundaries: none in a batch
  // without appends.
  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(features_.size());
  for (size_t f = 0; f < features_.size(); ++f) {
    features_[f].writeAbsent(0);
    entries.emplace_back(
        featureIds_[f],
        std::make_shared<JaggedTensor>(
            features_[f].finishBatch(), boundaries, repr_));
  }
  return entries;
}

} // namespace facebook::a11::detail
