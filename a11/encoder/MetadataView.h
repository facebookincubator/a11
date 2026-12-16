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

#include <functional>
#include <string>
#include <vector>

#include "a11/encoder/gen-cpp2/TensorEncoderMetadata_types.h"

namespace facebook::a11::encoder {

/// A read-only view of one node of a column's encoding, read the way
/// velox::Type is: kind predicates, navigation to the nodes below, and checked
/// access to the thrift struct underneath.
///
/// Every node of the tree is a FeatureValueEncoding: a column's encoding, a
/// jagged level's valueEncoding, or a feature group element's encoding. The
/// view holds a pointer to one. Navigating past the bottom of the tree, or
/// into a jagged level whose valueEncoding is unset, gives an empty view, on
/// which every predicate is false. So
///
///   view.jaggedValues(2).isEmbedding()
///
/// asks whether the node is jagged over jagged over EMBEDDING values, with no
/// has_value() checks along the way. A predicate is also false on a node of
/// another kind, so its negation holds there: !isScalar() is true of a group.
/// Compare featureType() on a node known to be dense instead.
///
/// The checked accessors throw, naming the node's shape, when the node is not
/// of their kind: as*(), featureType(), nullHandling(), and encoding() on an
/// empty view.
///
/// toString() prints the node's shape, e.g. "JAGGED<JAGGED<SCALAR(SKIP)>>";
/// toString(ColumnMetadata) in MetadataToString.h prints every field.
///
/// The view covers a column's encoding or any node below it, not the column's
/// other fields (outputFormat, featureIds) or a whole TensorEncodingMetadata.
/// Like std::string_view it borrows: the metadata must outlive it, so it
/// cannot be built from a temporary.
class MetadataView {
 public:
  /// An empty view: no node.
  MetadataView() = default;

  /// A column's encoding, or a feature group element's.
  /* implicit */ MetadataView(const ColumnMetadata& column)
      : MetadataView{*column.encoding()} {}

  /* implicit */ MetadataView(const FeatureValueEncoding& encoding)
      : encoding_{&encoding} {}

  MetadataView(const ColumnMetadata&&) = delete;
  MetadataView(const FeatureValueEncoding&&) = delete;

  // ---- Kind ----------------------------------------------------------------

  /// The node's union arm, to switch on; __EMPTY__ for an empty view.
  FeatureValueEncoding::Type kind() const {
    return encoding_ != nullptr ? encoding_->getType()
                                : FeatureValueEncoding::Type::__EMPTY__;
  }

  /// Whether the view has a node.
  explicit operator bool() const {
    return kind() != FeatureValueEncoding::Type::__EMPTY__;
  }

  bool isDense() const {
    return kind() == FeatureValueEncoding::Type::dense;
  }

  bool isJagged() const {
    return kind() == FeatureValueEncoding::Type::jagged;
  }

  bool isGroup() const {
    return kind() == FeatureValueEncoding::Type::group;
  }

  bool isBitmask() const {
    return kind() == FeatureValueEncoding::Type::bitmask;
  }

  bool isWeightedString() const {
    return kind() == FeatureValueEncoding::Type::weighted_string;
  }

  bool isGenericNonTensor() const {
    return kind() == FeatureValueEncoding::Type::generic_non_tensor;
  }

  bool isPassthrough() const {
    return kind() == FeatureValueEncoding::Type::passthrough;
  }

  // ---- A dense node's properties; false on any other node ------------------

  bool isScalar() const;
  bool isEmbedding() const;
  bool isWeighted() const;
  bool addsMask() const;
  bool skipsNulls() const;

  // ---- Navigation through jagged levels ------------------------------------
  //
  // These step only through jagged levels, so a step checks the container's
  // kind: jaggedValues().isDense() holds only for a jagged node over dense
  // values, never for a group whose element happens to be dense.

  /// The node `levels` jagged levels down: jaggedValues() is a jagged
  /// level's values, jaggedValues(2) an EVENT column's items, jaggedValues(0)
  /// the node itself. Empty unless every level on the way is jagged. Throws
  /// when `levels` is negative.
  MetadataView jaggedValues(int levels = 1) const;

  /// The node under every jagged level: the dense values of a jagged or EVENT
  /// column, say, or a group under a jagged level, which is no leaf. Empty
  /// when the node itself is not jagged.
  MetadataView jaggedLeaf() const;

  /// The number of jagged levels from this node down: 0 when it is not
  /// jagged, 1 for flat jagged values, 2 for EVENT.
  int jaggedDepth() const;

  // ---- Navigation of any kind ----------------------------------------------
  //
  // For walks that mean the same on every container, like finding every
  // leaf. A new recursive kind needs only a case in anyChild().

  /// The nodes one level down: a jagged level's values, or the encodings of
  /// a feature group's elements, in order (asGroup().features() has their
  /// feature ids); none for any other node. Never holds an empty view: an
  /// unset valueEncoding or element encoding is no child.
  std::vector<MetadataView> children() const;

  /// Every node under this one without children, depth first; the node itself
  /// when it has none. Usually dense, but a jagged level whose valueEncoding
  /// is unset is one too.
  std::vector<MetadataView> leaves() const;

  /// Whether `predicate` holds for any of leaves(), e.g.
  /// anyLeaf(&MetadataView::isEmbedding). Stops at the first that does, and
  /// collects none.
  template <typename TPredicate>
  bool anyLeaf(const TPredicate& predicate) const;

  // ---- Checked access ------------------------------------------------------

  /// The union the view holds. Throws on an empty view.
  const FeatureValueEncoding& encoding() const;

  const DenseFeatureMetadata& asDense() const;
  const JaggedFeatureMetadata& asJagged() const;
  const FeatureGroupMetadata& asGroup() const;

  /// A dense node's feature type and null handling. Throw on any other node.
  DenseFeatureType featureType() const;
  NullHandling nullHandling() const;

  /// The node's shape, e.g. "JAGGED<JAGGED<EMBEDDING>>".
  std::string toString() const;

 private:
  // Whether `predicate` holds for any of children(), stopping at the first
  // that does.
  template <typename TPredicate>
  bool anyChild(const TPredicate& predicate) const;

  // The dense node, or nullptr on any other node.
  const DenseFeatureMetadata* tryDense() const;

  const FeatureValueEncoding* encoding_{nullptr};
};

template <typename TPredicate>
bool MetadataView::anyChild(const TPredicate& predicate) const {
  // A jagged level: its values, when set.
  if (isJagged()) {
    const auto values = jaggedValues();
    return values && std::invoke(predicate, values);
  }

  // A feature group: its elements, in order; a leaf has none.
  if (isGroup()) {
    for (const auto& element : *asGroup().features()) {
      const MetadataView child{*element.metadata()};
      if (child && std::invoke(predicate, child)) {
        return true;
      }
    }
  }
  return false;
}

template <typename TPredicate>
bool MetadataView::anyLeaf(const TPredicate& predicate) const {
  // The children's leaves, in order.
  bool hasChildren = false;
  const bool found = anyChild([&](MetadataView child) {
    hasChildren = true;
    return child.anyLeaf(predicate);
  });
  if (hasChildren) {
    return found;
  }

  // No children: the node is its own only leaf; an empty view has none.
  return *this && std::invoke(predicate, *this);
}

} // namespace facebook::a11::encoder
