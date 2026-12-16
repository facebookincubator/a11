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

#include "a11/encoder/MetadataView.h"

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <thrift/lib/cpp/util/EnumUtils.h>

#include "a11/Exceptions.h"

namespace facebook::a11::encoder {

namespace {

// A dense node's non-default options, e.g. "(SKIP, COLUMN_MAJOR)"; empty when
// all are defaults.
std::string denseOptions(const DenseFeatureMetadata& dense) {
  // Each non-default option.
  std::vector<std::string> options;
  if (*dense.nullHandling() != NullHandling::ADD_MASK) {
    options.push_back(
        apache::thrift::util::enumNameSafe(*dense.nullHandling()));
  }
  if (*dense.isColumnMajor()) {
    options.emplace_back("COLUMN_MAJOR");
  }

  // In parentheses, or nothing.
  return options.empty() ? "" : fmt::format("({})", fmt::join(options, ", "));
}

} // namespace

const DenseFeatureMetadata* MetadataView::tryDense() const {
  return isDense() ? &*encoding_->dense() : nullptr;
}

bool MetadataView::isScalar() const {
  const auto* dense = tryDense();
  return dense != nullptr && *dense->featureType() == DenseFeatureType::SCALAR;
}

bool MetadataView::isEmbedding() const {
  const auto* dense = tryDense();
  return dense != nullptr &&
      *dense->featureType() == DenseFeatureType::EMBEDDING;
}

bool MetadataView::isWeighted() const {
  const auto* dense = tryDense();
  return dense != nullptr &&
      *dense->featureType() == DenseFeatureType::WEIGHTED;
}

bool MetadataView::addsMask() const {
  const auto* dense = tryDense();
  return dense != nullptr && *dense->nullHandling() == NullHandling::ADD_MASK;
}

bool MetadataView::skipsNulls() const {
  const auto* dense = tryDense();
  return dense != nullptr && *dense->nullHandling() == NullHandling::SKIP;
}

MetadataView MetadataView::jaggedValues(int levels) const {
  A11_CHECK_GE(levels, 0, "jaggedValues() takes a non-negative level count");

  // Down one jagged level at a time; empty once a level is not jagged.
  auto node = *this;
  for (int i = 0; i < levels && node; ++i) {
    if (!node.isJagged()) {
      return MetadataView{};
    }
    const auto values = node.asJagged().valueEncoding();
    node = values.has_value() ? MetadataView{*values} : MetadataView{};
  }
  return node;
}

MetadataView MetadataView::jaggedLeaf() const {
  if (!isJagged()) {
    return MetadataView{};
  }
  auto node = *this;
  while (node.isJagged()) {
    node = node.jaggedValues();
  }
  return node;
}

int MetadataView::jaggedDepth() const {
  int levels = 0;
  for (auto node = *this; node.isJagged(); node = node.jaggedValues()) {
    ++levels;
  }
  return levels;
}

std::vector<MetadataView> MetadataView::children() const {
  std::vector<MetadataView> result;
  anyChild([&](MetadataView child) {
    result.push_back(child);
    return false;
  });
  return result;
}

std::vector<MetadataView> MetadataView::leaves() const {
  std::vector<MetadataView> result;
  anyLeaf([&](MetadataView leaf) {
    result.push_back(leaf);
    return false;
  });
  return result;
}

const FeatureValueEncoding& MetadataView::encoding() const {
  A11_CHECK(static_cast<bool>(*this), "encoding() of an empty view");
  return *encoding_;
}

const DenseFeatureMetadata& MetadataView::asDense() const {
  const auto* dense = tryDense();
  A11_CHECK(dense != nullptr, "expected a dense node, got {}", toString());
  return *dense;
}

const JaggedFeatureMetadata& MetadataView::asJagged() const {
  A11_CHECK(isJagged(), "expected a jagged node, got {}", toString());
  return *encoding_->jagged();
}

const FeatureGroupMetadata& MetadataView::asGroup() const {
  A11_CHECK(isGroup(), "expected a feature group node, got {}", toString());
  return *encoding_->group();
}

DenseFeatureType MetadataView::featureType() const {
  return *asDense().featureType();
}

NullHandling MetadataView::nullHandling() const {
  return *asDense().nullHandling();
}

std::string MetadataView::toString() const {
  switch (kind()) {
    // A dense leaf: its feature type and non-default options.
    case FeatureValueEncoding::Type::dense:
      return fmt::format(
          "{}{}",
          apache::thrift::util::enumNameSafe(featureType()),
          denseOptions(asDense()));

    // A jagged level: the node it holds.
    case FeatureValueEncoding::Type::jagged:
      return fmt::format("JAGGED<{}>", jaggedValues().toString());

    // A feature group: each element by its feature id.
    case FeatureValueEncoding::Type::group: {
      std::vector<std::string> entries;
      for (const auto& element : *asGroup().features()) {
        entries.push_back(
            fmt::format(
                "{}: {}",
                *element.featureId(),
                MetadataView{*element.metadata()}.toString()));
      }
      return fmt::format("GROUP{{{}}}", fmt::join(entries, ", "));
    }

    // The leaves without options, or no node.
    case FeatureValueEncoding::Type::bitmask:
      return "BITMASK";
    case FeatureValueEncoding::Type::weighted_string:
      return "WEIGHTED_STRING";
    case FeatureValueEncoding::Type::generic_non_tensor:
      return "GENERIC_NON_TENSOR";
    case FeatureValueEncoding::Type::passthrough:
      return "PASSTHROUGH";
    case FeatureValueEncoding::Type::__EMPTY__:
      return "NONE";
  }
  return "UNKNOWN";
}

} // namespace facebook::a11::encoder
