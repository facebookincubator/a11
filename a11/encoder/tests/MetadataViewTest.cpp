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

#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "a11/Exceptions.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/MetadataView.h"

using namespace facebook::a11::encoder;

namespace {

// An EVENT column: each row's events, each event's SCALAR items.
ColumnMetadata eventColumn() {
  return JaggedFeature()
      .valueEncoding(JaggedFeature().valueEncoding(DenseFeature().skipNulls()))
      .build();
}

// The view borrows: it views lvalues only, never a temporary.
static_assert(std::is_constructible_v<MetadataView, const ColumnMetadata&>);
static_assert(!std::is_constructible_v<MetadataView, ColumnMetadata&&>);
static_assert(!std::is_constructible_v<MetadataView, FeatureValueEncoding&&>);
static_assert(!std::is_constructible_v<MetadataView, const ColumnMetadata&&>);
static_assert(
    !std::is_constructible_v<MetadataView, const FeatureValueEncoding&&>);

} // namespace

TEST(MetadataViewTest, dense) {
  const auto column = DenseFeature().embedding().noMask().build();
  const MetadataView view{column};

  EXPECT_TRUE(view.isDense());
  EXPECT_TRUE(view.isEmbedding());
  EXPECT_FALSE(view.isScalar());
  EXPECT_FALSE(view.addsMask());
  EXPECT_EQ(view.jaggedDepth(), 0);
  EXPECT_FALSE(view.jaggedValues());
  EXPECT_FALSE(view.jaggedLeaf().isEmbedding());
  EXPECT_EQ(view.toString(), "EMBEDDING(NO_MASK)");
}

TEST(MetadataViewTest, flatJagged) {
  const auto column = JaggedFeature()
                          .valueEncoding(DenseFeature().weighted().skipNulls())
                          .build();
  const MetadataView view{column};

  EXPECT_TRUE(view.isJagged());
  EXPECT_TRUE(view.jaggedValues().isWeighted());
  EXPECT_TRUE(view.jaggedValues().skipsNulls());
  EXPECT_EQ(view.jaggedDepth(), 1);
  EXPECT_EQ(view.toString(), "JAGGED<WEIGHTED(SKIP)>");
}

TEST(MetadataViewTest, event) {
  const auto column = eventColumn();
  const MetadataView view{column};

  EXPECT_TRUE(view.jaggedValues(2).isScalar());
  EXPECT_EQ(view.jaggedDepth(), 2);
  EXPECT_TRUE(view.jaggedLeaf().isScalar());
  EXPECT_EQ(
      &view.jaggedValues().asJagged(),
      &*column.encoding()->jagged()->valueEncoding()->jagged());
  EXPECT_EQ(view.toString(), "JAGGED<JAGGED<SCALAR(SKIP)>>");
}

TEST(MetadataViewTest, jaggedValuesByLevels) {
  const auto flat =
      JaggedFeature().valueEncoding(DenseFeature().embedding()).build();
  const auto event = eventColumn();
  const auto group = FeatureGroup().addFeature(7, eventColumn()).build();

  // Exactly that many jagged levels down, or empty.
  EXPECT_TRUE(MetadataView{event}.jaggedValues(2).isScalar());
  EXPECT_TRUE(MetadataView{flat}.jaggedLeaf().isEmbedding());
  EXPECT_FALSE(MetadataView{flat}.jaggedValues(2));
  EXPECT_FALSE(MetadataView{group}.jaggedValues(2));
  EXPECT_TRUE(MetadataView{flat}.jaggedValues(0).isJagged());
}

TEST(MetadataViewTest, fromNestedEncoding) {
  const auto column = eventColumn();
  const MetadataView view{*column.encoding()->jagged()->valueEncoding()};

  // The events' level: jagged over the SCALAR items.
  EXPECT_TRUE(view.isJagged());
  EXPECT_EQ(view.jaggedDepth(), 1);
  EXPECT_TRUE(view.jaggedValues().isScalar());
}

TEST(MetadataViewTest, predicatesOnOtherKindsAreFalse) {
  const auto column = eventColumn();
  const MetadataView view{column};

  // A jagged node has no dense properties, and navigating past the leaf gives
  // an empty view.
  EXPECT_FALSE(view.isScalar());
  EXPECT_FALSE(view.skipsNulls());
  EXPECT_FALSE(view.jaggedValues(3));
  EXPECT_FALSE(view.jaggedValues(4).isDense());
  EXPECT_EQ(MetadataView{}.toString(), "NONE");
}

TEST(MetadataViewTest, missingValueEncoding) {
  ColumnMetadata column;
  column.encoding()->set_jagged(JaggedFeatureMetadata{});
  const MetadataView view{column};

  EXPECT_TRUE(view.isJagged());
  EXPECT_FALSE(view.jaggedValues());
  EXPECT_EQ(view.jaggedDepth(), 1);
  EXPECT_EQ(view.toString(), "JAGGED<NONE>");

  // The level is its own only leaf; an empty view has none.
  EXPECT_TRUE(view.anyLeaf(&MetadataView::isJagged));
  EXPECT_FALSE(MetadataView{}.anyLeaf([](MetadataView) { return true; }));
}

TEST(MetadataViewTest, group) {
  const auto column =
      FeatureGroup()
          .addFeature(7, eventColumn())
          .addFeature(
              9,
              JaggedFeature().valueEncoding(DenseFeature().embedding()).build())
          .build();
  const MetadataView view{column};

  // Its elements, as children.
  const auto children = view.children();
  ASSERT_EQ(children.size(), 2);
  EXPECT_EQ(children[0].jaggedDepth(), 2);
  EXPECT_EQ(children[1].jaggedDepth(), 1);

  // Its leaves, through the elements' jagged levels.
  const auto leaves = view.leaves();
  ASSERT_EQ(leaves.size(), 2);
  EXPECT_TRUE(leaves[0].isScalar());
  EXPECT_TRUE(leaves[1].isEmbedding());

  // anyLeaf() asks the same of each, stopping at the first that holds.
  EXPECT_TRUE(view.anyLeaf(&MetadataView::isEmbedding));
  EXPECT_FALSE(view.anyLeaf(&MetadataView::isWeighted));
  int numAsked = 0;
  EXPECT_TRUE(view.anyLeaf([&](MetadataView) {
    ++numAsked;
    return true;
  }));
  EXPECT_EQ(numAsked, 1);

  EXPECT_EQ(
      view.toString(),
      "GROUP{7: JAGGED<JAGGED<SCALAR(SKIP)>>, 9: JAGGED<EMBEDDING>}");
}

TEST(MetadataViewTest, kindNavigationChecksTheContainer) {
  const auto column = FeatureGroup().addFeature(7, eventColumn()).build();
  const MetadataView view{column};

  // Its only child is jagged, but the group itself is not: jaggedValues()
  // does not step through it.
  ASSERT_EQ(view.children().size(), 1);
  EXPECT_TRUE(view.children()[0].isJagged());
  EXPECT_FALSE(view.jaggedValues());
  EXPECT_FALSE(view.jaggedValues().isJagged());
  EXPECT_EQ(view.jaggedDepth(), 0);
}

TEST(MetadataViewTest, children) {
  const auto column = eventColumn();
  const MetadataView view{column};

  // A jagged level has its values as its one child; a leaf has none.
  ASSERT_EQ(view.children().size(), 1);
  EXPECT_TRUE(view.children()[0].isJagged());
  EXPECT_TRUE(view.jaggedLeaf().children().empty());
  EXPECT_TRUE(MetadataView{}.children().empty());

  // An unset encoding is no child, under a jagged level or a group.
  ColumnMetadata unset;
  unset.encoding()->set_jagged(JaggedFeatureMetadata{});
  const auto group = FeatureGroup().addFeature(7, ColumnMetadata{}).build();
  EXPECT_TRUE(MetadataView{unset}.children().empty());
  EXPECT_TRUE(MetadataView{group}.children().empty());
}

TEST(MetadataViewTest, checkedAccess) {
  const auto column = eventColumn();
  const MetadataView view{column};

  EXPECT_EQ(view.kind(), FeatureValueEncoding::Type::jagged);
  EXPECT_EQ(&view.encoding(), &*column.encoding());
  EXPECT_EQ(view.jaggedLeaf().nullHandling(), NullHandling::SKIP);
  EXPECT_THROW(MetadataView{}.encoding(), facebook::a11::Error);
  EXPECT_THROW(view.asDense(), facebook::a11::Error);
  EXPECT_THROW(view.jaggedLeaf().asJagged(), facebook::a11::Error);
  EXPECT_THROW(view.jaggedValues(-1), facebook::a11::Error);
}

TEST(MetadataViewTest, jaggedWeightedString) {
  const auto col = JaggedFeature()
                       .dictOutput()
                       .featureIds({1, 2})
                       .valueEncoding(WeightedStringFeature())
                       .build();
  const MetadataView view{col};
  EXPECT_TRUE(view.isJagged());
  EXPECT_FALSE(view.isWeightedString());
  EXPECT_TRUE(view.jaggedValues().isWeightedString());
  EXPECT_FALSE(view.jaggedValues().isWeighted());
  EXPECT_FALSE(view.jaggedValues().isGenericNonTensor());
  EXPECT_EQ(view.jaggedValues().toString(), "WEIGHTED_STRING");
  EXPECT_EQ(view.toString(), "JAGGED<WEIGHTED_STRING>");
}
