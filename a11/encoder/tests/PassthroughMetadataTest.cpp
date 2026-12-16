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

#include <gtest/gtest.h>

#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/PassthroughMetadata.h"
#include "velox/type/Type.h"

namespace facebook::a11::encoder {
namespace {

TEST(PassthroughMetadataTest, SynthesizesEveryMissingColumn) {
  const auto inputType = velox::ROW(
      {"scalar",
       "text",
       "tags",
       "bigint_tags",
       "smallint_tags",
       "nested",
       "unsupported"},
      {
          velox::INTEGER(),
          velox::VARCHAR(),
          velox::MAP(velox::INTEGER(), velox::ARRAY(velox::VARCHAR())),
          velox::MAP(velox::BIGINT(), velox::ARRAY(velox::VARCHAR())),
          velox::MAP(velox::SMALLINT(), velox::ARRAY(velox::VARCHAR())),
          velox::MAP(
              velox::INTEGER(), velox::MAP(velox::INTEGER(), velox::REAL())),
          velox::TIMESTAMP(),
      });

  auto augmented =
      augmentMetadataForPassthrough(TensorEncodingMetadata{}, inputType);

  auto expected = EncodingMetadata()
                      .addColumn("scalar", DenseFeature().addMask().build())
                      .addColumn("text", PassthroughFeature().build())
                      .addColumn("tags", PassthroughFeature().build())
                      .addColumn("bigint_tags", PassthroughFeature().build())
                      .addColumn("smallint_tags", PassthroughFeature().build())
                      .addColumn("nested", PassthroughFeature().build())
                      .addColumn("unsupported", PassthroughFeature().build())
                      .build();
  EXPECT_EQ(*augmented.columns(), *expected.columns());
}

TEST(PassthroughMetadataTest, ValidatesSchemaDerivedPassthroughTypes) {
  EXPECT_TRUE(canPassThrough(velox::VARCHAR()));
  EXPECT_TRUE(canPassThrough(velox::ARRAY(velox::BIGINT())));
  EXPECT_TRUE(canPassThrough(
      velox::MAP(velox::INTEGER(), velox::ARRAY(velox::VARCHAR()))));
  EXPECT_TRUE(canPassThrough(
      velox::ROW({"10", "20"}, {velox::DOUBLE(), velox::REAL()})));

  EXPECT_FALSE(canPassThrough(velox::TIMESTAMP()));
  EXPECT_FALSE(canPassThrough(velox::ROW({}, {})));
  EXPECT_FALSE(canPassThrough(velox::ROW({"not_an_id"}, {velox::DOUBLE()})));
  EXPECT_FALSE(canPassThrough(
      velox::ROW({"10", "20"}, {velox::VARCHAR(), velox::VARBINARY()})));
  EXPECT_FALSE(canPassThrough(velox::MAP(velox::VARBINARY(), velox::DOUBLE())));
  EXPECT_FALSE(canPassThrough(
      velox::ARRAY(velox::MAP(velox::VARBINARY(), velox::DOUBLE()))));

  velox::TypePtr tooDeep = velox::VARCHAR();
  for (size_t i = 0; i < 34; ++i) {
    tooDeep = velox::ARRAY(tooDeep);
  }
  EXPECT_FALSE(canPassThrough(tooDeep));
}

TEST(PassthroughMetadataTest, PreservesExistingMetadata) {
  auto metadata =
      EncodingMetadata()
          .addColumn(
              "fme", GenericFeature().singleOutput().featureIds({}).build())
          .build();
  const auto inputType = velox::ROW(
      {"fme"},
      {velox::MAP(
          velox::INTEGER(), velox::MAP(velox::INTEGER(), velox::REAL()))});

  auto augmented =
      augmentMetadataForPassthrough(std::move(metadata), inputType);
  const auto& column = augmented.columns()->at("fme");
  ASSERT_TRUE(column.featureIds().has_value());
  EXPECT_TRUE(column.featureIds()->empty());
  EXPECT_TRUE(column.encoding()->generic_non_tensor_ref().has_value());
  EXPECT_FALSE(column.encoding()->passthrough_ref().has_value());
}

} // namespace
} // namespace facebook::a11::encoder
