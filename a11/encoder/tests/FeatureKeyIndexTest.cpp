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

#include <limits>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "a11/encoder/FeatureKeyIndex.h"

namespace facebook::a11::detail {
namespace {

std::optional<int64_t> toOptional(const int64_t* found) {
  return found ? std::optional<int64_t>(*found) : std::nullopt;
}

// Whether chooseLookup() makes find() test the filter for maps of `numEntries`
// entries over `numMaps` maps.
bool testsFilter(
    const FeatureKeyIndex& index,
    int64_t numEntries,
    int64_t numMaps) {
  index.chooseLookup(numEntries, numMaps);
  return index.testsFilter();
}

// The index find() gives `id`, or nullopt if it gives none, the same with and
// without the filter test.
std::optional<int64_t> indexOf(const FeatureKeyIndex& index, int64_t id) {
  const auto found = toOptional(index.find(id));
  EXPECT_TRUE(testsFilter(index, std::numeric_limits<int32_t>::max(), 1));
  EXPECT_EQ(toOptional(index.find(id)), found) << id;
  EXPECT_FALSE(testsFilter(index, 0, 0));
  return found;
}

TEST(FeatureKeyIndexTest, indexesIdsInListingOrder) {
  const std::vector<int64_t> ids{30, 10, 20};
  const FeatureKeyIndex index(ids);

  EXPECT_EQ(index.size(), 3);
  EXPECT_EQ(indexOf(index, 30), 0);
  EXPECT_EQ(indexOf(index, 10), 1);
  EXPECT_EQ(indexOf(index, 20), 2);
}

TEST(FeatureKeyIndexTest, unrequestedIdIsNotFound) {
  const std::vector<int64_t> ids{1, 2};
  const FeatureKeyIndex index(ids);

  EXPECT_EQ(indexOf(index, 3), std::nullopt);
  EXPECT_EQ(indexOf(index, -1), std::nullopt);
}

TEST(FeatureKeyIndexTest, repeatedIdGetsItsLastListing) {
  const std::vector<int64_t> ids{7, 8, 7};
  const FeatureKeyIndex index(ids);

  EXPECT_EQ(index.size(), 2);
  EXPECT_EQ(indexOf(index, 7), 2);
  EXPECT_EQ(indexOf(index, 8), 1);
}

TEST(FeatureKeyIndexTest, emptyIndexFindsNothing) {
  const FeatureKeyIndex index;

  EXPECT_TRUE(index.empty());
  EXPECT_EQ(indexOf(index, 0), std::nullopt);
}

// More ids than the filter has bits to spare, and ids at the ends of the range.
TEST(FeatureKeyIndexTest, findsEveryId) {
  std::vector<int64_t> ids;
  ids.reserve(10'002);
  for (int64_t i = 0; i < 10'000; ++i) {
    ids.push_back(i * 1'000'003 - 5'000'000'000);
  }
  ids.push_back(std::numeric_limits<int64_t>::min());
  ids.push_back(std::numeric_limits<int64_t>::max());
  const FeatureKeyIndex index(ids);

  for (size_t i = 0; i < ids.size(); ++i) {
    EXPECT_EQ(indexOf(index, ids[i]), i);
  }
}

// About 3% of unrequested ids pass the filter; the table still rejects them.
TEST(FeatureKeyIndexTest, unrequestedIdsPassingTheFilterAreNotFound) {
  std::vector<int64_t> ids;
  ids.reserve(1'000);
  for (int64_t i = 0; i < 1'000; ++i) {
    ids.push_back(i * 2);
  }
  const FeatureKeyIndex index(ids);

  for (int64_t id = 1; id < 200'000; id += 2) {
    ASSERT_EQ(indexOf(index, id), std::nullopt) << id;
  }
}

// The first chooseLookup() that filters builds the filter, and a copy of the
// index, made before or after, filters the same.
TEST(FeatureKeyIndexTest, copiesFindEveryIdOnceTheyFilter) {
  const std::vector<int64_t> ids{11, 22, 33};
  const FeatureKeyIndex index(ids);
  const FeatureKeyIndex copiedBeforeFiltering(index);
  EXPECT_TRUE(testsFilter(index, std::numeric_limits<int32_t>::max(), 1));
  const FeatureKeyIndex copiedAfterFiltering(index);

  for (const auto* copy : {&copiedBeforeFiltering, &copiedAfterFiltering}) {
    EXPECT_EQ(indexOf(*copy, 11), 0);
    EXPECT_EQ(indexOf(*copy, 33), 2);
    EXPECT_EQ(indexOf(*copy, 44), std::nullopt);
  }
}

// Filtering pays only when the maps carry several times more keys than there
// are ids.
TEST(FeatureKeyIndexTest, filtersOnlyMapsWithManyMoreKeysThanIds) {
  const std::vector<int64_t> ids{1, 2};
  const FeatureKeyIndex index(ids);

  EXPECT_TRUE(testsFilter(index, /*numEntries=*/100, /*numMaps=*/10));
  EXPECT_FALSE(testsFilter(index, /*numEntries=*/20, /*numMaps=*/10));
  EXPECT_FALSE(testsFilter(index, /*numEntries=*/0, /*numMaps=*/0));
}

} // namespace
} // namespace facebook::a11::detail
