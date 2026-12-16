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

#include <array>
#include <cstdint>
#include <span>

#include <folly/container/F14Map.h>

namespace facebook::a11::detail {

/// The output index of each requested feature, looked up by its id: the key of
/// a MAP column's entries. A MAP encoder looks up every entry, so the lookup is
/// on the per-entry path.
///
/// A map often carries many more keys than its column requests. A one-bit
/// Bloom filter of the requested ids, small enough to stay in L1, rules most of
/// those out with a multiply and a bit test, cheaper than the hash table's
/// miss; only keys whose bit is set are looked up. When most keys are
/// requested, the test only adds work, so a loop calls chooseLookup() for its
/// maps first. find() then reads the choice from the index: a loop that takes
/// the index by reference reads it, and the table's state, once rather than per
/// key. The filter is built by the first chooseLookup() that picks it, so an
/// index that never filters never writes it.
class FeatureKeyIndex {
 public:
  FeatureKeyIndex() = default;

  /// Feature `ids[i]` gets index i. An id listed more than once gets the
  /// index of its last listing.
  explicit FeatureKeyIndex(std::span<const int64_t> ids) {
    indexById_.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      indexById_[ids[i]] = static_cast<int64_t>(i);
    }
  }

  /// Makes find() suit maps holding `numEntries` entries in all over
  /// `numMaps` maps: it tests the filter first when they average several
  /// times more keys than there are ids, so most were not requested, and goes
  /// straight to the table otherwise.
  void chooseLookup(int64_t numEntries, int64_t numMaps) const {
    filtering_ = numEntries >
            kMinKeysPerIdToFilter * static_cast<int64_t>(size()) * numMaps
        ? 1
        : 0;

    // The first choice to filter builds the filter.
    if (filtering_ != 0 && !filterBuilt_) {
      buildFilter();
    }
  }

  /// Whether find() tests the filter before the table.
  bool testsFilter() const {
    return filtering_ != 0;
  }

  /// The index of feature `id`, or nullptr if `id` was not requested.
  const int64_t* find(int64_t id) const {
    // Most unrequested ids have their bit clear.
    if (filtering_ != 0 && !mayContain(id)) {
      return nullptr;
    }

    const auto it = indexById_.find(id);
    return it == indexById_.end() ? nullptr : &it->second;
  }

  /// The number of distinct ids.
  size_t size() const {
    return indexById_.size();
  }

  bool empty() const {
    return indexById_.empty();
  }

 private:
  // Sets the bit of every id.
  void buildFilter() const {
    filter_.fill(0);
    for (const auto& [id, index] : indexById_) {
      const auto bit = filterBit(id);
      filter_[bit / 64] |= uint64_t{1} << (bit % 64);
    }
    filterBuilt_ = true;
  }

  // False if `id` was certainly not requested.
  bool mayContain(int64_t id) const {
    const auto bit = filterBit(id);
    return ((filter_[bit / 64] >> (bit % 64)) & 1) != 0;
  }

  static constexpr int64_t kMinKeysPerIdToFilter = 4;

  // A fixed size that stays in L1 beside the table: 2^15 bits, 4 KB.
  static constexpr int kFilterBitsLog2 = 15;
  static constexpr size_t kFilterBits = size_t{1} << kFilterBitsLog2;

  // Fibonacci hashing: the top bits of the id times 2^64 over the golden ratio.
  static size_t filterBit(int64_t id) {
    return (static_cast<uint64_t>(id) * 0x9E3779B97F4A7C15ULL) >>
        (64 - kFilterBitsLog2);
  }

  folly::F14FastMap<int64_t, int64_t> indexById_;

  // Set by chooseLookup(). An int, not a bool, so a loop's bool stores cannot
  // alias it.
  mutable int32_t filtering_{0};

  // Whether buildFilter() has run.
  mutable bool filterBuilt_{false};

  // Inline, so a loop reads it at a fixed offset from the index. Left
  // uninitialized until buildFilter(), so an index that never filters never
  // zeroes it.
  mutable std::array<uint64_t, kFilterBits / 64> filter_;
};

} // namespace facebook::a11::detail
