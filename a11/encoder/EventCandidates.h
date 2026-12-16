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

// An EVENT column is a ROW of ARRAY<ARRAY<T>> features: each row holds a list
// of candidates per feature. Every feature shares the row's candidate count,
// the longest of the row's lists; a candidate past a feature's list, or in a
// null list, is absent for that feature.

#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

#include "a11/JaggedTensor.h"
#include "a11/encoder/EncoderUtils.h"
#include "a11/encoder/InputStream.h"

namespace facebook::a11::detail {

/// Fills `counts` with the candidate count of each of `rows`' output rows, and
/// returns their total. `rows` are a slice's rows of the EVENT ROW, each at
/// one base position (RowInputStream::rows()), and `lists[f]` is feature f's
/// candidate lists. A row `rows` leaves out, a null one, has none, as does a
/// row whose lists are all null.
///
/// Goes feature by feature, so each feature's decode is checked once and its
/// sizes are read in order.
inline int64_t countEventCandidates(
    RowRangesView rows,
    std::span<const ArrayInputStream* const> lists,
    std::vector<int64_t>& counts) {
  counts.assign(rows.numRows, 0);

  // Each feature raises its rows' counts to its list sizes.
  for (const auto* featureLists : lists) {
    const auto& decoded = featureLists->decoded();
    const auto* sizes = featureLists->base().rawSizes();

    // Flat lists without nulls at consecutive rows: a scan of the sizes.
    if (!rows.outputRowIds.has_value() && decoded.isIdentityMapping() &&
        !featureLists->hasNulls()) {
      int64_t outputRow = 0;
      for (const auto& range : rows.ranges) {
        for (vector_size_t i = 0; i < range.size; ++i, ++outputRow) {
          counts[outputRow] =
              std::max<int64_t>(counts[outputRow], sizes[range.offset + i]);
        }
      }
      continue;
    }

    // Otherwise through the decode, skipping null lists.
    forEachPresentRow</*kIdentityMapping=*/false, /*kHasNulls=*/true>(
        rows, decoded, [&](int64_t outputRow, vector_size_t listIdx) {
          counts[outputRow] =
              std::max<int64_t>(counts[outputRow], sizes[listIdx]);
        });
  }
  return std::accumulate(counts.begin(), counts.end(), int64_t{0});
}

/// Writes the rows' candidate `counts` to `boundaries` as `repr` holds them:
/// the counts themselves, or each row's first candidate, numbered from
/// `firstCandidate`.
inline void writeEventBoundaries(
    std::span<const int64_t> counts,
    int64_t firstCandidate,
    JaggedRepr repr,
    int64_t* boundaries) {
  // Lengths are the counts.
  if (repr == JaggedRepr::Lengths) {
    std::copy(counts.begin(), counts.end(), boundaries);
    return;
  }

  // Offsets are each row's first candidate.
  int64_t start = firstCandidate;
  for (size_t i = 0; i < counts.size(); ++i) {
    boundaries[i] = start;
    start += counts[i];
  }
}

/// Fills `candidates` with one feature's candidates at `rows`, as explicit
/// rows over `numCandidates` slots, the total of the rows' `counts`: element
/// `offset + c` of the feature's list fills the c-th slot of its row, slots
/// numbered from the first row's. `rows` are as countEventCandidates() takes
/// them, and `lists` is the feature's candidate lists.
///
/// A slot past the feature's list, or in a null list, has no entry. Only the
/// explicit-row form can express that: in the implicit form an empty range
/// covers no position, so the slot would vanish instead of staying empty.
inline void mapEventCandidates(
    RowRangesView rows,
    const ArrayInputStream& lists,
    std::span<const int64_t> counts,
    int64_t numCandidates,
    RowRanges& candidates) {
  candidates.reset(static_cast<vector_size_t>(numCandidates));
  const auto& base = lists.base();

  // Each non-null list fills its row's first slots, after the slots of the
  // rows before it; the rest stay empty.
  int64_t nextRow = 0;
  vector_size_t slot = 0;
  forEachPresentRow</*kIdentityMapping=*/false, /*kHasNulls=*/true>(
      rows, lists.decoded(), [&](int64_t outputRow, vector_size_t listIdx) {
        for (; nextRow < outputRow; ++nextRow) {
          slot += static_cast<vector_size_t>(counts[nextRow]);
        }
        const auto offset = base.offsetAt(listIdx);
        const auto size = base.sizeAt(listIdx);
        for (vector_size_t c = 0; c < size; ++c) {
          candidates.push_back(slot + c, {offset + c, 1});
        }
      });
}

} // namespace facebook::a11::detail
