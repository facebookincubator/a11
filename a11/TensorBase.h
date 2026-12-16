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

#include <ATen/ATen.h>
#include <ATen/core/ivalue.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "a11/Exceptions.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// Wire-format tags for A11 tensor serialization. Used by toIValue() and
// tensorFromIValue() to identify tensor types in tagged tuples.
constexpr std::string_view kDenseMaskedTag = "DENSE_MASKED";
constexpr std::string_view kDenseTag = "DENSE";
constexpr std::string_view kJaggedTag = "JAGGED";
constexpr std::string_view kDictTag = "DICT";
constexpr std::string_view kDenseWeightedTag = "DENSE_WEIGHTED";
constexpr std::string_view kDedupTag = "DEDUP";
constexpr std::string_view kListTag = "LIST";
constexpr std::string_view kKeyedJaggedTag = "KEYED_JAGGED";
constexpr std::string_view kStartEndOffsetTag = "START_END_OFFSET";
constexpr std::string_view kGenericNonTensorTag = "GENERIC_NON_TENSOR";

// Every wire tag. The wire compatibility test asserts each one has a golden
// fixture, so a new tag added here without one fails that test.
constexpr std::array<std::string_view, 10> kAllTags = {
    kDenseMaskedTag,
    kDenseTag,
    kJaggedTag,
    kDictTag,
    kDenseWeightedTag,
    kDedupTag,
    kListTag,
    kKeyedJaggedTag,
    kStartEndOffsetTag,
    kGenericNonTensorTag};

constexpr bool isTensorSerializationTag(std::string_view tag) {
  for (const auto knownTag : kAllTags) {
    if (tag == knownTag) {
      return true;
    }
  }
  return false;
}

class TensorBase;
using TensorPtr = std::shared_ptr<const TensorBase>;

/// Options for TensorBase::cat().
struct TensorCatOptions {
  /// When true, dense tensors zero-pad non-batch dimensions to the max
  /// across all tensors before concatenating.  When false (default), dense
  /// tensors assert that all non-batch dimensions match exactly.  Ignored
  /// by non-dense tensor types (the option is propagated through nested
  /// cat() calls so inner dense tensors observe it).
  bool padNonBatchDims{false};
  /// When true, a zero-sized non-batch dimension is promoted to the matching
  /// positive size before concatenation.  Conflicting positive sizes still
  /// fail validation.  This preserves empty embedding sentinels without
  /// weakening shape checks for populated embeddings.
  bool padZeroWidthNonBatchDims{false};
  /// Optional allocation options to use for tensors newly allocated by cat().
  /// When unset, existing allocation behavior is preserved. Type authors
  /// overriding cat() must propagate this to every tensor allocation; pinned
  /// memory support depends on all generated tensors honoring it.
  std::optional<at::TensorOptions> tensorOptions{std::nullopt};
};

/// Bounds for human-readable tensor row diagnostics.
struct TensorDebugOptions {
  /// Maximum scalar or sparse values rendered per row.
  size_t maxValues{20};
  /// Maximum dict keys, list items, or sparse features rendered per row.
  size_t maxChildren{8};
  /// Maximum bytes rendered from each string.
  size_t maxStringLength{256};
  /// Maximum nested A11 tensor or IValue container depth.
  size_t maxDepth{8};
  /// Significant digits used for general-format floating-point values.
  size_t floatingPointPrecision{6};
};

// Base class for tensor wrappers.
class TensorBase {
 public:
  explicit TensorBase(TensorShapePtr shape) : shape_(std::move(shape)) {}

  virtual ~TensorBase() = default;

  const TensorShapePtr& shape() const {
    return shape_;
  }

  // Returns the number of rows along the batch dimension.
  virtual int64_t batchSize() const = 0;

  // Returns the wire-format tag emitted by toIValue().
  virtual std::string_view serializationTag() const = 0;

  // Returns a bounded, human-readable representation of one logical row.
  // This is a diagnostic API, not a stable serialization format, and may copy
  // the selected data to CPU. Invalid row indices throw.
  std::string debugRow(int64_t row) const {
    return debugRow(row, {});
  }
  virtual std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const = 0;

  // Returns one hash per row along the batch dimension. A row's hash depends
  // only on the row, so the row hashes the same in every batch that cat() or
  // slice() moves it to:
  //  - cat(padNonBatchDims) zero-pads dense rows to the widest row of their
  //    batch. A dense row's hash leaves the padding out.
  //  - A DEDUP row points into its batch's table of unique values. Its hash
  //    reads the value it points to.
  //  - Jagged offsets are positions in the batch. A jagged row's hash reads
  //    its lengths.
  // The hashes compare the rows of two runs of the same code; they are not a
  // stable format. May copy the selected data to CPU. Throws for rows that
  // hold positions in their batch, like START_END_OFFSET's.
  virtual std::vector<uint64_t> hashRows() const = 0;

  // Concatenates this tensor with the given tensors (N-way).
  // The span must contain at least one tensor.
  virtual TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const = 0;

  // Convenience: single-tensor cat.
  TensorPtr cat(const TensorPtr& other, const TensorCatOptions& options = {})
      const {
    return cat(std::span<const TensorPtr>{&other, 1}, options);
  }

  // Returns a slice of this tensor along the batch dimension starting at
  // 'start' for 'length' rows. Negative 'start' counts from the end.
  virtual TensorPtr slice(int64_t start, int64_t length) const = 0;

  // Collates the tensor into a dense at::Tensor representation.
  virtual at::Tensor collate() const = 0;

  // Serializes this tensor to a wire-friendly IValue using tagged tuples.
  // Use tensorFromIValue() in TensorSerialization.h to deserialize.
  virtual c10::IValue toIValue() const = 0;

  // Returns a human-readable string representation for debugging.
  virtual std::string toString() const = 0;

  // Returns an estimation of the memory size (in bytes) used by this tensor.
  // Only accounts for bulk data (tensor buffers, keys); does not include
  // shape metadata, lookup indices, or other auxiliary data structures.
  virtual int64_t estimatedMemorySize() const = 0;

 protected:
  void validateDebugRow(int64_t row) const;

  static std::string formatTensorDebugRow(
      const at::Tensor& tensor,
      uint32_t batchDimension,
      int64_t row,
      const TensorDebugOptions& options);

  static std::string formatDebugRows(
      const TensorBase& tensor,
      int64_t start,
      int64_t end,
      const TensorDebugOptions& options);

  static std::string formatIValueForDebug(
      const c10::IValue& value,
      const TensorDebugOptions& options);

  static std::string formatStringForDebug(
      std::string_view value,
      const TensorDebugOptions& options);

  static std::string formatNestedDebugRow(
      const TensorBase& tensor,
      int64_t row,
      const TensorDebugOptions& options);

  // Building blocks for hashRows(). A row's hash starts from the hash of its
  // tensor's serializationTag() and folds in its values with
  // combineRowHash().
  static uint64_t combineRowHash(uint64_t hash, uint64_t value);

  static uint64_t hashStringForRow(std::string_view value);

  // Hashes an IValue from its kind and value: None, a bool, int, double,
  // string or tensor, or a tuple, list or dict of those. A tensor hashes its
  // dtype, sizes and data, and a dict hashes the same whatever the order of
  // its entries. Throws for other kinds.
  static uint64_t hashIValueForRow(const c10::IValue& value);

  // Returns one hash per row of the data tensor of a dense tensor, hashed with
  // `companions`, the tensors of the same shape it carries, like a mask or
  // weights. Each row is cut to the smallest box, starting at index 0, that
  // holds every element with a nonzero byte in the data or a companion. The
  // zeros that cat(padNonBatchDims) appends lie outside that box. So does a
  // trailing zero of a row without a mask, which looks like padding:
  // [1.0, 0.0] hashes like [1.0], and the two are equal once padded to the
  // same width. A mask keeps a present zero inside the box.
  static std::vector<uint64_t> hashTensorRows(
      std::string_view tag,
      const at::Tensor& data,
      std::span<const at::Tensor> companions,
      uint32_t batchDimension);

  // Hashes rows [start, start + length) of `rowHashes` as one value, from their
  // hashes in order.
  static uint64_t hashRowRange(
      std::span<const uint64_t> rowHashes,
      int64_t start,
      int64_t length);

  // Resolves a possibly-negative start index and validates bounds.
  int64_t resolveSliceStart(int64_t start, int64_t length) const {
    const auto bs = batchSize();
    A11_CHECK_GE(bs, 0, "tensor batch size must be nonnegative");
    A11_CHECK_GE(length, 0, "slice length must be nonnegative");
    if (start < 0) {
      A11_CHECK_GE(start, -bs, "slice start out of range");
      start += bs;
    }
    A11_CHECK_GE(start, 0, "slice start out of range");
    A11_CHECK_LE(start, bs, "slice start out of range");
    A11_CHECK_LE(length, bs - start, "slice end out of range");
    return start;
  }

 private:
  TensorShapePtr shape_;
};

} // namespace facebook::a11
