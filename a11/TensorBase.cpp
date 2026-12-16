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

#include "a11/TensorBase.h"

#include <algorithm>
#include <bit>
#include <functional>
#include <numeric>

#include <fmt/core.h>
#include <folly/hash/Hash.h>
#include <folly/hash/SpookyHashV2.h>

namespace facebook::a11 {
namespace {

std::string formatScalar(
    const at::Tensor& value,
    const TensorDebugOptions& options) {
  const auto scalarType = value.scalar_type();
  if (scalarType == at::ScalarType::Byte) {
    return fmt::format("{}", static_cast<uint32_t>(value.item<uint8_t>()));
  }
  if (scalarType == at::ScalarType::Char) {
    return fmt::format("{}", static_cast<int32_t>(value.item<int8_t>()));
  }
  if (scalarType == at::ScalarType::Short) {
    return fmt::format("{}", value.item<int16_t>());
  }
  if (scalarType == at::ScalarType::Int) {
    return fmt::format("{}", value.item<int32_t>());
  }
  if (scalarType == at::ScalarType::Long) {
    return fmt::format("{}", value.item<int64_t>());
  }
  if (scalarType == at::ScalarType::Half ||
      scalarType == at::ScalarType::BFloat16 ||
      scalarType == at::ScalarType::Float) {
    return fmt::format(
        "{:.{}g}", value.item<float>(), options.floatingPointPrecision);
  }
  if (scalarType == at::ScalarType::Double) {
    return fmt::format(
        "{:.{}g}", value.item<double>(), options.floatingPointPrecision);
  }
  if (scalarType == at::ScalarType::Bool) {
    return value.item<bool>() ? "true" : "false";
  }
  return fmt::format("<unsupported dtype={}>", value.dtype().name());
}

std::string formatTensorValues(
    const at::Tensor& tensor,
    const TensorDebugOptions& options) {
  if (tensor.dim() == 0) {
    if (options.maxValues == 0) {
      return "...(1 total)";
    }
    return formatScalar(tensor.to(at::kCPU), options);
  }

  const auto flat = tensor.reshape({tensor.numel()});
  const auto count = static_cast<int64_t>(
      std::min(static_cast<size_t>(flat.numel()), options.maxValues));
  const auto cpu = flat.narrow(0, 0, count).to(at::kCPU).contiguous();
  std::string result{"["};
  for (int64_t i = 0; i < count; ++i) {
    if (i > 0) {
      result += ", ";
    }
    result += formatScalar(cpu[i], options);
  }
  if (flat.numel() > count) {
    result +=
        fmt::format("{}...({} total)", count > 0 ? ", " : "", flat.numel());
  }
  result += "]";
  return result;
}

constexpr bool isUtf8ContinuationByte(char byte) {
  return (static_cast<unsigned char>(byte) & 0xC0) == 0x80;
}

std::string formatString(
    std::string_view value,
    const TensorDebugOptions& options) {
  auto count = std::min(value.size(), options.maxStringLength);
  if (count < value.size()) {
    while (count > 0 && isUtf8ContinuationByte(value.at(count))) {
      --count;
    }
  }
  std::string result{"\""};
  for (size_t i = 0; i < count; ++i) {
    switch (value.at(i)) {
      case '\\':
        result += "\\\\";
        break;
      case '"':
        result += "\\\"";
        break;
      case '\n':
        result += "\\n";
        break;
      case '\r':
        result += "\\r";
        break;
      case '\t':
        result += "\\t";
        break;
      default:
        result += value.at(i);
    }
  }
  if (value.size() > count) {
    result += fmt::format("...({} bytes)", value.size());
  }
  result += "\"";
  return result;
}

std::string formatIValueContainer(
    const c10::List<c10::IValue>& values,
    std::string_view open,
    std::string_view close,
    const TensorDebugOptions& options);

std::string formatIValue(
    const c10::IValue& value,
    const TensorDebugOptions& options) {
  if (value.isNone()) {
    return "None";
  }
  if (value.isBool()) {
    return value.toBool() ? "true" : "false";
  }
  if (value.isInt()) {
    return fmt::format("{}", value.toInt());
  }
  if (value.isDouble()) {
    return fmt::format(
        "{:.{}g}", value.toDouble(), options.floatingPointPrecision);
  }
  if (value.isString()) {
    return formatString(value.toStringRef(), options);
  }
  if (value.isTensor()) {
    return formatTensorValues(value.toTensor(), options);
  }
  if (value.isTuple()) {
    if (options.maxDepth == 0) {
      return "<max depth>";
    }
    auto nestedOptions = options;
    --nestedOptions.maxDepth;
    const auto& elements = value.toTupleRef().elements();
    c10::impl::GenericList list(c10::AnyType::get());
    list.reserve(elements.size());
    for (const auto& element : elements) {
      list.push_back(element);
    }
    return formatIValueContainer(list, "(", ")", nestedOptions);
  }
  if (value.isList()) {
    if (options.maxDepth == 0) {
      return "<max depth>";
    }
    auto nestedOptions = options;
    --nestedOptions.maxDepth;
    return formatIValueContainer(value.toList(), "[", "]", nestedOptions);
  }
  if (value.isGenericDict()) {
    if (options.maxDepth == 0) {
      return "<max depth>";
    }
    auto nestedOptions = options;
    --nestedOptions.maxDepth;
    const auto dict = value.toGenericDict();
    std::string result{"{"};
    const auto count = std::min(dict.size(), options.maxChildren);
    size_t index = 0;
    for (const auto& entry : dict) {
      if (index >= count) {
        break;
      }
      if (index > 0) {
        result += ", ";
      }
      if (entry.key().isString()) {
        result += formatString(entry.key().toStringRef(), nestedOptions);
      } else {
        result += formatIValue(entry.key(), nestedOptions);
      }
      result += ":";
      result += formatIValue(entry.value(), nestedOptions);
      ++index;
    }
    if (dict.size() > count) {
      result +=
          fmt::format("{}...({} entries)", count > 0 ? ", " : "", dict.size());
    }
    result += "}";
    return result;
  }

  return fmt::format("<{}>", value.tagKind());
}

std::string formatIValueContainer(
    const c10::List<c10::IValue>& values,
    std::string_view open,
    std::string_view close,
    const TensorDebugOptions& options) {
  std::string result{open};
  const auto count = std::min(values.size(), options.maxChildren);
  for (size_t i = 0; i < count; ++i) {
    if (i > 0) {
      result += ", ";
    }
    result += formatIValue(values.get(i), options);
  }
  if (values.size() > count) {
    result +=
        fmt::format("{}...({} items)", count > 0 ? ", " : "", values.size());
  }
  result += close;
  return result;
}

uint64_t combine(uint64_t hash, uint64_t value) {
  return folly::hash::hash_128_to_64(hash, value);
}

uint64_t hashBytes(std::span<const uint8_t> bytes) {
  return folly::hash::SpookyHashV2::Hash64(
      bytes.data(), bytes.size(), /*seed=*/0);
}

uint64_t hashString(std::string_view value) {
  return hashBytes(
      {reinterpret_cast<const uint8_t*>(value.data()), value.size()});
}

uint64_t hashTensor(const at::Tensor& tensor) {
  if (!tensor.defined()) {
    return 0;
  }
  A11_CHECK(
      tensor.layout() == at::kStrided, "Cannot hash a tensor without strides");
  const auto contiguous = tensor.cpu().contiguous();
  auto hash =
      static_cast<uint64_t>(static_cast<uint8_t>(contiguous.scalar_type()));
  for (const auto size : contiguous.sizes()) {
    hash = combine(hash, static_cast<uint64_t>(size));
  }
  return combine(
      hash,
      hashBytes(
          {static_cast<const uint8_t*>(contiguous.const_data_ptr()),
           contiguous.nbytes()}));
}

// Starts from the value's kind, so that the int 1 and the string "1" hash
// differently.
uint64_t hashIValue(const c10::IValue& value) {
  auto hash = hashString(value.tagKind());
  if (value.isNone()) {
    return hash;
  }
  if (value.isBool()) {
    return combine(hash, static_cast<uint64_t>(value.toBool()));
  }
  if (value.isInt()) {
    return combine(hash, static_cast<uint64_t>(value.toInt()));
  }
  if (value.isDouble()) {
    return combine(hash, std::bit_cast<uint64_t>(value.toDouble()));
  }
  if (value.isString()) {
    return combine(hash, hashString(value.toStringRef()));
  }
  if (value.isTensor()) {
    return combine(hash, hashTensor(value.toTensor()));
  }
  if (value.isTuple()) {
    for (const auto& element : value.toTupleRef().elements()) {
      hash = combine(hash, hashIValue(element));
    }
    return hash;
  }
  if (value.isList()) {
    for (const auto& element : value.toListRef()) {
      hash = combine(hash, hashIValue(element));
    }
    return hash;
  }
  if (value.isGenericDict()) {
    // A sum does not depend on the order of the entries.
    uint64_t entries = 0;
    for (const auto& entry : value.toGenericDict()) {
      entries += combine(hashIValue(entry.key()), hashIValue(entry.value()));
    }
    return combine(hash, entries);
  }
  A11_FAIL("Cannot hash an IValue of kind {}", value.tagKind());
}

// Row-major strides of a contiguous tensor of the given shape, in elements.
std::vector<int64_t> contiguousStrides(std::span<const int64_t> shape) {
  std::vector<int64_t> strides(shape.size());
  std::exclusive_scan(
      shape.rbegin(),
      shape.rend(),
      strides.rbegin(),
      int64_t{1},
      std::multiplies<>{});
  return strides;
}

// Whether the element has a nonzero byte in one of the planes, which are
// contiguous and of the same shape.
bool isPresent(std::span<const at::Tensor> planes, int64_t element) {
  return std::ranges::any_of(planes, [element](const at::Tensor& plane) {
    const auto elementSize = static_cast<int64_t>(plane.element_size());
    const auto* bytes = static_cast<const uint8_t*>(plane.const_data_ptr()) +
        element * elementSize;
    return std::any_of(
        bytes, bytes + elementSize, [](uint8_t byte) { return byte != 0; });
  });
}

// Calls fn(offset, elements) for each contiguous run of `box` in a row with
// the given strides, in row-major order.
template <typename Fn>
void forEachRun(
    std::span<const int64_t> box,
    std::span<const int64_t> strides,
    Fn&& fn) {
  if (box.empty()) {
    fn(0, 1);
    return;
  }
  if (std::ranges::find(box, 0) != box.end()) {
    return;
  }
  const auto innermost = box.size() - 1;
  std::vector<int64_t> index(innermost, 0);
  for (;;) {
    const auto offset = std::inner_product(
        index.begin(), index.end(), strides.begin(), int64_t{0});
    fn(offset, box[innermost]);
    auto dim = innermost;
    for (; dim > 0; --dim) {
      if (++index[dim - 1] < box[dim - 1]) {
        break;
      }
      index[dim - 1] = 0;
    }
    if (dim == 0) {
      return;
    }
  }
}

} // namespace

void TensorBase::validateDebugRow(int64_t row) const {
  A11_CHECK_GE(row, 0, "debug row index must be nonnegative");
  A11_CHECK_LT(row, batchSize(), "debug row index out of range");
}

std::string TensorBase::formatTensorDebugRow(
    const at::Tensor& tensor,
    uint32_t batchDimension,
    int64_t row,
    const TensorDebugOptions& options) {
  A11_CHECK_GT(tensor.dim(), 0, "debug row requires a batched tensor");
  A11_CHECK_LT(
      batchDimension, tensor.dim(), "debug row batch dimension out of range");
  A11_CHECK_GE(row, 0, "debug row index must be nonnegative");
  A11_CHECK_LT(
      row, tensor.size(batchDimension), "debug row index out of range");
  return formatTensorValues(tensor.select(batchDimension, row), options);
}

std::string TensorBase::formatDebugRows(
    const TensorBase& tensor,
    int64_t start,
    int64_t end,
    const TensorDebugOptions& options) {
  A11_CHECK_GE(start, 0, "debug row range start must be nonnegative");
  A11_CHECK_GE(end, start, "debug row range end precedes start");
  A11_CHECK_LE(end, tensor.batchSize(), "debug row range exceeds values");

  const auto total = end - start;
  const auto count = static_cast<int64_t>(
      std::min(static_cast<size_t>(total), options.maxValues));
  std::string result{"["};
  for (int64_t i = 0; i < count; ++i) {
    if (i > 0) {
      result += ", ";
    }
    result += formatNestedDebugRow(tensor, start + i, options);
  }
  if (total > count) {
    result += fmt::format("{}...({} total)", count > 0 ? ", " : "", total);
  }
  result += "]";
  return result;
}

std::string TensorBase::formatIValueForDebug(
    const c10::IValue& value,
    const TensorDebugOptions& options) {
  return formatIValue(value, options);
}

std::string TensorBase::formatStringForDebug(
    std::string_view value,
    const TensorDebugOptions& options) {
  return formatString(value, options);
}

std::string TensorBase::formatNestedDebugRow(
    const TensorBase& tensor,
    int64_t row,
    const TensorDebugOptions& options) {
  if (options.maxDepth == 0) {
    return "<max depth>";
  }
  auto nestedOptions = options;
  --nestedOptions.maxDepth;
  return tensor.debugRow(row, nestedOptions);
}

uint64_t TensorBase::combineRowHash(uint64_t hash, uint64_t value) {
  return combine(hash, value);
}

uint64_t TensorBase::hashStringForRow(std::string_view value) {
  return hashString(value);
}

uint64_t TensorBase::hashIValueForRow(const c10::IValue& value) {
  return hashIValue(value);
}

std::vector<uint64_t> TensorBase::hashTensorRows(
    std::string_view tag,
    const at::Tensor& data,
    std::span<const at::Tensor> companions,
    uint32_t batchDimension) {
  // Rows first and contiguous, so that each row is one run of elements.
  const auto rowMajor = [batchDimension](const at::Tensor& tensor) {
    return tensor.movedim(batchDimension, 0).cpu().contiguous();
  };
  const auto rowMajorData = rowMajor(data);
  std::vector<at::Tensor> rowMajorPlanes{rowMajorData};
  for (const auto& companion : companions) {
    rowMajorPlanes.push_back(rowMajor(companion));
  }
  const auto rows = rowMajorData.size(0);
  const std::vector<int64_t> rowShape(
      rowMajorData.sizes().begin() + 1, rowMajorData.sizes().end());
  const auto rowStrides = contiguousStrides(rowShape);
  const auto rowElements =
      rowShape.empty() ? 1 : rowShape.front() * rowStrides.front();
  const auto tagHash = hashString(tag);

  std::vector<uint64_t> hashes;
  hashes.reserve(rows);
  // One past the last present index of the row along each row dimension.
  std::vector<int64_t> box(rowShape.size());
  for (int64_t row = 0; row < rows; ++row) {
    std::ranges::fill(box, 0);
    for (int64_t element = 0; element < rowElements; ++element) {
      if (!isPresent(rowMajorPlanes, row * rowElements + element)) {
        continue;
      }
      for (size_t dim = 0; dim < box.size(); ++dim) {
        box[dim] =
            std::max(box[dim], element / rowStrides[dim] % rowShape[dim] + 1);
      }
    }

    auto hash = tagHash;
    for (const auto extent : box) {
      hash = combine(hash, static_cast<uint64_t>(extent));
    }
    for (const auto& plane : rowMajorPlanes) {
      hash = combine(hash, static_cast<uint8_t>(plane.scalar_type()));
      const auto elementSize = static_cast<int64_t>(plane.element_size());
      const std::span bytes{
          static_cast<const uint8_t*>(plane.const_data_ptr()), plane.nbytes()};
      forEachRun(box, rowStrides, [&](int64_t offset, int64_t elements) {
        hash = combine(
            hash,
            hashBytes(bytes.subspan(
                (row * rowElements + offset) * elementSize,
                elements * elementSize)));
      });
    }
    hashes.push_back(hash);
  }
  return hashes;
}

uint64_t TensorBase::hashRowRange(
    std::span<const uint64_t> rowHashes,
    int64_t start,
    int64_t length) {
  const auto rows = std::ssize(rowHashes);
  A11_CHECK(
      start >= 0 && length >= 0 && start <= rows && length <= rows - start,
      "row hash range [{}, {}) is out of range for {} rows",
      start,
      start + length,
      rows);
  uint64_t hash = 0;
  for (const auto rowHash : rowHashes.subspan(start, length)) {
    hash = combine(hash, rowHash);
  }
  return hash;
}

} // namespace facebook::a11
