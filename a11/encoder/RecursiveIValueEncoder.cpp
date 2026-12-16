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

#include "a11/encoder/RecursiveIValueEncoder.h"

#include <array>
#include <cstring>
#include <memory>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/encoder/DenseEncoder.h"
#include "a11/encoder/InputStream.h"
#include "a11/encoder/RecursiveIValueSchema.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatMapVector.h"

namespace facebook::a11::detail {
namespace {

// Compiles a Velox schema into a tree of DecodedVectors once, then converts
// individual logical indices recursively. Every complex node translates its
// decoded index before reading offsets, which preserves dictionary/constant
// wrapping independently at every nesting level.
class RecursiveIValueEncoder {
 public:
  explicit RecursiveIValueEncoder(velox::VectorPtr vector)
      : vector_(std::move(vector)),
        type_(vector_->type()),
        decoded_(std::make_unique<velox::DecodedVector>(*vector_)),
        ivalueType_(legacyUnbatchedType(type_)) {
    const auto* base = decoded_->base();
    A11_CHECK(
        base != nullptr,
        "Recursive GenericNonTensor encoding has no decoded base for {}",
        type_->toString());
    switch (type_->kind()) {
      case velox::TypeKind::ARRAY: {
        const auto* array = base->asChecked<velox::ArrayVector>();
        children_.push_back(
            std::make_unique<RecursiveIValueEncoder>(array->elements()));
        break;
      }
      case velox::TypeKind::MAP: {
        const velox::MapVector* map;
        if (base->encoding() == velox::VectorEncoding::Simple::FLAT_MAP) {
          normalizedMap_ =
              base->asChecked<velox::FlatMapVector>()->toMapVector();
          map = normalizedMap_.get();
        } else {
          map = base->asChecked<velox::MapVector>();
        }
        children_.push_back(
            std::make_unique<RecursiveIValueEncoder>(map->mapKeys()));
        children_.push_back(
            std::make_unique<RecursiveIValueEncoder>(map->mapValues()));
        break;
      }
      case velox::TypeKind::ROW: {
        const auto* row = base->asChecked<velox::RowVector>();
        const auto& rowType = type_->asRow();
        A11_CHECK(rowType.size() > 0, "Cannot encode an empty passthrough ROW");
        ids_.reserve(rowType.size());
        children_.reserve(rowType.size());
        for (velox::column_index_t i = 0; i < rowType.size(); ++i) {
          const auto id = parseIntegerName(rowType.nameOf(i));
          A11_CHECK(
              id.has_value(),
              "Recursive GenericNonTensor ROW child '{}' is not an integer ID",
              rowType.nameOf(i));
          ids_.push_back(*id);
          children_.push_back(
              std::make_unique<RecursiveIValueEncoder>(row->childAt(i)));
        }
        break;
      }
      default:
        break;
    }
  }

  GenericNonTensorPtr encode(VectorRange range) {
    std::vector<c10::IValue> values;
    values.reserve(range.size);
    for (vector_size_t i = range.offset; i < range.offset + range.size; ++i) {
      values.push_back(encodeRootElement(i));
    }
    return std::make_shared<GenericNonTensor>(std::move(values), rowType());
  }

 private:
  // Legacy binarySliceToIValue batches top-level VARBINARY rows as
  // Optional[Tensor]; a Tensor-typed list cannot pickle a null row. Nested
  // binary values keep the legacy Tensor type.
  c10::TypePtr rowType() const {
    if (type_->kind() == velox::TypeKind::VARBINARY) {
      return c10::OptionalType::create(ivalueType_);
    }
    return ivalueType_;
  }

  c10::IValue encodeRootElement(vector_size_t index) const {
    if (type_->kind() == velox::TypeKind::BOOLEAN &&
        !decoded_->isNullAt(index)) {
      // GenericNonTensor validates top-level values against the declared
      // legacy IntType, so the root BOOLEAN payload must use the Int tag.
      return static_cast<int64_t>(decoded_->valueAt<bool>(index));
    }
    return encodeElement(index);
  }

  vector_size_t baseIndex(vector_size_t index) const {
    return decoded_->isIdentityMapping() ? index : decoded_->index(index);
  }

  c10::IValue encodeBinary(vector_size_t index) const {
    const auto value = decoded_->valueAt<velox::StringView>(index);
    auto tensor = at::empty({static_cast<int64_t>(value.size())}, at::kByte);
    if (!value.empty()) {
      std::memcpy(
          tensor.mutable_data_ptr<uint8_t>(), value.data(), value.size());
    }
    return tensor;
  }

  c10::IValue encodeNumericArray(vector_size_t offset, vector_size_t size)
      const {
    const VectorRange range{offset, size};
    auto tensor = encodeDensePrimitive(
        encoder::NullHandling::ADD_MASK,
        *children_.at(0)->decoded_,
        RowRangesView::implicitOutputRows({&range, 1}),
        &children_.at(0)->inputStream_);
    const auto* dense = as<const DenseMaskedTensor>(tensor.get());
    return c10::ivalue::Tuple::create({dense->tensor(), dense->mask()});
  }

  c10::IValue encodeArray(vector_size_t index) const {
    const auto* array = decoded_->base()->asChecked<velox::ArrayVector>();
    const auto arrayIndex = baseIndex(index);
    const auto offset = array->offsetAt(arrayIndex);
    const auto size = array->sizeAt(arrayIndex);
    const auto& elementType = type_->asArray().elementType();
    if (isNumericKind(elementType->kind())) {
      return encodeNumericArray(offset, size);
    }

    // The legacy converter keeps null children as None while declaring the
    // surrounding list with its non-optional element type. Preserve that public
    // type/value contract until both encoders and downstream consumers migrate
    // together.
    c10::impl::GenericList list(children_.at(0)->ivalueType_);
    list.reserve(size);
    for (vector_size_t i = offset; i < offset + size; ++i) {
      list.push_back(children_.at(0)->encodeElement(i));
    }
    // NOLINTNEXTLINE(performance-move-const-arg)
    return c10::IValue(std::move(list));
  }

  c10::IValue encodeMap(vector_size_t index) const {
    const auto* map = normalizedMap_ != nullptr
        ? normalizedMap_.get()
        : decoded_->base()->asChecked<velox::MapVector>();
    const auto mapIndex = baseIndex(index);
    const auto offset = map->offsetAt(mapIndex);
    const auto size = map->sizeAt(mapIndex);
    c10::impl::GenericDict dict(
        children_.at(0)->ivalueType_, children_.at(1)->ivalueType_);
    dict.reserve(size);
    const auto& keyEncoder = children_.at(0);
    const auto& valueEncoder = children_.at(1);
    for (vector_size_t i = offset; i < offset + size; ++i) {
      if (keyEncoder->decoded_->isNullAt(i) ||
          valueEncoder->decoded_->isNullAt(i)) {
        // Legacy pairSliceToDict treats a null key or value as an absent entry.
        // Dict[K, V] cannot represent None unless V is explicitly optional, so
        // preserve that contract at every recursive map level.
        continue;
      }
      dict.insert(keyEncoder->encodeElement(i), valueEncoder->encodeElement(i));
    }
    // NOLINTNEXTLINE(performance-move-const-arg)
    return c10::IValue(std::move(dict));
  }

  c10::IValue encodeRow(vector_size_t index) const {
    const auto rowIndex = baseIndex(index);
    c10::impl::GenericDict dict(
        c10::IntType::get(), children_.at(0)->ivalueType_);
    dict.reserve(children_.size());
    for (size_t i = 0; i < children_.size(); ++i) {
      const auto& child = children_.at(i);
      if (!child->decoded_->isNullAt(rowIndex)) {
        dict.insert(ids_.at(i), child->encodeElement(rowIndex));
      }
    }
    // NOLINTNEXTLINE(performance-move-const-arg)
    return c10::IValue(std::move(dict));
  }

  c10::IValue encodeElement(vector_size_t index) const {
    if (decoded_->isNullAt(index)) {
      return c10::IValue();
    }
    switch (type_->kind()) {
      case velox::TypeKind::BOOLEAN:
        // The legacy converter declares nested BOOLEAN values as IntType but
        // preserves Bool-tagged IValues in container payloads. Match that
        // type/value contract: changing the tag to Int breaks map-key
        // equality for existing MAP<BOOLEAN, ...> pass-through columns.
        return decoded_->valueAt<bool>(index);
      case velox::TypeKind::TINYINT:
        return static_cast<int64_t>(decoded_->valueAt<int8_t>(index));
      case velox::TypeKind::SMALLINT:
        return static_cast<int64_t>(decoded_->valueAt<int16_t>(index));
      case velox::TypeKind::INTEGER:
        return static_cast<int64_t>(decoded_->valueAt<int32_t>(index));
      case velox::TypeKind::BIGINT:
        return decoded_->valueAt<int64_t>(index);
      case velox::TypeKind::REAL:
        return static_cast<double>(decoded_->valueAt<float>(index));
      case velox::TypeKind::DOUBLE:
        return decoded_->valueAt<double>(index);
      case velox::TypeKind::VARCHAR: {
        const auto value = decoded_->valueAt<velox::StringView>(index);
        return std::string(value.data(), value.size());
      }
      case velox::TypeKind::VARBINARY:
        return encodeBinary(index);
      case velox::TypeKind::ARRAY:
        return encodeArray(index);
      case velox::TypeKind::MAP:
        return encodeMap(index);
      case velox::TypeKind::ROW:
        return encodeRow(index);
      default:
        A11_FAIL(
            "Unsupported recursive GenericNonTensor type {}",
            type_->toString());
    }
  }

  velox::VectorPtr vector_;
  velox::TypePtr type_;
  std::unique_ptr<velox::DecodedVector> decoded_;
  // Type compilation is schema-only and recursive. Cache it once per node so
  // row encoding never allocates ListType, DictType, or TupleType objects.
  c10::TypePtr ivalueType_;
  velox::MapVectorPtr normalizedMap_;
  std::vector<std::unique_ptr<RecursiveIValueEncoder>> children_;
  std::vector<int64_t> ids_;
  // The view of this node's stream, built by the first numeric array read from
  // it and reused by the rest, so each array costs its own size rather than its
  // offset. Borrows from vector_, which this node holds.
  mutable InputStream inputStream_;
};

} // namespace

TensorPtr encodeRecursiveIValues(
    const velox::VectorPtr& vector,
    VectorRange range) {
  return RecursiveIValueEncoder(vector).encode(range);
}

} // namespace facebook::a11::detail
