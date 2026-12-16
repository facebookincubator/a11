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

#include "a11/TensorIValue.h"

#include <ATen/core/jit_type.h>

#include "a11/Casts.h"
#include "a11/DedupTensor.h"
#include "a11/DictTensor.h"
#include "a11/Exceptions.h"
#include "a11/GenericNonTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/StartEndOffsetTensor.h"
#include "a11/TensorAllocation.h"
#include "a11/TensorSerialization.h"

namespace facebook::a11 {
namespace {

void validateExplicitBatchSize(int64_t batchSize, const char* tensorType) {
  A11_CHECK_GE(batchSize, 0, "{} batch size must be nonnegative", tensorType);
}

} // namespace

// --- TensorIValue base ---

TensorPtr TensorIValue::a11Tensor() const {
  return impl_;
}

bool TensorIValue::isDenseMasked() const {
  return a11::is<DenseMaskedTensor>(a11Tensor());
}

bool TensorIValue::isDense() const {
  return a11::is<DenseTensor>(a11Tensor());
}

bool TensorIValue::isDenseWeighted() const {
  return a11::is<DenseWeightedTensor>(a11Tensor());
}

bool TensorIValue::isDedup() const {
  return a11::is<DedupTensor>(a11Tensor());
}

bool TensorIValue::isDict() const {
  return a11::is<DictStringTensor>(a11Tensor());
}

bool TensorIValue::isGeneric() const {
  return a11::is<GenericNonTensor>(a11Tensor());
}

bool TensorIValue::isDictInt() const {
  return a11::is<DictIntTensor>(a11Tensor());
}

bool TensorIValue::isList() const {
  return a11::is<ListTensor>(a11Tensor());
}

bool TensorIValue::isSparse() const {
  return a11::is<JaggedTensor>(a11Tensor());
}

bool TensorIValue::isKeyedJagged() const {
  return a11::is<KeyedJaggedTensor>(a11Tensor());
}

bool TensorIValue::isStartEndOffset() const {
  return a11::is<StartEndOffsetTensor>(a11Tensor());
}

c10::intrusive_ptr<DenseMaskedTensorIValue> TensorIValue::asDenseMasked() {
  return c10::make_intrusive<DenseMaskedTensorIValue>(
      a11::as<const DenseMaskedTensor>(a11Tensor()));
}

c10::intrusive_ptr<DenseTensorIValue> TensorIValue::asDense() {
  return c10::make_intrusive<DenseTensorIValue>(
      a11::as<const DenseTensor>(a11Tensor()));
}

c10::intrusive_ptr<DenseWeightedTensorIValue> TensorIValue::asDenseWeighted() {
  return c10::make_intrusive<DenseWeightedTensorIValue>(
      a11::as<const DenseWeightedTensor>(a11Tensor()));
}

c10::intrusive_ptr<DedupTensorIValue> TensorIValue::asDedup() {
  return c10::make_intrusive<DedupTensorIValue>(
      a11::as<const DedupTensor>(a11Tensor()));
}

c10::intrusive_ptr<DictTensorIValue> TensorIValue::asDict() {
  return c10::make_intrusive<DictTensorIValue>(
      a11::as<const DictStringTensor>(a11Tensor()));
}

c10::intrusive_ptr<GenericNonTensorIValue> TensorIValue::asGeneric() {
  return c10::make_intrusive<GenericNonTensorIValue>(
      a11::as<const GenericNonTensor>(a11Tensor()));
}

c10::intrusive_ptr<DictIntTensorIValue> TensorIValue::asDictInt() {
  return c10::make_intrusive<DictIntTensorIValue>(
      a11::as<const DictIntTensor>(a11Tensor()));
}

c10::intrusive_ptr<ListTensorIValue> TensorIValue::asList() {
  return c10::make_intrusive<ListTensorIValue>(
      a11::as<const ListTensor>(a11Tensor()));
}

c10::intrusive_ptr<JaggedTensorIValue> TensorIValue::asSparse() {
  return c10::make_intrusive<JaggedTensorIValue>(
      a11::as<const JaggedTensor>(a11Tensor()));
}

c10::intrusive_ptr<KeyedJaggedTensorIValue> TensorIValue::asKeyedJagged() {
  return c10::make_intrusive<KeyedJaggedTensorIValue>(
      a11::as<const KeyedJaggedTensor>(a11Tensor()));
}

c10::intrusive_ptr<StartEndOffsetTensorIValue>
TensorIValue::asStartEndOffset() {
  return c10::make_intrusive<StartEndOffsetTensorIValue>(
      a11::as<const StartEndOffsetTensor>(a11Tensor()));
}

// --- TensorIValue pickle ---

c10::IValue TensorIValue::getState() const {
  // LIST and DICT tagged states already include their logical batch size.
  // Delegating to the shared A11 serializer/decoder therefore preserves this
  // metadata without adding a second TorchBind-specific pickle schema.
  return impl_->toIValue();
}

c10::intrusive_ptr<TensorIValue> TensorIValue::fromState(
    const c10::IValue& state) {
  // A base wrapper whatever the tensor: the restored object is a base `Tensor`,
  // and toCustomClass<TensorIValue>() rejects the concrete wrappers.
  return c10::make_intrusive<TensorIValue>(tensorFromIValue(state));
}

// --- DenseMaskedTensorIValue ---

DenseMaskedTensorIValue::DenseMaskedTensorIValue(DenseMaskedTensorPtr impl) {
  impl_ = std::move(impl);
}

DenseMaskedTensorIValue::DenseMaskedTensorIValue(
    at::Tensor tensor,
    at::Tensor mask,
    int64_t batchDimension) {
  TORCH_CHECK(batchDimension >= 0, "batchDimension must be non-negative");
  impl_ = std::make_shared<DenseMaskedTensor>(
      std::move(tensor),
      std::move(mask),
      static_cast<uint32_t>(batchDimension));
}

at::Tensor DenseMaskedTensorIValue::tensor() const {
  return std::static_pointer_cast<const DenseMaskedTensor>(impl_)->tensor();
}

at::Tensor DenseMaskedTensorIValue::mask() const {
  return std::static_pointer_cast<const DenseMaskedTensor>(impl_)->mask();
}

int64_t DenseMaskedTensorIValue::batchDimension() const {
  return static_cast<int64_t>(
      std::static_pointer_cast<const DenseBaseShape>(impl_->shape())
          ->batchDimension());
}

std::tuple<at::Tensor, at::Tensor, int64_t> DenseMaskedTensorIValue::getState()
    const {
  return {tensor(), mask(), batchDimension()};
}

c10::intrusive_ptr<DenseMaskedTensorIValue> DenseMaskedTensorIValue::fromState(
    std::tuple<at::Tensor, at::Tensor, int64_t> state) {
  return c10::make_intrusive<DenseMaskedTensorIValue>(
      std::get<0>(state), std::get<1>(state), std::get<2>(state));
}

// --- DenseTensorIValue ---

DenseTensorIValue::DenseTensorIValue(DenseTensorPtr impl) {
  impl_ = std::move(impl);
}

DenseTensorIValue::DenseTensorIValue(
    at::Tensor tensor,
    int64_t batchDimension) {
  TORCH_CHECK(batchDimension >= 0, "batchDimension must be non-negative");
  impl_ = std::make_shared<DenseTensor>(
      std::move(tensor), static_cast<uint32_t>(batchDimension));
}

at::Tensor DenseTensorIValue::tensor() const {
  return std::static_pointer_cast<const DenseTensor>(impl_)->tensor();
}

int64_t DenseTensorIValue::batchDimension() const {
  return static_cast<int64_t>(
      std::static_pointer_cast<const DenseBaseShape>(impl_->shape())
          ->batchDimension());
}

std::tuple<at::Tensor, int64_t> DenseTensorIValue::getState() const {
  return {tensor(), batchDimension()};
}

c10::intrusive_ptr<DenseTensorIValue> DenseTensorIValue::fromState(
    std::tuple<at::Tensor, int64_t> state) {
  return c10::make_intrusive<DenseTensorIValue>(
      std::get<0>(state), std::get<1>(state));
}

// --- StartEndOffsetTensorIValue ---

StartEndOffsetTensorIValue::StartEndOffsetTensorIValue(
    StartEndOffsetTensorPtr impl) {
  impl_ = std::move(impl);
}

StartEndOffsetTensorIValue::StartEndOffsetTensorIValue(at::Tensor tensor) {
  impl_ = std::make_shared<StartEndOffsetTensor>(std::move(tensor));
}

at::Tensor StartEndOffsetTensorIValue::tensor() const {
  return std::static_pointer_cast<const StartEndOffsetTensor>(impl_)->tensor();
}

int64_t StartEndOffsetTensorIValue::batchDimension() const {
  return 0;
}

c10::IValue StartEndOffsetTensorIValue::getState() const {
  return impl_->toIValue();
}

c10::intrusive_ptr<StartEndOffsetTensorIValue>
StartEndOffsetTensorIValue::fromState(const c10::IValue& state) {
  auto tensor = tensorFromIValue(state);
  auto startEndOffset =
      std::dynamic_pointer_cast<const StartEndOffsetTensor>(tensor);
  A11_CHECK(
      startEndOffset,
      "StartEndOffsetTensorIValue::fromState: expected StartEndOffsetTensor");
  return c10::make_intrusive<StartEndOffsetTensorIValue>(
      std::move(startEndOffset));
}

// --- DenseWeightedTensorIValue ---

DenseWeightedTensorIValue::DenseWeightedTensorIValue(
    DenseWeightedTensorPtr impl) {
  impl_ = std::move(impl);
}

DenseWeightedTensorIValue::DenseWeightedTensorIValue(
    at::Tensor tensor,
    at::Tensor weights,
    int64_t batchDimension) {
  TORCH_CHECK(batchDimension >= 0, "batchDimension must be non-negative");
  impl_ = std::make_shared<DenseWeightedTensor>(
      std::move(tensor),
      std::move(weights),
      static_cast<uint32_t>(batchDimension));
}

at::Tensor DenseWeightedTensorIValue::tensor() const {
  return std::static_pointer_cast<const DenseWeightedTensor>(impl_)->tensor();
}

at::Tensor DenseWeightedTensorIValue::weights() const {
  return std::static_pointer_cast<const DenseWeightedTensor>(impl_)->weights();
}

int64_t DenseWeightedTensorIValue::batchDimension() const {
  return static_cast<int64_t>(
      std::static_pointer_cast<const DenseBaseShape>(impl_->shape())
          ->batchDimension());
}

std::tuple<at::Tensor, at::Tensor, int64_t>
DenseWeightedTensorIValue::getState() const {
  return {tensor(), weights(), batchDimension()};
}

c10::intrusive_ptr<DenseWeightedTensorIValue>
DenseWeightedTensorIValue::fromState(
    std::tuple<at::Tensor, at::Tensor, int64_t> state) {
  return c10::make_intrusive<DenseWeightedTensorIValue>(
      std::get<0>(state), std::get<1>(state), std::get<2>(state));
}

namespace {

c10::intrusive_ptr<TensorIValue> extractTensorIValue(
    const c10::IValue& ivalue) {
  TORCH_CHECK(ivalue.isObject(), "Expected an a11 tensor custom class IValue");
  auto capsule = ivalue.toObjectRef().getSlot(0).toCapsule();
  auto* base = dynamic_cast<TensorIValue*>(capsule.get());
  TORCH_CHECK(base, "IValue is not an a11 tensor custom class");
  return c10::intrusive_ptr<TensorIValue>::unsafe_reclaim_from_nonowning(base);
}

} // namespace

// --- GenericNonTensorIValue ---

GenericNonTensorIValue::GenericNonTensorIValue() {
  impl_ = std::make_shared<GenericNonTensor>(std::vector<c10::IValue>{});
}

GenericNonTensorIValue::GenericNonTensorIValue(GenericNonTensorPtr impl) {
  impl_ = std::move(impl);
}

GenericNonTensorIValue::GenericNonTensorIValue(const c10::IValue& values) {
  TORCH_CHECK(values.isList(), "GenericNonTensor values must be a list");
  const auto list = values.toList();
  const auto& listElementType = list.elementType();
  std::vector<c10::IValue> vec;
  vec.reserve(list.size());
  for (const auto& v : values.toListRef()) {
    vec.push_back(v);
  }
  impl_ = std::make_shared<GenericNonTensor>(std::move(vec), listElementType);
}

int64_t GenericNonTensorIValue::size() const {
  return impl_->batchSize();
}

c10::IValue GenericNonTensorIValue::get(int64_t index) const {
  const auto gnt = std::static_pointer_cast<const GenericNonTensor>(impl_);
  A11_CHECK(
      index >= 0 && index < gnt->batchSize(),
      "GenericNonTensor index out of range: {}",
      index);
  return gnt->values()[static_cast<size_t>(index)];
}

c10::intrusive_ptr<GenericNonTensorIValue> GenericNonTensorIValue::empty() {
  return c10::make_intrusive<GenericNonTensorIValue>();
}

c10::intrusive_ptr<GenericNonTensorIValue> GenericNonTensorIValue::fromState(
    const c10::IValue& state) {
  auto tensor = tensorFromIValue(state);
  auto gnt = std::dynamic_pointer_cast<const GenericNonTensor>(tensor);
  A11_CHECK(
      gnt, "GenericNonTensorIValue::fromState: expected GenericNonTensor");
  return c10::make_intrusive<GenericNonTensorIValue>(std::move(gnt));
}

// --- ListTensorIValue ---

ListTensorIValue::ListTensorIValue() {
  impl_ = std::make_shared<ListTensor>(std::vector<TensorPtr>{});
}

ListTensorIValue::ListTensorIValue(std::shared_ptr<const ListTensor> impl) {
  impl_ = std::move(impl);
}

ListTensorIValue::ListTensorIValue(
    const c10::IValue& elements,
    std::optional<int64_t> batchSize) {
  if (batchSize) {
    validateExplicitBatchSize(*batchSize, "ListTensor");
  }
  TORCH_CHECK(elements.isList(), "ListTensor elements must be a list");
  std::vector<TensorPtr> tensorElements;
  const auto list = elements.toListRef();
  tensorElements.reserve(list.size());
  for (const auto& element : list) {
    tensorElements.push_back(extractTensorIValue(element)->a11Tensor());
  }
  impl_ = std::make_shared<ListTensor>(std::move(tensorElements), batchSize);
}

int64_t ListTensorIValue::size() const {
  return static_cast<int64_t>(
      std::static_pointer_cast<const ListTensor>(impl_)->size());
}

int64_t ListTensorIValue::batchSize() const {
  return impl_->batchSize();
}

c10::intrusive_ptr<TensorIValue> ListTensorIValue::get(int64_t index) const {
  const auto list = std::static_pointer_cast<const ListTensor>(impl_);
  A11_CHECK(
      index >= 0 && index < static_cast<int64_t>(list->size()),
      "ListTensor index out of range: {}",
      index);
  return c10::make_intrusive<TensorIValue>(
      list->at(static_cast<uint32_t>(index)));
}

c10::intrusive_ptr<ListTensorIValue> ListTensorIValue::empty(
    int64_t batchSize) {
  validateExplicitBatchSize(batchSize, "ListTensor");
  return c10::make_intrusive<ListTensorIValue>(
      std::make_shared<ListTensor>(std::vector<TensorPtr>{}, batchSize));
}

c10::intrusive_ptr<ListTensorIValue> ListTensorIValue::fromState(
    const c10::IValue& state) {
  auto tensor = tensorFromIValue(state);
  auto list = std::dynamic_pointer_cast<const ListTensor>(tensor);
  A11_CHECK(list, "ListTensorIValue::fromState: expected ListTensor");
  return c10::make_intrusive<ListTensorIValue>(std::move(list));
}

// --- DedupTensorIValue ---

DedupTensorIValue::DedupTensorIValue(std::shared_ptr<const DedupTensor> impl) {
  values_ = extractTensorIValue(tensorPtrToIValue(impl->values()));
  impl_ = std::move(impl);
}

DedupTensorIValue::DedupTensorIValue(c10::IValue values, at::Tensor indices) {
  values_ = extractTensorIValue(values);
  impl_ =
      std::make_shared<DedupTensor>(values_->a11Tensor(), std::move(indices));
}

c10::intrusive_ptr<TensorIValue> DedupTensorIValue::values() const {
  return values_;
}

at::Tensor DedupTensorIValue::indices() const {
  return std::static_pointer_cast<const DedupTensor>(impl_)->indices();
}

c10::intrusive_ptr<DedupTensorIValue> DedupTensorIValue::fromState(
    const c10::IValue& state) {
  auto tensor = tensorFromIValue(state);
  auto dedup = std::dynamic_pointer_cast<const DedupTensor>(tensor);
  A11_CHECK(dedup, "DedupTensorIValue::fromState: expected DedupTensor");
  return c10::make_intrusive<DedupTensorIValue>(std::move(dedup));
}

// --- DictTensorIValue ---

DictTensorIValue::DictTensorIValue() {
  impl_ = std::make_shared<DictStringTensor>(
      std::vector<DictStringTensor::TEntry>{}, 0);
}

DictTensorIValue::DictTensorIValue(
    std::shared_ptr<const DictStringTensor> impl) {
  impl_ = std::move(impl);
}

DictTensorIValue::DictTensorIValue(
    const c10::IValue& entries,
    std::optional<int64_t> batchSize) {
  if (batchSize) {
    validateExplicitBatchSize(*batchSize, "DictTensor");
  }
  TORCH_CHECK(entries.isGenericDict(), "DictTensor entries must be a dict");
  auto dict = entries.toGenericDict();
  if (dict.size() == 0) {
    impl_ = std::make_shared<DictStringTensor>(
        std::vector<DictStringTensor::TEntry>{}, batchSize.value_or(0));
    return;
  }
  TORCH_CHECK(
      dict.keyType()->kind() == c10::TypeKind::StringType,
      "DictTensor entries must have string keys");
  std::vector<DictStringTensor::TEntry> dictEntries;
  dictEntries.reserve(dict.size());
  for (const auto& entry : dict) {
    dictEntries.emplace_back(
        entry.key().toStringRef(),
        extractTensorIValue(entry.value())->a11Tensor());
  }
  impl_ = std::make_shared<DictStringTensor>(std::move(dictEntries), batchSize);
}

int64_t DictTensorIValue::size() const {
  return static_cast<int64_t>(
      std::static_pointer_cast<const DictStringTensor>(impl_)->size());
}

int64_t DictTensorIValue::batchSize() const {
  return impl_->batchSize();
}

c10::List<std::string> DictTensorIValue::keys() const {
  const auto dict = std::static_pointer_cast<const DictStringTensor>(impl_);
  c10::List<std::string> keys;
  keys.reserve(dict->size());
  for (uint32_t i = 0; i < dict->size(); ++i) {
    keys.push_back(dict->keyAt(i));
  }
  return keys;
}

bool DictTensorIValue::contains(const std::string& key) const {
  const auto dict = std::static_pointer_cast<const DictStringTensor>(impl_);
  return dict->get(key) != nullptr;
}

c10::intrusive_ptr<TensorIValue> DictTensorIValue::get(
    const std::string& key) const {
  const auto dict = std::static_pointer_cast<const DictStringTensor>(impl_);
  const auto& value = dict->get(key);
  A11_CHECK(value != nullptr, "DictTensor key not found: {}", key);
  return c10::make_intrusive<TensorIValue>(value);
}

c10::intrusive_ptr<DictTensorIValue> DictTensorIValue::empty(
    int64_t batchSize) {
  validateExplicitBatchSize(batchSize, "DictTensor");
  return c10::make_intrusive<DictTensorIValue>(
      std::make_shared<DictStringTensor>(
          std::vector<DictStringTensor::TEntry>{}, batchSize));
}

c10::intrusive_ptr<DictTensorIValue> DictTensorIValue::fromState(
    const c10::IValue& state) {
  auto tensor = tensorFromIValue(state);
  auto dict = std::dynamic_pointer_cast<const DictStringTensor>(tensor);
  A11_CHECK(dict, "DictTensorIValue::fromState: expected DictTensor");
  return c10::make_intrusive<DictTensorIValue>(std::move(dict));
}

// --- DictIntTensorIValue ---

DictIntTensorIValue::DictIntTensorIValue() {
  impl_ =
      std::make_shared<DictIntTensor>(std::vector<DictIntTensor::TEntry>{}, 0);
}

DictIntTensorIValue::DictIntTensorIValue(
    std::shared_ptr<const DictIntTensor> impl) {
  impl_ = std::move(impl);
}

DictIntTensorIValue::DictIntTensorIValue(
    const c10::IValue& entries,
    std::optional<int64_t> batchSize) {
  if (batchSize) {
    validateExplicitBatchSize(*batchSize, "DictIntTensor");
  }
  TORCH_CHECK(entries.isGenericDict(), "DictIntTensor entries must be a dict");
  auto dict = entries.toGenericDict();
  if (dict.size() == 0) {
    impl_ = std::make_shared<DictIntTensor>(
        std::vector<DictIntTensor::TEntry>{}, batchSize.value_or(0));
    return;
  }
  TORCH_CHECK(
      dict.keyType()->kind() == c10::TypeKind::IntType,
      "DictIntTensor entries must have int keys");
  std::vector<DictIntTensor::TEntry> dictEntries;
  dictEntries.reserve(dict.size());
  for (const auto& entry : dict) {
    dictEntries.emplace_back(
        entry.key().toInt(), extractTensorIValue(entry.value())->a11Tensor());
  }
  impl_ = std::make_shared<DictIntTensor>(std::move(dictEntries), batchSize);
}

int64_t DictIntTensorIValue::size() const {
  return static_cast<int64_t>(
      std::static_pointer_cast<const DictIntTensor>(impl_)->size());
}

int64_t DictIntTensorIValue::batchSize() const {
  return impl_->batchSize();
}

c10::List<int64_t> DictIntTensorIValue::keys() const {
  const auto dict = std::static_pointer_cast<const DictIntTensor>(impl_);
  c10::List<int64_t> keys;
  keys.reserve(dict->size());
  for (uint32_t i = 0; i < dict->size(); ++i) {
    keys.push_back(dict->keyAt(i));
  }
  return keys;
}

bool DictIntTensorIValue::contains(int64_t key) const {
  const auto dict = std::static_pointer_cast<const DictIntTensor>(impl_);
  return dict->get(key) != nullptr;
}

c10::intrusive_ptr<TensorIValue> DictIntTensorIValue::get(int64_t key) const {
  const auto dict = std::static_pointer_cast<const DictIntTensor>(impl_);
  const auto& value = dict->get(key);
  A11_CHECK(value != nullptr, "DictIntTensor key not found: {}", key);
  return c10::make_intrusive<TensorIValue>(value);
}

c10::intrusive_ptr<DictIntTensorIValue> DictIntTensorIValue::empty(
    int64_t batchSize) {
  validateExplicitBatchSize(batchSize, "DictIntTensor");
  return c10::make_intrusive<DictIntTensorIValue>(
      std::make_shared<DictIntTensor>(
          std::vector<DictIntTensor::TEntry>{}, batchSize));
}

c10::intrusive_ptr<DictIntTensorIValue> DictIntTensorIValue::fromState(
    const c10::IValue& state) {
  auto tensor = tensorFromIValue(state);
  auto dict = std::dynamic_pointer_cast<const DictIntTensor>(tensor);
  A11_CHECK(dict, "DictIntTensorIValue::fromState: expected DictIntTensor");
  return c10::make_intrusive<DictIntTensorIValue>(std::move(dict));
}

// --- tensorPtrToIValue ---

c10::IValue tensorPtrToIValue(const TensorPtr& tensor) {
  A11_CHECK(tensor, "tensorPtrToIValue: null TensorPtr");

  if (auto p = try_as<DenseMaskedTensor>(tensor)) {
    return c10::IValue(
        c10::make_intrusive<DenseMaskedTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<DenseWeightedTensor>(tensor)) {
    return c10::IValue(
        c10::make_intrusive<DenseWeightedTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<StartEndOffsetTensor>(tensor)) {
    return c10::IValue(
        c10::make_intrusive<StartEndOffsetTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<DenseTensor>(tensor)) {
    return c10::IValue(c10::make_intrusive<DenseTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<DedupTensor>(tensor)) {
    return c10::IValue(c10::make_intrusive<DedupTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<DictIntTensor>(tensor)) {
    return c10::IValue(c10::make_intrusive<DictIntTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<DictStringTensor>(tensor)) {
    return c10::IValue(c10::make_intrusive<DictTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<GenericNonTensor>(tensor)) {
    return c10::IValue(
        c10::make_intrusive<GenericNonTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<ListTensor>(tensor)) {
    return c10::IValue(c10::make_intrusive<ListTensorIValue>(std::move(p)));
  }
  if (auto p = try_as<JaggedTensor>(tensor)) {
    return c10::IValue(c10::make_intrusive<JaggedTensorIValue>(std::move(p)));
  }
  if (auto* di = try_as<DictIntTensor>(tensor.get())) {
    c10::impl::GenericDict dict(c10::IntType::get(), c10::AnyType::get());
    for (uint32_t i = 0; i < di->size(); ++i) {
      dict.insert(di->keyAt(i), tensorPtrToIValue(di->valueAt(i)));
    }
    return c10::IValue(std::move(dict));
  }
  // Fallback for types without a concrete torchbind wrapper.
  return c10::IValue(c10::make_intrusive<TensorIValue>(tensor));
}

// --- JaggedTensorIValue ---

JaggedTensorIValue::JaggedTensorIValue(
    const c10::IValue& values,
    at::Tensor boundaries,
    int64_t boundaryRepr) {
  values_ = extractTensorIValue(values);
  impl_ = std::make_shared<JaggedTensor>(
      values_->a11Tensor(),
      std::move(boundaries),
      jaggedReprFromCode(boundaryRepr));
}

JaggedTensorIValue::JaggedTensorIValue(
    std::shared_ptr<const JaggedTensor> impl) {
  values_ = extractTensorIValue(tensorPtrToIValue(impl->values()));
  impl_ = std::move(impl);
}

c10::intrusive_ptr<TensorIValue> JaggedTensorIValue::values() const {
  return values_;
}

at::Tensor JaggedTensorIValue::offsets() const {
  return std::static_pointer_cast<const JaggedTensor>(impl_)->offsets();
}

at::Tensor JaggedTensorIValue::boundaries() const {
  return std::static_pointer_cast<const JaggedTensor>(impl_)->boundaries();
}

int64_t JaggedTensorIValue::boundaryRepr() const {
  return static_cast<int64_t>(
      std::static_pointer_cast<const JaggedTensor>(impl_)->repr());
}

at::Tensor JaggedTensorIValue::offsetsToLengths() const {
  return std::static_pointer_cast<const JaggedTensor>(impl_)
      ->offsets_to_lengths();
}

c10::intrusive_ptr<JaggedTensorIValue> JaggedTensorIValue::fromState(
    const c10::IValue& state) {
  auto tensor = tensorFromIValue(state);
  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(tensor);
  A11_CHECK(jagged, "JaggedTensorIValue::fromState: expected JaggedTensor");
  return c10::make_intrusive<JaggedTensorIValue>(std::move(jagged));
}

// --- KeyedJaggedTensorIValue ---

KeyedJaggedTensorIValue::KeyedJaggedTensorIValue(
    const c10::List<std::string>& keys,
    at::Tensor lengths,
    const c10::IValue& values) {
  values_ = extractTensorIValue(values);
  impl_ = std::make_shared<KeyedJaggedTensor>(
      keys.vec(), std::move(lengths), values_->a11Tensor());
}

KeyedJaggedTensorIValue::KeyedJaggedTensorIValue(
    std::shared_ptr<const KeyedJaggedTensor> impl) {
  values_ = extractTensorIValue(tensorPtrToIValue(impl->values()));
  impl_ = std::move(impl);
}

c10::List<std::string> KeyedJaggedTensorIValue::keys() const {
  const auto& keys =
      std::static_pointer_cast<const KeyedJaggedTensor>(impl_)->keys();
  c10::List<std::string> result;
  result.reserve(keys.size());
  for (const auto& key : keys) {
    result.push_back(key);
  }
  return result;
}

at::Tensor KeyedJaggedTensorIValue::lengths() const {
  return std::static_pointer_cast<const KeyedJaggedTensor>(impl_)->lengths();
}

at::Tensor KeyedJaggedTensorIValue::flatLengths() const {
  return std::static_pointer_cast<const KeyedJaggedTensor>(impl_)
      ->flatLengths();
}

at::Tensor KeyedJaggedTensorIValue::lengthPerKey() const {
  return std::static_pointer_cast<const KeyedJaggedTensor>(impl_)
      ->lengthPerKey();
}

c10::intrusive_ptr<TensorIValue> KeyedJaggedTensorIValue::values() const {
  return values_;
}

c10::intrusive_ptr<KeyedJaggedTensorIValue> KeyedJaggedTensorIValue::fromState(
    const c10::IValue& state) {
  auto tensor = tensorFromIValue(state);
  auto keyedJagged = std::dynamic_pointer_cast<const KeyedJaggedTensor>(tensor);
  A11_CHECK(
      keyedJagged,
      "KeyedJaggedTensorIValue::fromState: expected KeyedJaggedTensor");
  return c10::make_intrusive<KeyedJaggedTensorIValue>(std::move(keyedJagged));
}

TensorPtr unpackA11Tensor(const c10::IValue& ivalue) {
  A11_CHECK(
      ivalue.isObject(), "unpackA11Tensor: expected a custom class IValue");
  auto capsule = ivalue.toObjectRef().getSlot(0).toCapsule();
  auto* wrapper = dynamic_cast<TensorIValue*>(capsule.get());
  A11_CHECK(
      wrapper,
      "unpackA11Tensor: expected a11 tensor custom class but got '{}'",
      ivalue.toObjectRef().type()->name()->qualifiedName());
  return wrapper->a11Tensor();
}

// --- TorchScript registration ------------------------------------------------
// Maps camelCase C++ methods to snake_case TorchScript names.

TORCH_LIBRARY(a11, m) {
  // Base class — registered so JaggedTensor.values() can return it.
  // The as_* downcast methods are added after derived types are registered.
  auto tensorBase =
      m.class_<TensorIValue>("Tensor")
          .def("is_dense_masked", &TensorIValue::isDenseMasked)
          .def("is_dense", &TensorIValue::isDense)
          .def("is_dense_weighted", &TensorIValue::isDenseWeighted)
          .def("is_dedup", &TensorIValue::isDedup)
          .def("is_dict", &TensorIValue::isDict)
          .def("is_generic", &TensorIValue::isGeneric)
          .def("is_dict_int", &TensorIValue::isDictInt)
          .def("is_list", &TensorIValue::isList)
          .def("is_sparse", &TensorIValue::isSparse)
          .def("is_keyed_jagged", &TensorIValue::isKeyedJagged)
          .def("is_start_end_offset", &TensorIValue::isStartEndOffset)
          .def_pickle(
              [](const c10::intrusive_ptr<TensorIValue>& self) {
                return self->getState();
              },
              [](const c10::IValue& state) {
                return TensorIValue::fromState(state);
              });

  // Dense types.
  // NOTE: the masked dense type is registered as "DenseMaskedTensor" (renamed
  // from "DenseTensor"). TorchScript modules saved before this rename reference
  // the old qualified name `__torch__.torch.classes.a11.DenseTensor` in their
  // graph type tables and must be re-published from source to load against this
  // registration. A stale artifact that still names `DenseTensor` will not bind
  // here silently: the plain-dense fromState (2-tuple) and this masked
  // fromState (3-tuple {tensor, mask, batchDim}) have different arities, so a
  // mismatched load fails loudly rather than deserializing the wrong type.
  m.class_<DenseMaskedTensorIValue>("DenseMaskedTensor")
      .def(torch::init<at::Tensor, at::Tensor, int64_t>())
      .def("tensor", &DenseMaskedTensorIValue::tensor)
      .def("mask", &DenseMaskedTensorIValue::mask)
      .def("batch_dimension", &DenseMaskedTensorIValue::batchDimension)
      .def_pickle(
          [](const c10::intrusive_ptr<DenseMaskedTensorIValue>& self) {
            return self->getState();
          },
          [](std::tuple<at::Tensor, at::Tensor, int64_t> state) {
            return DenseMaskedTensorIValue::fromState(std::move(state));
          });

  // NOTE: the plain (no-mask) dense type is registered as "DenseTensor"
  // (renamed from "DenseNoMaskTensor"). TorchScript modules saved before this
  // rename reference the old qualified name `__torch__.torch.classes.a11.
  // DenseNoMaskTensor` and must be re-published from source. Note the name
  // "DenseTensor" previously referred to the masked type (now
  // "DenseMaskedTensor", see above); a stale artifact that named "DenseTensor"
  // for the masked type will not bind here silently — its 3-tuple pickle state
  // mismatches this plain 2-tuple fromState and fails loudly.
  m.class_<DenseTensorIValue>("DenseTensor")
      .def(torch::init<at::Tensor, int64_t>())
      .def("tensor", &DenseTensorIValue::tensor)
      .def("batch_dimension", &DenseTensorIValue::batchDimension)
      .def_pickle(
          [](const c10::intrusive_ptr<DenseTensorIValue>& self) {
            return self->getState();
          },
          [](std::tuple<at::Tensor, int64_t> state) {
            return DenseTensorIValue::fromState(std::move(state));
          });

  m.class_<StartEndOffsetTensorIValue>("StartEndOffsetTensor")
      .def(torch::init<at::Tensor>())
      .def("tensor", &StartEndOffsetTensorIValue::tensor)
      .def("batch_dimension", &StartEndOffsetTensorIValue::batchDimension)
      .def_pickle(
          [](const c10::intrusive_ptr<StartEndOffsetTensorIValue>& self) {
            return self->getState();
          },
          [](const c10::IValue& state) {
            return StartEndOffsetTensorIValue::fromState(state);
          });

  m.class_<DenseWeightedTensorIValue>("DenseWeightedTensor")
      .def(torch::init<at::Tensor, at::Tensor, int64_t>())
      .def("tensor", &DenseWeightedTensorIValue::tensor)
      .def("weights", &DenseWeightedTensorIValue::weights)
      .def("batch_dimension", &DenseWeightedTensorIValue::batchDimension)
      .def_pickle(
          [](const c10::intrusive_ptr<DenseWeightedTensorIValue>& self) {
            return self->getState();
          },
          [](std::tuple<at::Tensor, at::Tensor, int64_t> state) {
            return DenseWeightedTensorIValue::fromState(std::move(state));
          });

  // List and dedup types.
  m.class_<ListTensorIValue>("ListTensor")
      .def(
          torch::init<c10::IValue, std::optional<int64_t>>(),
          "",
          {torch::arg("elements"),
           torch::arg("batch_size") = torch::arg::none()})
      .def_static(
          "empty", &ListTensorIValue::empty, "", {torch::arg("batch_size") = 0})
      .def("size", &ListTensorIValue::size)
      .def("batch_size", &ListTensorIValue::batchSize)
      .def("get", &ListTensorIValue::get)
      .def_pickle(
          [](const c10::intrusive_ptr<ListTensorIValue>& self) {
            return self->getState();
          },
          [](const c10::IValue& state) {
            return ListTensorIValue::fromState(state);
          });

  m.class_<DedupTensorIValue>("DedupTensor")
      .def(torch::init<c10::IValue, at::Tensor>())
      .def("values", &DedupTensorIValue::values)
      .def("indices", &DedupTensorIValue::indices)
      .def_pickle(
          [](const c10::intrusive_ptr<DedupTensorIValue>& self) {
            return self->getState();
          },
          [](const c10::IValue& state) {
            return DedupTensorIValue::fromState(state);
          });

  // String-keyed dict type.
  m.class_<DictTensorIValue>("DictTensor")
      .def(
          torch::init<c10::IValue, std::optional<int64_t>>(),
          "",
          {torch::arg("entries"),
           torch::arg("batch_size") = torch::arg::none()})
      .def_static(
          "empty", &DictTensorIValue::empty, "", {torch::arg("batch_size") = 0})
      .def("size", &DictTensorIValue::size)
      .def("batch_size", &DictTensorIValue::batchSize)
      .def("keys", &DictTensorIValue::keys)
      .def("contains", &DictTensorIValue::contains)
      .def("get", &DictTensorIValue::get)
      .def_pickle(
          [](const c10::intrusive_ptr<DictTensorIValue>& self) {
            return self->getState();
          },
          [](const c10::IValue& state) {
            return DictTensorIValue::fromState(state);
          });

  // Generic non-tensor type.
  m.class_<GenericNonTensorIValue>("GenericNonTensor")
      .def(torch::init<c10::IValue>())
      .def_static("empty", &GenericNonTensorIValue::empty)
      .def("size", &GenericNonTensorIValue::size)
      .def("get", &GenericNonTensorIValue::get)
      .def_pickle(
          [](const c10::intrusive_ptr<GenericNonTensorIValue>& self) {
            return self->getState();
          },
          [](const c10::IValue& state) {
            return GenericNonTensorIValue::fromState(state);
          });

  // Int-keyed dict type (for sparse feature-id dicts).
  m.class_<DictIntTensorIValue>("DictIntTensor")
      .def(
          torch::init<c10::IValue, std::optional<int64_t>>(),
          "",
          {torch::arg("entries"),
           torch::arg("batch_size") = torch::arg::none()})
      .def_static(
          "empty",
          &DictIntTensorIValue::empty,
          "",
          {torch::arg("batch_size") = 0})
      .def("size", &DictIntTensorIValue::size)
      .def("batch_size", &DictIntTensorIValue::batchSize)
      .def("keys", &DictIntTensorIValue::keys)
      .def("contains", &DictIntTensorIValue::contains)
      .def("get", &DictIntTensorIValue::get)
      .def_pickle(
          [](const c10::intrusive_ptr<DictIntTensorIValue>& self) {
            return self->getState();
          },
          [](const c10::IValue& state) {
            return DictIntTensorIValue::fromState(state);
          });

  // Jagged (variable-length) types. The torchbind class is registered as
  // "JaggedTensor" (matching the C++ type and the Python `torch.classes.a11`
  // name). NOTE: this is the new name — TorchScript modules saved before this
  // rename reference the old qualified name `__torch__.torch.classes.a11.
  // SparseTensor` in their graph type tables and must be re-published from
  // source to load against this registration.
  m.class_<JaggedTensorIValue>("JaggedTensor")
      // `boundary_repr` takes the integer form of JaggedRepr -- TorchScript has
      // no enum type -- and defaults to Offsets, so every two-argument call
      // site keeps its meaning. A producer whose legacy form is per-row lengths
      // passes Lengths(1) and the buffer then travels unconverted:
      // offsets_to_lengths() hands it back verbatim and cat() concatenates it
      // with no offset shift.
      .def(
          torch::init<c10::IValue, at::Tensor, int64_t>(),
          "",
          {torch::arg("values"),
           torch::arg("boundaries"),
           torch::arg("boundary_repr") =
               static_cast<int64_t>(JaggedRepr::Offsets)})
      .def("values", &JaggedTensorIValue::values)
      .def("offsets", &JaggedTensorIValue::offsets)
      .def("boundaries", &JaggedTensorIValue::boundaries)
      .def("boundary_repr", &JaggedTensorIValue::boundaryRepr)
      .def("offsets_to_lengths", &JaggedTensorIValue::offsetsToLengths)
      .def_pickle(
          [](const c10::intrusive_ptr<JaggedTensorIValue>& self) {
            return self->getState();
          },
          [](const c10::IValue& state) {
            return JaggedTensorIValue::fromState(state);
          });

  // Keyed jagged (TorchRec KJT layout) type.
  m.class_<KeyedJaggedTensorIValue>("KeyedJaggedTensor")
      .def(torch::init<c10::List<std::string>, at::Tensor, c10::IValue>())
      .def("keys", &KeyedJaggedTensorIValue::keys)
      .def("lengths", &KeyedJaggedTensorIValue::lengths)
      .def("flat_lengths", &KeyedJaggedTensorIValue::flatLengths)
      .def("length_per_key", &KeyedJaggedTensorIValue::lengthPerKey)
      .def("values", &KeyedJaggedTensorIValue::values)
      .def_pickle(
          [](const c10::intrusive_ptr<KeyedJaggedTensorIValue>& self) {
            return self->getState();
          },
          [](const c10::IValue& state) {
            return KeyedJaggedTensorIValue::fromState(state);
          });

  // Downcast methods — now that derived types are registered, the return
  // types are known to the type system.
  tensorBase.def("as_dense_masked", &TensorIValue::asDenseMasked)
      .def("as_dense", &TensorIValue::asDense)
      .def("as_dense_weighted", &TensorIValue::asDenseWeighted)
      .def("as_dedup", &TensorIValue::asDedup)
      .def("as_dict", &TensorIValue::asDict)
      .def("as_generic", &TensorIValue::asGeneric)
      .def("as_dict_int", &TensorIValue::asDictInt)
      .def("as_list", &TensorIValue::asList)
      .def("as_sparse", &TensorIValue::asSparse)
      .def("as_keyed_jagged", &TensorIValue::asKeyedJagged)
      .def("as_start_end_offset", &TensorIValue::asStartEndOffset);
}

} // namespace facebook::a11
