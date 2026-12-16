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

#include <optional>

#include <ATen/TensorOptions.h>
#include <torch/custom_class.h>

#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/StartEndOffsetTensor.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// Forward declarations for downcast return types.
class DenseMaskedTensorIValue;
class DenseTensorIValue;
class DenseWeightedTensorIValue;
class DedupTensorIValue;
class DictTensorIValue;
class GenericNonTensorIValue;
class DictIntTensorIValue;
class ListTensorIValue;
class JaggedTensorIValue;
class KeyedJaggedTensorIValue;
class StartEndOffsetTensorIValue;

/// Intermediate base class for torchbind wrappers that hold an a11::TensorPtr.
/// Registered with TorchScript as "Tensor" so it can be used as a return type
/// (e.g. JaggedTensor.values()). Callers use is*/as* to downcast.
class TensorIValue : public torch::CustomClassHolder {
 public:
  TensorIValue() = default;
  explicit TensorIValue(TensorPtr tensor) : impl_(std::move(tensor)) {}

  TensorPtr a11Tensor() const;

  // Runtime type checks.
  bool isDenseMasked() const;
  bool isDense() const;
  bool isDenseWeighted() const;
  bool isDedup() const;
  bool isDict() const;
  bool isGeneric() const;
  bool isDictInt() const;
  bool isList() const;
  bool isSparse() const;
  bool isKeyedJagged() const;
  bool isStartEndOffset() const;

  // Downcasts to concrete torchbind wrapper types.
  c10::intrusive_ptr<DenseMaskedTensorIValue> asDenseMasked();
  c10::intrusive_ptr<DenseTensorIValue> asDense();
  c10::intrusive_ptr<DenseWeightedTensorIValue> asDenseWeighted();
  c10::intrusive_ptr<DedupTensorIValue> asDedup();
  c10::intrusive_ptr<DictTensorIValue> asDict();
  c10::intrusive_ptr<GenericNonTensorIValue> asGeneric();
  c10::intrusive_ptr<DictIntTensorIValue> asDictInt();
  c10::intrusive_ptr<ListTensorIValue> asList();
  c10::intrusive_ptr<JaggedTensorIValue> asSparse();
  c10::intrusive_ptr<KeyedJaggedTensorIValue> asKeyedJagged();
  c10::intrusive_ptr<StartEndOffsetTensorIValue> asStartEndOffset();

  // Pickle support.
  c10::IValue getState() const;
  static c10::intrusive_ptr<TensorIValue> fromState(const c10::IValue& state);

 protected:
  TensorPtr impl_;
};

/// TorchScript-compatible wrapper around a11::DenseMaskedTensor.
class DenseMaskedTensorIValue : public TensorIValue {
 public:
  explicit DenseMaskedTensorIValue(DenseMaskedTensorPtr impl);
  DenseMaskedTensorIValue(
      at::Tensor tensor,
      at::Tensor mask,
      int64_t batchDimension);
  at::Tensor tensor() const;
  at::Tensor mask() const;
  int64_t batchDimension() const;

  std::tuple<at::Tensor, at::Tensor, int64_t> getState() const;
  static c10::intrusive_ptr<DenseMaskedTensorIValue> fromState(
      std::tuple<at::Tensor, at::Tensor, int64_t> state);
};

/// TorchScript-compatible wrapper around a11::DenseTensor.
class DenseTensorIValue : public TensorIValue {
 public:
  explicit DenseTensorIValue(DenseTensorPtr impl);
  DenseTensorIValue(at::Tensor tensor, int64_t batchDimension);
  at::Tensor tensor() const;
  int64_t batchDimension() const;

  std::tuple<at::Tensor, int64_t> getState() const;
  static c10::intrusive_ptr<DenseTensorIValue> fromState(
      std::tuple<at::Tensor, int64_t> state);
};

/// TorchScript-compatible wrapper around a11::StartEndOffsetTensor.
class StartEndOffsetTensorIValue : public TensorIValue {
 public:
  explicit StartEndOffsetTensorIValue(StartEndOffsetTensorPtr impl);
  explicit StartEndOffsetTensorIValue(at::Tensor tensor);
  at::Tensor tensor() const;
  int64_t batchDimension() const;

  c10::IValue getState() const;
  static c10::intrusive_ptr<StartEndOffsetTensorIValue> fromState(
      const c10::IValue& state);
};

/// TorchScript-compatible wrapper around a11::DenseWeightedTensor.
class DenseWeightedTensorIValue : public TensorIValue {
 public:
  explicit DenseWeightedTensorIValue(DenseWeightedTensorPtr impl);
  DenseWeightedTensorIValue(
      at::Tensor tensor,
      at::Tensor weights,
      int64_t batchDimension);
  at::Tensor tensor() const;
  at::Tensor weights() const;
  int64_t batchDimension() const;

  std::tuple<at::Tensor, at::Tensor, int64_t> getState() const;
  static c10::intrusive_ptr<DenseWeightedTensorIValue> fromState(
      std::tuple<at::Tensor, at::Tensor, int64_t> state);
};

/// TorchScript-compatible wrapper around a11::ListTensor.
class ListTensorIValue : public TensorIValue {
 public:
  ListTensorIValue();
  explicit ListTensorIValue(std::shared_ptr<const ListTensor> impl);
  explicit ListTensorIValue(
      const c10::IValue& elements,
      std::optional<int64_t> batchSize = std::nullopt);

  int64_t size() const;
  int64_t batchSize() const;
  c10::intrusive_ptr<TensorIValue> get(int64_t index) const;

  static c10::intrusive_ptr<ListTensorIValue> empty(int64_t batchSize = 0);
  static c10::intrusive_ptr<ListTensorIValue> fromState(
      const c10::IValue& state);
};

/// TorchScript-compatible wrapper around a11::DedupTensor.
class DedupTensorIValue : public TensorIValue {
 public:
  explicit DedupTensorIValue(std::shared_ptr<const DedupTensor> impl);
  DedupTensorIValue(c10::IValue values, at::Tensor indices);

  c10::intrusive_ptr<TensorIValue> values() const;
  at::Tensor indices() const;

  static c10::intrusive_ptr<DedupTensorIValue> fromState(
      const c10::IValue& state);

 private:
  c10::intrusive_ptr<TensorIValue> values_;
};

/// TorchScript-compatible wrapper around a string-keyed a11::DictTensor.
class DictTensorIValue : public TensorIValue {
 public:
  DictTensorIValue();
  explicit DictTensorIValue(std::shared_ptr<const DictStringTensor> impl);
  explicit DictTensorIValue(
      const c10::IValue& entries,
      std::optional<int64_t> batchSize = std::nullopt);

  int64_t size() const;
  int64_t batchSize() const;
  c10::List<std::string> keys() const;
  bool contains(const std::string& key) const;
  c10::intrusive_ptr<TensorIValue> get(const std::string& key) const;
  static c10::intrusive_ptr<DictTensorIValue> empty(int64_t batchSize = 0);
  static c10::intrusive_ptr<DictTensorIValue> fromState(
      const c10::IValue& state);
};

/// TorchScript-compatible wrapper around a11::GenericNonTensor.
class GenericNonTensorIValue : public TensorIValue {
 public:
  // Exposed through GenericNonTensor.empty() for call sites that need a typed
  // zero-row value. Passing [] through torch::init<c10::IValue>() is ambiguous
  // in TorchScript/Python and does not document that this is an A11 tensor
  // default rather than an arbitrary empty list.
  GenericNonTensorIValue();
  explicit GenericNonTensorIValue(GenericNonTensorPtr impl);
  explicit GenericNonTensorIValue(const c10::IValue& values);

  int64_t size() const;
  c10::IValue get(int64_t index) const;

  static c10::intrusive_ptr<GenericNonTensorIValue> empty();
  static c10::intrusive_ptr<GenericNonTensorIValue> fromState(
      const c10::IValue& state);
};

/// TorchScript-compatible wrapper around an int64-keyed a11::DictTensor.
class DictIntTensorIValue : public TensorIValue {
 public:
  DictIntTensorIValue();
  explicit DictIntTensorIValue(std::shared_ptr<const DictIntTensor> impl);
  explicit DictIntTensorIValue(
      const c10::IValue& entries,
      std::optional<int64_t> batchSize = std::nullopt);

  int64_t size() const;
  int64_t batchSize() const;
  c10::List<int64_t> keys() const;
  bool contains(int64_t key) const;
  c10::intrusive_ptr<TensorIValue> get(int64_t key) const;
  static c10::intrusive_ptr<DictIntTensorIValue> empty(int64_t batchSize = 0);
  static c10::intrusive_ptr<DictIntTensorIValue> fromState(
      const c10::IValue& state);
};

/// TorchScript-compatible wrapper around a11::JaggedTensor.
class JaggedTensorIValue : public TensorIValue {
 public:
  explicit JaggedTensorIValue(std::shared_ptr<const JaggedTensor> impl);
  // `boundaryRepr` is the integer form of JaggedRepr, because TorchScript has
  // no enum type. It defaults to Offsets, so a two-argument call keeps its
  // meaning.
  JaggedTensorIValue(
      const c10::IValue& values,
      at::Tensor boundaries,
      int64_t boundaryRepr = static_cast<int64_t>(JaggedRepr::Offsets));
  c10::intrusive_ptr<TensorIValue> values() const;
  at::Tensor offsets() const;
  at::Tensor offsetsToLengths() const;
  // The raw boundary buffer, whichever representation the producer chose. For
  // callers that only measure it (device, dtype, shape) and never interpret
  // it; offsets()/offsets_to_lengths() stay strict.
  at::Tensor boundaries() const;
  // Which representation boundaries() holds, as the same integer code the
  // constructor takes. A caller that merges boundary buffers itself needs this
  // to know whether to shift them.
  int64_t boundaryRepr() const;

  static c10::intrusive_ptr<JaggedTensorIValue> fromState(
      const c10::IValue& state);

 private:
  c10::intrusive_ptr<TensorIValue> values_;
};

/// TorchScript-compatible wrapper around a11::KeyedJaggedTensor.
class KeyedJaggedTensorIValue : public TensorIValue {
 public:
  explicit KeyedJaggedTensorIValue(
      std::shared_ptr<const KeyedJaggedTensor> impl);
  // `lengths` takes either the flat [F * B] form TorchRec's KeyedJaggedTensor
  // uses or the [F, B] form this type stores; a11::KeyedJaggedTensor reshapes
  // the flat one.
  KeyedJaggedTensorIValue(
      const c10::List<std::string>& keys,
      at::Tensor lengths,
      const c10::IValue& values);

  c10::List<std::string> keys() const;
  // [F, B] per-sample-per-feature lengths.
  at::Tensor lengths() const;
  // The same lengths as [F * B], which is what TorchRec's KeyedJaggedTensor
  // and the legacy collate tuple take.
  at::Tensor flatLengths() const;
  // [F] value count per key.
  at::Tensor lengthPerKey() const;
  c10::intrusive_ptr<TensorIValue> values() const;

  static c10::intrusive_ptr<KeyedJaggedTensorIValue> fromState(
      const c10::IValue& state);

 private:
  c10::intrusive_ptr<TensorIValue> values_;
};

// Converts an a11::TensorPtr to a c10::IValue whose static type matches the
// concrete torchbind wrapper (e.g. JaggedTensorIValue, not TensorIValue).
c10::IValue tensorPtrToIValue(const TensorPtr& tensor);

// Extracts the TensorPtr from a TensorIValue-wrapped IValue.
TensorPtr unpackA11Tensor(const c10::IValue& ivalue);

} // namespace facebook::a11
