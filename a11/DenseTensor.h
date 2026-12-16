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

#include <cstdint>
#include <span>
#include <vector>

#include <ATen/ATen.h>
#include <fmt/ranges.h>

#include "a11/Casts.h"
#include "a11/Exceptions.h"
#include "a11/TensorBase.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {

// Abstract base class for dense tensor wrappers. Holds a PyTorch data tensor
// and its shape descriptor. Subclasses decide whether a null mask is present.
class DenseBaseTensor : public TensorBase {
 public:
  DenseBaseTensor(DenseBaseShapePtr shape, at::Tensor tensor)
      : TensorBase(shape), tensor_(std::move(tensor)) {
    A11_CHECK_EQ(
        static_cast<uint32_t>(tensor_.dim()),
        shape->numDimensions(),
        "Tensor dimensions do not match shape numDimensions");
  }

  int64_t batchSize() const override {
    return tensor_.size(
        as<const DenseBaseShape>(shape().get())->batchDimension());
  }

  const at::Tensor& tensor() const {
    return tensor_;
  }

  int64_t estimatedMemorySize() const override {
    return static_cast<int64_t>(tensor_.nbytes());
  }

  // Make sure this class cannot be instantiated. Use DenseMaskedTensor or
  // DenseTensor instead.
  // Bring in the convenience cat(const TensorPtr&) from TensorBase —
  // without this, the cat(span) override below hides all base overloads.
  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override = 0;
  at::Tensor collate() const override = 0;

 protected:
  // Convenience constructor that creates a DenseMaskedShape.
  DenseBaseTensor(at::Tensor tensor, uint32_t batchDimension)
      : TensorBase(
            std::make_shared<DenseMaskedShape>(tensor.dim(), batchDimension)),
        tensor_(std::move(tensor)) {}

  // Convenience constructor that creates a DenseShape.
  struct NoMaskTag {};
  DenseBaseTensor(at::Tensor tensor, uint32_t batchDimension, NoMaskTag)
      : TensorBase(std::make_shared<DenseShape>(tensor.dim(), batchDimension)),
        tensor_(std::move(tensor)) {}

  // Convenience constructor that creates a DenseWeightedShape.
  struct WeightedTag {};
  DenseBaseTensor(at::Tensor tensor, uint32_t batchDimension, WeightedTag)
      : TensorBase(
            std::make_shared<DenseWeightedShape>(tensor.dim(), batchDimension)),
        tensor_(std::move(tensor)) {}

 private:
  at::Tensor tensor_;
};
using DenseBaseTensorPtr = std::shared_ptr<const DenseBaseTensor>;

// Dense tensor wrapper holding a PyTorch tensor, a boolean null mask,
// and its shape descriptor. The mask has the same shape as the data
// tensor and is true for valid elements and false for nulls.
class DenseMaskedTensor : public DenseBaseTensor {
 public:
  DenseMaskedTensor(
      DenseMaskedShapePtr shape,
      at::Tensor tensor,
      at::Tensor mask)
      : DenseBaseTensor(shape, std::move(tensor)), mask_(std::move(mask)) {
    validate();
  }

  DenseMaskedTensor(at::Tensor tensor, at::Tensor mask, uint32_t batchDimension)
      : DenseBaseTensor(std::move(tensor), batchDimension),
        mask_(std::move(mask)) {
    validate();
  }

  const at::Tensor& mask() const {
    return mask_;
  }

  // Unhide TensorBase::cat(const TensorPtr&) hidden by the override below.
  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override;

  TensorPtr slice(int64_t start, int64_t length) const override {
    start = resolveSliceStart(start, length);
    auto batchDim = as<const DenseBaseShape>(shape().get())->batchDimension();
    return std::make_shared<DenseMaskedTensor>(
        tensor().narrow(batchDim, start, length),
        mask_.narrow(batchDim, start, length),
        batchDim);
  }

  at::Tensor collate() const override {
    A11_NYI("DenseMaskedTensor::collate()");
  }

  std::string_view serializationTag() const override {
    return kDenseMaskedTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override {
    validateDebugRow(row);
    const auto batchDimension =
        as<const DenseBaseShape>(shape().get())->batchDimension();
    return fmt::format(
        "{} mask={}",
        formatTensorDebugRow(tensor(), batchDimension, row, options),
        formatTensorDebugRow(mask_, batchDimension, row, options));
  }

  std::vector<uint64_t> hashRows() const override {
    return hashTensorRows(
        serializationTag(),
        tensor(),
        std::span{&mask_, 1},
        as<const DenseBaseShape>(shape().get())->batchDimension());
  }

  c10::IValue toIValue() const override {
    return c10::ivalue::Tuple::create({
        serializationTag(),
        tensor(),
        mask_,
        static_cast<int64_t>(
            as<const DenseMaskedShape>(shape().get())->batchDimension()),
    });
  }

  std::string toString() const override {
    return fmt::format(
        "DenseMaskedTensor(sizes=[{}], batchSize={})",
        fmt::join(tensor().sizes(), ", "),
        batchSize());
  }

  int64_t estimatedMemorySize() const override {
    return DenseBaseTensor::estimatedMemorySize() +
        static_cast<int64_t>(mask_.nbytes());
  }

 private:
  void validate() const {
    A11_CHECK(
        mask_.sizes().equals(tensor().sizes()),
        "Mask shape must match tensor shape");
    A11_CHECK(
        mask_.scalar_type() == at::kBool, "Mask must be a boolean tensor");
  }

  at::Tensor mask_;
};
using DenseMaskedTensorPtr = std::shared_ptr<const DenseMaskedTensor>;

// Dense tensor wrapper without a null mask. Used for encoding modes that
// never produce null values (e.g. DENSE_NO_MASK, SCALAR_NO_MASK).
class DenseTensor : public DenseBaseTensor {
 public:
  DenseTensor(DenseShapePtr shape, at::Tensor tensor)
      : DenseBaseTensor(shape, std::move(tensor)) {}

  DenseTensor(at::Tensor tensor, uint32_t batchDimension)
      : DenseBaseTensor(std::move(tensor), batchDimension, NoMaskTag{}) {}

  // Unhide TensorBase::cat(const TensorPtr&) hidden by the override below.
  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override;

  TensorPtr slice(int64_t start, int64_t length) const override {
    start = resolveSliceStart(start, length);
    auto batchDim = as<const DenseBaseShape>(shape().get())->batchDimension();
    return std::make_shared<DenseTensor>(
        tensor().narrow(batchDim, start, length), batchDim);
  }

  at::Tensor collate() const override {
    A11_NYI("DenseTensor::collate()");
  }

  std::string_view serializationTag() const override {
    return kDenseTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override {
    validateDebugRow(row);
    return formatTensorDebugRow(
        tensor(),
        as<const DenseBaseShape>(shape().get())->batchDimension(),
        row,
        options);
  }

  std::vector<uint64_t> hashRows() const override {
    return hashTensorRows(
        serializationTag(),
        tensor(),
        /*companions=*/{},
        as<const DenseBaseShape>(shape().get())->batchDimension());
  }

  c10::IValue toIValue() const override {
    return c10::ivalue::Tuple::create({
        serializationTag(),
        tensor(),
        static_cast<int64_t>(
            as<const DenseShape>(shape().get())->batchDimension()),
    });
  }

  std::string toString() const override {
    return fmt::format(
        "DenseTensor(sizes=[{}], batchSize={})",
        fmt::join(tensor().sizes(), ", "),
        batchSize());
  }
};
using DenseTensorPtr = std::shared_ptr<const DenseTensor>;

// Weighted dense tensor holding a data tensor and an accompanying weights
// tensor of the same shape. Used for WEIGHTED_MULTI_CATEGORICAL features.
class DenseWeightedTensor : public DenseBaseTensor {
 public:
  DenseWeightedTensor(
      DenseWeightedShapePtr shape,
      at::Tensor tensor,
      at::Tensor weights)
      : DenseBaseTensor(shape, std::move(tensor)),
        weights_(std::move(weights)) {
    A11_CHECK(
        weights_.sizes().equals(this->tensor().sizes()),
        "Weights shape must match tensor shape");
  }

  DenseWeightedTensor(at::Tensor tensor, at::Tensor weights, uint32_t batchDim)
      : DenseBaseTensor(std::move(tensor), batchDim, WeightedTag{}),
        weights_(std::move(weights)) {
    A11_CHECK(
        weights_.sizes().equals(this->tensor().sizes()),
        "Weights shape must match tensor shape");
  }

  const at::Tensor& weights() const {
    return weights_;
  }

  // Unhide TensorBase::cat(const TensorPtr&) hidden by the override below.
  using TensorBase::cat;
  TensorPtr cat(
      std::span<const TensorPtr> tensors,
      const TensorCatOptions& options = {}) const override;

  TensorPtr slice(int64_t start, int64_t length) const override {
    start = resolveSliceStart(start, length);
    auto batchDim = as<const DenseBaseShape>(shape().get())->batchDimension();
    return std::make_shared<DenseWeightedTensor>(
        tensor().narrow(batchDim, start, length),
        weights_.narrow(batchDim, start, length),
        batchDim);
  }

  at::Tensor collate() const override {
    A11_NYI("DenseWeightedTensor::collate()");
  }

  std::string_view serializationTag() const override {
    return kDenseWeightedTag;
  }

  using TensorBase::debugRow;
  std::string debugRow(int64_t row, const TensorDebugOptions& options)
      const override {
    validateDebugRow(row);
    const auto batchDimension =
        as<const DenseBaseShape>(shape().get())->batchDimension();
    return fmt::format(
        "{} weights={}",
        formatTensorDebugRow(tensor(), batchDimension, row, options),
        formatTensorDebugRow(weights_, batchDimension, row, options));
  }

  std::vector<uint64_t> hashRows() const override {
    return hashTensorRows(
        serializationTag(),
        tensor(),
        std::span{&weights_, 1},
        as<const DenseBaseShape>(shape().get())->batchDimension());
  }

  c10::IValue toIValue() const override {
    return c10::ivalue::Tuple::create({
        serializationTag(),
        tensor(),
        weights_,
        static_cast<int64_t>(
            as<const DenseWeightedShape>(shape().get())->batchDimension()),
    });
  }

  std::string toString() const override {
    return fmt::format(
        "DenseWeightedTensor(sizes=[{}], batchSize={})",
        fmt::join(tensor().sizes(), ", "),
        batchSize());
  }

  int64_t estimatedMemorySize() const override {
    return DenseBaseTensor::estimatedMemorySize() +
        static_cast<int64_t>(weights_.nbytes());
  }

 private:
  at::Tensor weights_;
};
using DenseWeightedTensorPtr = std::shared_ptr<const DenseWeightedTensor>;

} // namespace facebook::a11
