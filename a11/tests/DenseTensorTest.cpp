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

#include <memory>
#include <span>

#include <gtest/gtest.h>

#include "a11/DenseTensor.h"
#include "a11/Exceptions.h"
#include "a11/TensorShape.h"

namespace facebook::a11 {
namespace {

TEST(DenseMaskedTensorTest, denseTensorHoldsTensor) {
  auto tensor = at::zeros({3, 4});
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor denseTensor(tensor, mask, 0);

  const auto* denseShape =
      as<const DenseMaskedShape>(denseTensor.shape().get());
  EXPECT_EQ(denseShape->numDimensions(), 2);
  EXPECT_EQ(denseShape->batchDimension(), 0);
  EXPECT_EQ(denseTensor.tensor().dim(), 2);
  EXPECT_EQ(denseTensor.tensor().size(0), 3);
  EXPECT_EQ(denseTensor.tensor().size(1), 4);
}

TEST(DenseMaskedTensorTest, denseTensorMoveConstruction) {
  auto tensor = at::ones({2, 3, 4});
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor denseTensor(std::move(tensor), std::move(mask), 0);

  const auto* denseShape =
      as<const DenseMaskedShape>(denseTensor.shape().get());
  EXPECT_EQ(denseShape->numDimensions(), 3);
  EXPECT_EQ(denseTensor.tensor().dim(), 3);
  EXPECT_EQ(denseTensor.tensor().numel(), 24);
}

TEST(DenseMaskedTensorTest, denseTensorPreservesData) {
  auto tensor = at::tensor({1.0, 2.0, 3.0});
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor denseTensor(tensor, mask, 0);

  EXPECT_FLOAT_EQ(denseTensor.tensor()[0].item<float>(), 1.0);
  EXPECT_FLOAT_EQ(denseTensor.tensor()[1].item<float>(), 2.0);
  EXPECT_FLOAT_EQ(denseTensor.tensor()[2].item<float>(), 3.0);
}

TEST(DenseMaskedTensorTest, denseTensorDifferentDtypes) {
  auto floatTensor = at::zeros({2, 2}, at::kFloat);
  DenseMaskedTensor floatDense(
      floatTensor, at::ones_like(floatTensor, at::kBool), 0);
  EXPECT_EQ(floatDense.tensor().dtype(), at::kFloat);

  auto intTensor = at::zeros({2, 2}, at::kInt);
  DenseMaskedTensor intDense(intTensor, at::ones_like(intTensor, at::kBool), 0);
  EXPECT_EQ(intDense.tensor().dtype(), at::kInt);

  auto longTensor = at::zeros({2, 2}, at::kLong);
  DenseMaskedTensor longDense(
      longTensor, at::ones_like(longTensor, at::kBool), 0);
  EXPECT_EQ(longDense.tensor().dtype(), at::kLong);
}

TEST(DenseMaskedTensorTest, denseTensorCustomBatchDimension) {
  auto tensor = at::zeros({2, 3, 4});
  DenseMaskedTensor denseTensor(tensor, at::ones_like(tensor, at::kBool), 1);

  const auto* denseShape =
      as<const DenseMaskedShape>(denseTensor.shape().get());
  EXPECT_EQ(denseShape->numDimensions(), 3);
  EXPECT_EQ(denseShape->batchDimension(), 1);
}

TEST(DenseMaskedTensorTest, denseTensorInvalidBatchDimensionThrows) {
  auto tensor = at::zeros({2, 3});
  auto mask = at::ones_like(tensor, at::kBool);
  EXPECT_THROW(DenseMaskedTensor(tensor, mask, 2), a11::Error);
  EXPECT_THROW(DenseMaskedTensor(tensor, mask, 5), a11::Error);
}

TEST(DenseMaskedTensorTest, denseTensorCat) {
  auto tensor1 = at::ones({2, 3});
  auto tensor2 = at::zeros({4, 3});
  auto dense1 = std::make_shared<DenseMaskedTensor>(
      tensor1, at::ones_like(tensor1, at::kBool), 0);
  auto dense2 = std::make_shared<DenseMaskedTensor>(
      tensor2, at::ones_like(tensor2, at::kBool), 0);

  auto result = dense1->cat(dense2);
  const auto* resultDense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(resultDense->tensor().size(0), 6);
  EXPECT_EQ(resultDense->tensor().size(1), 3);

  // First 2 rows come from tensor1 (ones), last 4 from tensor2 (zeros).
  auto expected = at::cat({at::ones({2, 3}), at::zeros({4, 3})}, 0);
  EXPECT_TRUE(resultDense->tensor().equal(expected));
}

TEST(DenseMaskedTensorTest, denseTensorCatCustomBatchDimension) {
  auto tensor1 = at::ones({2, 3, 4});
  auto tensor2 = at::zeros({2, 5, 4});
  auto dense1 = std::make_shared<DenseMaskedTensor>(
      tensor1, at::ones_like(tensor1, at::kBool), 1);
  auto dense2 = std::make_shared<DenseMaskedTensor>(
      tensor2, at::ones_like(tensor2, at::kBool), 1);

  auto result = dense1->cat(dense2);
  const auto* resultDense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(resultDense->tensor().size(0), 2);
  EXPECT_EQ(resultDense->tensor().size(1), 8);
  EXPECT_EQ(resultDense->tensor().size(2), 4);
}

TEST(DenseMaskedTensorTest, denseTensorCatDifferentDimensionsThrows) {
  auto tensor2D = at::ones({2, 3});
  auto tensor3D = at::zeros({2, 3, 4});
  auto dense2D = std::make_shared<DenseMaskedTensor>(
      tensor2D, at::ones_like(tensor2D, at::kBool), 0);
  auto dense3D = std::make_shared<DenseMaskedTensor>(
      tensor3D, at::ones_like(tensor3D, at::kBool), 0);

  EXPECT_THROW(dense2D->cat(dense3D), a11::Error);
  EXPECT_THROW(dense3D->cat(dense2D), a11::Error);
}

TEST(DenseMaskedTensorTest, denseTensorCatDifferentBatchDimensionThrows) {
  auto tensor1 = at::ones({2, 3, 4});
  auto tensor2 = at::zeros({2, 3, 4});
  auto dense1 = std::make_shared<DenseMaskedTensor>(
      tensor1, at::ones_like(tensor1, at::kBool), 0);
  auto dense2 = std::make_shared<DenseMaskedTensor>(
      tensor2, at::ones_like(tensor2, at::kBool), 1);

  EXPECT_THROW(dense1->cat(dense2), a11::Error);
}

TEST(
    DenseMaskedTensorTest,
    denseTensorCatIncompatibleNonBatchDimensionsThrows) {
  auto tensor1 = at::ones({2, 3});
  auto tensor2 = at::zeros({4, 5});
  auto dense1 = std::make_shared<DenseMaskedTensor>(
      tensor1, at::ones_like(tensor1, at::kBool), 0);
  auto dense2 = std::make_shared<DenseMaskedTensor>(
      tensor2, at::ones_like(tensor2, at::kBool), 0);

  EXPECT_THROW(dense1->cat(dense2), a11::Error);
}

TEST(DenseMaskedTensorTest, denseTensorCatPadsWithOption) {
  auto tensor1 = at::ones({2, 3});
  auto tensor2 = at::zeros({4, 5});
  auto dense1 = std::make_shared<DenseMaskedTensor>(
      tensor1, at::ones_like(tensor1, at::kBool), 0);
  auto dense2 = std::make_shared<DenseMaskedTensor>(
      tensor2, at::ones_like(tensor2, at::kBool), 0);

  auto result = dense1->cat(dense2, {.padNonBatchDims = true});
  const auto* catDense = as<const DenseMaskedTensor>(result.get());
  EXPECT_EQ(catDense->tensor().size(0), 6);
  EXPECT_EQ(catDense->tensor().size(1), 5);
  EXPECT_EQ(catDense->tensor()[0][2].item<float>(), 1.0f);
  EXPECT_EQ(catDense->tensor()[0][3].item<float>(), 0.0f);
  EXPECT_TRUE(catDense->mask()[0][2].item<bool>());
  EXPECT_FALSE(catDense->mask()[0][3].item<bool>());
}

TEST(DenseMaskedTensorTest, denseTensorExplicitShape) {
  auto shape = std::make_shared<DenseMaskedShape>(2, 1);
  auto tensor = at::zeros({3, 4});
  auto mask = at::ones_like(tensor, at::kBool);
  DenseMaskedTensor denseTensor(shape, tensor, mask);

  EXPECT_EQ(denseTensor.shape(), shape);
  const auto* denseShape =
      as<const DenseMaskedShape>(denseTensor.shape().get());
  EXPECT_EQ(denseShape->numDimensions(), 2);
  EXPECT_EQ(denseShape->batchDimension(), 1);
}

TEST(DenseMaskedTensorTest, denseTensorExplicitShapeMismatchThrows) {
  auto shape2D = std::make_shared<DenseMaskedShape>(2, 0);
  auto tensor3D = at::zeros({2, 3, 4});
  auto mask3D = at::ones_like(tensor3D, at::kBool);
  EXPECT_THROW(DenseMaskedTensor(shape2D, tensor3D, mask3D), a11::Error);

  auto shape3D = std::make_shared<DenseMaskedShape>(3, 0);
  auto tensor2D = at::zeros({3, 4});
  auto mask2D = at::ones_like(tensor2D, at::kBool);
  EXPECT_THROW(DenseMaskedTensor(shape3D, tensor2D, mask2D), a11::Error);
}

TEST(DenseMaskedTensorTest, nonBoolMaskThrows) {
  auto tensor = at::zeros({2, 3});
  auto intMask = at::ones({2, 3}, at::kInt);
  EXPECT_THROW(DenseMaskedTensor(tensor, intMask, 0), a11::Error);

  auto floatMask = at::ones({2, 3}, at::kFloat);
  EXPECT_THROW(DenseMaskedTensor(tensor, floatMask, 0), a11::Error);
}

TEST(DenseMaskedTensorTest, nonBoolMaskWithExplicitShapeThrows) {
  auto shape = std::make_shared<DenseMaskedShape>(2, 0);
  auto tensor = at::zeros({2, 3});
  auto intMask = at::ones({2, 3}, at::kInt);
  EXPECT_THROW(DenseMaskedTensor(shape, tensor, intMask), a11::Error);
}

// DenseTensor tests.

TEST(DenseTensorTest, holdsTensor) {
  auto tensor = at::zeros({3, 4});
  DenseTensor noMask(tensor, 0);

  as<const DenseShape>(noMask.shape().get());
  EXPECT_EQ(noMask.tensor().dim(), 2);
  EXPECT_EQ(noMask.tensor().size(0), 3);
  EXPECT_EQ(noMask.tensor().size(1), 4);
}

TEST(DenseTensorTest, moveConstruction) {
  auto tensor = at::ones({2, 3, 4});
  DenseTensor noMask(std::move(tensor), 0);

  as<const DenseShape>(noMask.shape().get());
  EXPECT_EQ(noMask.tensor().numel(), 24);
}

TEST(DenseTensorTest, preservesData) {
  auto tensor = at::tensor({1.0, 2.0, 3.0});
  DenseTensor noMask(tensor, 0);

  EXPECT_FLOAT_EQ(noMask.tensor()[0].item<float>(), 1.0);
  EXPECT_FLOAT_EQ(noMask.tensor()[1].item<float>(), 2.0);
  EXPECT_FLOAT_EQ(noMask.tensor()[2].item<float>(), 3.0);
}

TEST(DenseTensorTest, differentDtypes) {
  auto floatTensor = at::zeros({2, 2}, at::kFloat);
  DenseTensor floatNoMask(floatTensor, 0);
  EXPECT_EQ(floatNoMask.tensor().dtype(), at::kFloat);

  auto intTensor = at::zeros({2, 2}, at::kInt);
  DenseTensor intNoMask(intTensor, 0);
  EXPECT_EQ(intNoMask.tensor().dtype(), at::kInt);

  auto longTensor = at::zeros({2, 2}, at::kLong);
  DenseTensor longNoMask(longTensor, 0);
  EXPECT_EQ(longNoMask.tensor().dtype(), at::kLong);
}

TEST(DenseTensorTest, customBatchDimension) {
  auto tensor = at::zeros({2, 3, 4});
  DenseTensor noMask(tensor, 1);

  as<const DenseShape>(noMask.shape().get());
}

TEST(DenseTensorTest, invalidBatchDimensionThrows) {
  auto tensor = at::zeros({2, 3});
  EXPECT_THROW(DenseTensor(tensor, 2), a11::Error);
  EXPECT_THROW(DenseTensor(tensor, 5), a11::Error);
}

TEST(DenseTensorTest, cat) {
  auto tensor1 = at::ones({2, 3});
  auto tensor2 = at::zeros({4, 3});
  auto noMask1 = std::make_shared<DenseTensor>(tensor1, 0);
  auto noMask2 = std::make_shared<DenseTensor>(tensor2, 0);

  auto result = noMask1->cat(noMask2);
  const auto* resultNoMask = as<const DenseTensor>(result.get());
  EXPECT_EQ(resultNoMask->tensor().size(0), 6);
  EXPECT_EQ(resultNoMask->tensor().size(1), 3);

  auto expected = at::cat({at::ones({2, 3}), at::zeros({4, 3})}, 0);
  EXPECT_TRUE(resultNoMask->tensor().equal(expected));
}

TEST(DenseTensorTest, catCustomBatchDimension) {
  auto tensor1 = at::ones({2, 3, 4});
  auto tensor2 = at::zeros({2, 5, 4});
  auto noMask1 = std::make_shared<DenseTensor>(tensor1, 1);
  auto noMask2 = std::make_shared<DenseTensor>(tensor2, 1);

  auto result = noMask1->cat(noMask2);
  const auto* resultNoMask = as<const DenseTensor>(result.get());
  EXPECT_EQ(resultNoMask->tensor().size(0), 2);
  EXPECT_EQ(resultNoMask->tensor().size(1), 8);
  EXPECT_EQ(resultNoMask->tensor().size(2), 4);
}

TEST(DenseTensorTest, catDifferentDimensionsThrows) {
  auto tensor2D = at::ones({2, 3});
  auto tensor3D = at::zeros({2, 3, 4});
  auto noMask2D = std::make_shared<DenseTensor>(tensor2D, 0);
  auto noMask3D = std::make_shared<DenseTensor>(tensor3D, 0);

  EXPECT_THROW(noMask2D->cat(noMask3D), a11::Error);
  EXPECT_THROW(noMask3D->cat(noMask2D), a11::Error);
}

TEST(DenseTensorTest, catDifferentBatchDimensionThrows) {
  auto tensor1 = at::ones({2, 3, 4});
  auto tensor2 = at::zeros({2, 3, 4});
  auto noMask1 = std::make_shared<DenseTensor>(tensor1, 0);
  auto noMask2 = std::make_shared<DenseTensor>(tensor2, 1);

  EXPECT_THROW(noMask1->cat(noMask2), a11::Error);
}

TEST(DenseTensorTest, catIncompatibleNonBatchDimensionsThrows) {
  auto tensor1 = at::ones({2, 3});
  auto tensor2 = at::zeros({4, 5});
  auto noMask1 = std::make_shared<DenseTensor>(tensor1, 0);
  auto noMask2 = std::make_shared<DenseTensor>(tensor2, 0);

  EXPECT_THROW(noMask1->cat(noMask2), a11::Error);
}

TEST(DenseTensorTest, catPadsWithOption) {
  auto tensor1 = at::ones({2, 3});
  auto tensor2 = at::zeros({4, 5});
  auto noMask1 = std::make_shared<DenseTensor>(tensor1, 0);
  auto noMask2 = std::make_shared<DenseTensor>(tensor2, 0);

  auto result = noMask1->cat(noMask2, {.padNonBatchDims = true});
  const auto* catNoMask = as<const DenseTensor>(result.get());
  EXPECT_EQ(catNoMask->tensor().size(0), 6);
  EXPECT_EQ(catNoMask->tensor().size(1), 5);
  EXPECT_EQ(catNoMask->tensor()[0][2].item<float>(), 1.0f);
  EXPECT_EQ(catNoMask->tensor()[0][3].item<float>(), 0.0f);
}

TEST(DenseTensorTest, explicitShape) {
  auto shape = std::make_shared<DenseShape>(2, 1);
  auto tensor = at::zeros({3, 4});
  DenseTensor noMask(shape, tensor);

  EXPECT_EQ(noMask.shape(), shape);
  const auto* denseShape = as<const DenseShape>(noMask.shape().get());
  EXPECT_EQ(denseShape->numDimensions(), 2);
  EXPECT_EQ(denseShape->batchDimension(), 1);
}

TEST(DenseTensorTest, explicitShapeMismatchThrows) {
  auto shape2D = std::make_shared<DenseShape>(2, 0);
  auto tensor3D = at::zeros({2, 3, 4});
  EXPECT_THROW(DenseTensor(shape2D, tensor3D), a11::Error);

  auto shape3D = std::make_shared<DenseShape>(3, 0);
  auto tensor2D = at::zeros({3, 4});
  EXPECT_THROW(DenseTensor(shape3D, tensor2D), a11::Error);
}

TEST(DenseTensorTest, catWithDenseMaskedTensorThrows) {
  auto tensor1 = at::ones({2, 3});
  auto tensor2 = at::zeros({4, 3});
  auto noMask = std::make_shared<DenseTensor>(tensor1, 0);
  auto dense = std::make_shared<DenseMaskedTensor>(
      tensor2, at::ones_like(tensor2, at::kBool), 0);

  EXPECT_THROW(noMask->cat(dense), a11::Error);
}

TEST(DenseMaskedTensorTest, denseTensorCatSpan) {
  auto t1 = std::make_shared<DenseMaskedTensor>(
      at::tensor({1, 2}, at::kLong), at::ones({2}, at::kBool), 0);
  auto t2 = std::make_shared<DenseMaskedTensor>(
      at::tensor({3}, at::kLong), at::ones({1}, at::kBool), 0);
  auto t3 = std::make_shared<DenseMaskedTensor>(
      at::tensor({4, 5, 6}, at::kLong), at::ones({3}, at::kBool), 0);

  std::vector<TensorPtr> others = {t2, t3};
  auto result = t1->cat(std::span<const TensorPtr>(others));
  const auto* d = as<const DenseMaskedTensor>(result.get());
  EXPECT_TRUE(d->tensor().equal(at::tensor({1, 2, 3, 4, 5, 6}, at::kLong)));
  EXPECT_EQ(d->batchSize(), 6);
}

TEST(DenseWeightedTensorTest, shapeIsDenseWeightedShape) {
  auto tensor = std::make_shared<DenseWeightedTensor>(
      at::tensor({1.0, 2.0}), at::tensor({0.1, 0.2}), 0);

  // DenseWeightedTensor must produce DenseWeightedShape, not DenseMaskedShape
  // or DenseShape.
  EXPECT_TRUE(is<DenseWeightedShape>(tensor->shape()));
  EXPECT_FALSE(is<DenseMaskedShape>(tensor->shape()));
  EXPECT_FALSE(is<DenseShape>(tensor->shape()));
}

TEST(DenseWeightedTensorTest, cat) {
  auto t1 = std::make_shared<DenseWeightedTensor>(
      at::tensor({1.0, 2.0}), at::tensor({0.1, 0.2}), 0);
  auto t2 = std::make_shared<DenseWeightedTensor>(
      at::tensor({3.0, 4.0, 5.0}), at::tensor({0.3, 0.4, 0.5}), 0);

  auto result = t1->cat(t2);
  const auto* w = as<const DenseWeightedTensor>(result.get());
  EXPECT_TRUE(w->tensor().equal(at::tensor({1.0, 2.0, 3.0, 4.0, 5.0})));
  EXPECT_TRUE(w->weights().equal(at::tensor({0.1, 0.2, 0.3, 0.4, 0.5})));
  EXPECT_EQ(w->batchSize(), 5);
}

} // namespace
} // namespace facebook::a11
