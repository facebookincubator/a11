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

#include <cstdlib>

#include <gtest/gtest.h>
#include <torch/script.h>

#include "a11/TensorIValue.h"

TEST(A11PreprocCppTest, LoadAndInvoke) {
  const char* model_path = std::getenv("A11_PREPROC_MODEL_PATH");
  ASSERT_NE(model_path, nullptr) << "A11_PREPROC_MODEL_PATH env var not set";

  // Load the scripted A11Preproc module saved from Python.
  auto module = torch::jit::load(model_path);

  // Create sample input: 2 rows x 3 features.
  auto data = torch::tensor({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
  auto mask = torch::ones_like(data, torch::kBool);
  auto dt = torch::make_custom_class<facebook::a11::DenseMaskedTensorIValue>(
      data, mask, static_cast<int64_t>(0));

  // Build the A11PreprocInput named tuple matching the forward schema.
  // Retrieve the expected named-tuple type from the forward method's schema
  // (argument 0 is 'self', argument 1 is 'x: A11PreprocInput').
  auto forward_method = module.get_method("forward");
  auto& schema = forward_method.function().getSchema();
  auto input_type = schema.arguments().at(1).type();
  auto input_tuple = c10::ivalue::Tuple::createNamed(
      {std::move(dt)}, input_type->expect<c10::TupleType>());

  // Invoke forward.
  auto output = module.forward({input_tuple});

  // Unpack A11PreprocOutput named tuple.
  auto out_tuple = output.toTuple();
  auto out_dt = out_tuple->elements()[0]
                    .toCustomClass<facebook::a11::DenseMaskedTensorIValue>();
  auto out_tensor = out_dt->tensor();
  auto out_mask = out_dt->mask();

  // Verify output shapes match input.
  ASSERT_EQ(out_tensor.sizes(), data.sizes());
  ASSERT_EQ(out_mask.sizes(), data.sizes());

  // Verify computation: (data + shift) * scale, clamped to [-10, 10].
  // Model was saved with shift=[-1, 0, 1], scale=[2, 1, 0.5].
  auto shift = torch::tensor({-1.0f, 0.0f, 1.0f});
  auto scale = torch::tensor({2.0f, 1.0f, 0.5f});
  auto expected = (data + shift) * scale;
  expected = expected.clamp(-10.0f, 10.0f);
  ASSERT_TRUE(torch::allclose(out_tensor, expected));

  // All mask values should be true (all inputs were valid).
  ASSERT_TRUE(out_mask.all().item<bool>());
}
