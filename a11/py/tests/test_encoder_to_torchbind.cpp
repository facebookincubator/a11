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

// End-to-end test simulating the real pipeline:
//   TensorEncoder → tensorPtrToIValue → Dict → doTransform → module
//
// doTransform() can convert the named tuple to a Dict[str, Any] before
// passing to module.forward(). With a11 types, the dict values are torchbind
// custom classes. The module casts them back to the specific type.

#include <gtest/gtest.h>
#include <torch/script.h>

#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/TensorIValue.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::a11 {

class EncoderToModuleTest : public ::testing::Test,
                            public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

  encoder::ColumnMetadata jaggedMetadata() {
    encoder::ColumnMetadata meta;
    auto& s = meta.encoding()->jagged().ensure();
    encoder::FeatureValueEncoding valueEnc;
    encoder::DenseFeatureMetadata denseMeta;
    denseMeta.nullHandling() = encoder::NullHandling::NO_MASK;
    valueEnc.set_dense(std::move(denseMeta));
    s.valueEncoding() = std::move(valueEnc);
    return meta;
  }

  encoder::ColumnMetadata weightedMetadata() {
    encoder::ColumnMetadata meta;
    meta.outputFormat() = encoder::FeatureOutputFormat::SINGLE;
    auto& s = meta.encoding()->jagged().ensure();
    encoder::FeatureValueEncoding valueEnc;
    encoder::DenseFeatureMetadata denseMeta;
    denseMeta.featureType() = encoder::DenseFeatureType::WEIGHTED;
    denseMeta.nullHandling() = encoder::NullHandling::SKIP;
    valueEnc.set_dense(std::move(denseMeta));
    s.valueEncoding() = std::move(valueEnc);
    return meta;
  }

  encoder::ColumnMetadata eventMetadata() {
    encoder::ColumnMetadata meta;
    meta.outputFormat() = encoder::FeatureOutputFormat::SINGLE;
    auto& s = meta.encoding()->jagged().ensure();
    encoder::FeatureValueEncoding outerEncoding;
    encoder::JaggedFeatureMetadata innerJagged;
    encoder::FeatureValueEncoding innerEncoding;
    encoder::DenseFeatureMetadata innerDense;
    innerDense.nullHandling() = encoder::NullHandling::NO_MASK;
    innerEncoding.set_dense(std::move(innerDense));
    innerJagged.valueEncoding() = std::move(innerEncoding);
    outerEncoding.set_jagged(std::move(innerJagged));
    s.valueEncoding() = std::move(outerEncoding);
    return meta;
  }
};

// ---------------------------------------------------------------------------
// Positive: encode → convert to torchbind → pass to module
// ---------------------------------------------------------------------------

TEST_F(EncoderToModuleTest, Jagged_WithConverter) {
  auto meta = jaggedMetadata();
  auto iv = tensorPtrToIValue(
      encode(makeArrayVector<int64_t>({{1, 2, 3}, {4, 5}}), &meta));

  torch::jit::Module m("M");
  m.define(R"(
    def forward(self, x: __torch__.torch.classes.a11.JaggedTensor):
        return x.values(), x.offsets()
  )");
  auto t = m.forward({iv}).toTuple();

  auto valuesBase = t->elements()[0].toCustomClass<TensorIValue>();
  auto* values = dynamic_cast<DenseTensorIValue*>(valuesBase.get());
  ASSERT_NE(values, nullptr);
  EXPECT_TRUE(values->tensor().equal(at::tensor({1, 2, 3, 4, 5}, at::kLong)));
  EXPECT_TRUE(t->elements()[1].toTensor().equal(at::tensor({0, 3}, at::kLong)));
}

TEST_F(EncoderToModuleTest, WeightedJagged_WithConverter) {
  auto meta = weightedMetadata();
  auto iv = tensorPtrToIValue(encode(
      makeMapVector(
          {0, 2},
          makeFlatVector<int64_t>({10, 20, 30, 40}),
          makeFlatVector<float>({1.0f, 2.0f, 3.0f, 4.0f})),
      &meta));

  // convertJaggedTensor now produces JaggedTensor(DenseWeightedTensor,
  // offsets).
  torch::jit::Module m("M");
  m.define(R"(
    def forward(self, x: __torch__.torch.classes.a11.JaggedTensor):
        return x.values(), x.offsets()
  )");
  auto t = m.forward({iv}).toTuple();

  auto valuesBase = t->elements()[0].toCustomClass<TensorIValue>();
  auto* values = dynamic_cast<DenseWeightedTensorIValue*>(valuesBase.get());
  ASSERT_NE(values, nullptr);
  EXPECT_TRUE(values->tensor().equal(at::tensor({10, 20, 30, 40}, at::kLong)));
  EXPECT_TRUE(values->weights().equal(at::tensor({1.0f, 2.0f, 3.0f, 4.0f})));
  EXPECT_TRUE(t->elements()[1].toTensor().equal(at::tensor({0, 2}, at::kLong)));
}

TEST_F(EncoderToModuleTest, EventJagged_WithConverter) {
  auto meta = eventMetadata();
  auto iv = tensorPtrToIValue(encode(
      makeArrayVector(
          {0, 2}, makeArrayVector<int64_t>({{1, 2}, {3}, {4, 5, 6}})),
      &meta));

  // Event jagged is now nested JaggedTensor(JaggedTensor(DenseTensor)).
  torch::jit::Module m("M");
  m.define(R"(
    def forward(self, x: __torch__.torch.classes.a11.JaggedTensor):
        inner = x.values().as_sparse()
        return x.offsets(), inner.offsets(), inner.values().as_dense().tensor()
  )");
  auto t = m.forward({iv}).toTuple();

  EXPECT_TRUE(t->elements()[0].toTensor().equal(at::tensor({0, 2}, at::kLong)));
  EXPECT_TRUE(
      t->elements()[1].toTensor().equal(at::tensor({0, 2, 3}, at::kLong)));
  EXPECT_TRUE(t->elements()[2].toTensor().equal(
      at::tensor({1, 2, 3, 4, 5, 6}, at::kLong)));
}

// ---------------------------------------------------------------------------
// Negative: encode → extract raw tensor (legacy path) → module rejects
//
// The legacy FeatureConverter extracts raw tensors from encoder output.
// A module expecting torchbind types rejects them.
// ---------------------------------------------------------------------------

TEST_F(EncoderToModuleTest, Jagged_RawTensorRejected) {
  auto meta = jaggedMetadata();
  auto tensorPtr = encode(makeArrayVector<int64_t>({{1, 2, 3}, {4, 5}}), &meta);
  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(tensorPtr);

  torch::jit::Module m("M");
  m.define(R"(
    def forward(self, x: __torch__.torch.classes.a11.JaggedTensor):
        return x.values(), x.offsets()
  )");

  // Pass raw offsets tensor — module expects JaggedTensor torchbind.
  EXPECT_ANY_THROW(m.forward({c10::IValue(jagged->offsets())}));
}

TEST_F(EncoderToModuleTest, WeightedJagged_RawTensorRejected) {
  auto meta = weightedMetadata();
  auto tensorPtr = encode(
      makeMapVector(
          {0, 2},
          makeFlatVector<int64_t>({10, 20}),
          makeFlatVector<float>({1.0f, 2.0f})),
      &meta);
  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(tensorPtr);

  // WeightedJagged is now a JaggedTensor(DenseWeightedTensor, offsets).
  torch::jit::Module m("M");
  m.define(R"(
    def forward(self, x: __torch__.torch.classes.a11.JaggedTensor):
        return x.values(), x.offsets()
  )");

  EXPECT_ANY_THROW(m.forward({c10::IValue(jagged->offsets())}));
}

TEST_F(EncoderToModuleTest, EventJagged_RawTensorRejected) {
  auto meta = eventMetadata();
  auto tensorPtr = encode(
      makeArrayVector({0, 1}, makeArrayVector<int64_t>({{1, 2}, {3}})), &meta);
  auto jagged = std::dynamic_pointer_cast<const JaggedTensor>(tensorPtr);

  // Event jagged is now nested JaggedTensor.
  torch::jit::Module m("M");
  m.define(R"(
    def forward(self, x: __torch__.torch.classes.a11.JaggedTensor):
        return x.offsets()
  )");

  EXPECT_ANY_THROW(m.forward({c10::IValue(jagged->offsets())}));
}

// ---------------------------------------------------------------------------
// doTransform simulation: Dict[str, a11 torchbind] → preproc module → Dict
//
// Simulates PyTorchJITTransformer::doTransform() where the input is a
// c10::IValue dict with string keys and a11 torchbind values. The preproc
// module reads float_features as DenseMaskedTensor, transforms it, and returns
// a dict with the transformed float_features still as DenseMaskedTensor.
// ---------------------------------------------------------------------------

namespace {

// Simulates doTransform: unpacks feature IValues from the dict and passes
// them to module.forward(), just like PyTorchJITTransformer does.
c10::IValue doTransform(
    torch::jit::Module& module,
    c10::IValue floatFeatures,
    c10::IValue idListFeatures) {
  return module.forward({std::move(floatFeatures), std::move(idListFeatures)});
}

} // namespace

TEST_F(EncoderToModuleTest, DoTransform_DictWithDenseMaskedTensor_Positive) {
  // Build a dict like the converter would produce:
  //   {"float_features": DenseMaskedTensor, "id_list_features": JaggedTensor}
  c10::impl::GenericDict inputDict(c10::StringType::get(), c10::AnyType::get());

  // float_features: DenseMaskedTensor wrapping a [2, 3] tensor with mask
  auto data = at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}).reshape({2, 3});
  auto mask = at::ones({2, 3}, at::kBool);
  auto denseTensor =
      c10::make_intrusive<DenseMaskedTensorIValue>(data, mask, 0);
  inputDict.insert("float_features", c10::IValue(denseTensor));

  // id_list_features: JaggedTensor
  auto jaggedMeta = jaggedMetadata();
  auto jaggedPtr =
      encode(makeArrayVector<int64_t>({{10, 20}, {30}}), &jaggedMeta);
  auto jaggedIV = tensorPtrToIValue(jaggedPtr);
  inputDict.insert("id_list_features", jaggedIV);

  // Preproc module: reads float_features (DenseMaskedTensor), extracts tensor,
  // scales it, returns the scaled tensor + id_list values.
  torch::jit::Module preprocModule("Preproc");
  preprocModule.define(R"(
    def forward(
        self,
        float_features: __torch__.torch.classes.a11.DenseMaskedTensor,
        id_list_features: __torch__.torch.classes.a11.JaggedTensor,
    ) -> Tuple[Tensor, Tensor, __torch__.torch.classes.a11.Tensor]:
        scaled = float_features.tensor() * 2.0
        mask = float_features.mask()
        ids = id_list_features.values()
        return scaled, mask, ids
  )");

  // Simulate doTransform: unpack dict, pass typed values to module
  auto output = doTransform(
      preprocModule,
      inputDict.at("float_features"),
      inputDict.at("id_list_features"));
  auto outputTuple = output.toTuple();

  // Verify float_features was scaled
  auto expected =
      at::tensor({2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f}).reshape({2, 3});
  EXPECT_TRUE(outputTuple->elements()[0].toTensor().equal(expected));

  // Verify mask passed through
  EXPECT_TRUE(outputTuple->elements()[1].toTensor().equal(mask));

  // Verify id_list_features.values() passed through
  auto idsBase = outputTuple->elements()[2].toCustomClass<TensorIValue>();
  auto* ids = dynamic_cast<DenseTensorIValue*>(idsBase.get());
  ASSERT_NE(ids, nullptr);
  EXPECT_TRUE(ids->tensor().equal(at::tensor({10, 20, 30}, at::kLong)));
}

TEST_F(EncoderToModuleTest, DoTransform_DictWithRawTensor_Negative) {
  // Legacy FeatureConverter produces raw tensors, not torchbinds.
  // Passing a raw tensor where the module expects DenseMaskedTensor must fail.
  auto rawData =
      at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}).reshape({2, 3});
  auto rawIdList = at::tensor({10, 20, 30}, at::kLong);

  // Same preproc module expecting typed torchbinds
  torch::jit::Module preprocModule("Preproc");
  preprocModule.define(R"(
    def forward(
        self,
        float_features: __torch__.torch.classes.a11.DenseMaskedTensor,
        id_list_features: __torch__.torch.classes.a11.JaggedTensor,
    ) -> Tuple[Tensor, Tensor, __torch__.torch.classes.a11.Tensor]:
        scaled = float_features.tensor() * 2.0
        mask = float_features.mask()
        ids = id_list_features.values()
        return scaled, mask, ids
  )");

  // doTransform with raw tensors — module expects torchbinds → fails
  EXPECT_ANY_THROW(
      doTransform(preprocModule, c10::IValue(rawData), c10::IValue(rawIdList)));
}

} // namespace facebook::a11
