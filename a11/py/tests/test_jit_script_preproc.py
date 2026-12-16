# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import tempfile
import unittest

import torch
from a11.py.examples.dense_norm.a11_preproc import A11Preproc, A11PreprocInput
from a11.py.examples.dense_norm.dense_preproc import DensePreproc


class TestDensePreproc(unittest.TestCase):
    def _make_dense_tensor(
        self, data: torch.Tensor, mask: torch.Tensor, batch_dim: int = 0
    ) -> torch.classes.a11.DenseMaskedTensor:
        return torch.classes.a11.DenseMaskedTensor(data, mask, batch_dim)

    def test_basic_normalization(self) -> None:
        """DensePreproc applies shift+scale correctly."""
        shift = torch.tensor([-1.0, 0.0, 1.0])
        scale = torch.tensor([2.0, 1.0, 0.5])
        module = DensePreproc(shift=shift, scale=scale)

        data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        mask = torch.ones_like(data, dtype=torch.bool)
        out = module(self._make_dense_tensor(data, mask))

        expected = (data + shift) * scale
        expected = expected.clamp(-10.0, 10.0)
        torch.testing.assert_close(out.tensor(), expected)
        torch.testing.assert_close(out.mask(), mask)
        self.assertEqual(out.batch_dimension(), 0)

    def test_nan_handling(self) -> None:
        """NaN values are replaced with default_value."""
        shift = torch.tensor([0.0, 0.0])
        scale = torch.tensor([1.0, 1.0])
        module = DensePreproc(shift=shift, scale=scale, default_value=0.0)

        data = torch.tensor([[float("nan"), 1.0], [2.0, float("nan")]])
        mask = torch.ones_like(data, dtype=torch.bool)
        out = module(self._make_dense_tensor(data, mask))

        self.assertFalse(torch.isnan(out.tensor()).any().item())
        expected = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
        torch.testing.assert_close(out.tensor(), expected)

    def test_mask_handling(self) -> None:
        """Masked positions are set to default_value."""
        shift = torch.tensor([0.0, 0.0])
        scale = torch.tensor([1.0, 1.0])
        module = DensePreproc(shift=shift, scale=scale, default_value=-1.0)

        data = torch.tensor([[5.0, 3.0], [7.0, 9.0]])
        mask = torch.tensor([[True, False], [False, True]])
        out = module(self._make_dense_tensor(data, mask))

        expected = torch.tensor([[5.0, -1.0], [-1.0, 9.0]])
        torch.testing.assert_close(out.tensor(), expected)
        torch.testing.assert_close(out.mask(), mask)

    def test_clamping(self) -> None:
        """Output is clamped to [-10, 10]."""
        shift = torch.tensor([0.0])
        scale = torch.tensor([100.0])
        module = DensePreproc(shift=shift, scale=scale)

        data = torch.tensor([[1.0], [-1.0]])
        mask = torch.ones_like(data, dtype=torch.bool)
        out = module(self._make_dense_tensor(data, mask))

        self.assertEqual(out.tensor()[0, 0].item(), 10.0)
        self.assertEqual(out.tensor()[1, 0].item(), -10.0)

    def test_batch_dimension_preserved(self) -> None:
        """Output DenseMaskedTensor preserves the batch dimension."""
        data = torch.zeros(2, 3, 4)
        mask = torch.ones_like(data, dtype=torch.bool)

        shift = torch.tensor([0.0, 0.0, 0.0, 0.0])
        scale = torch.tensor([1.0, 1.0, 1.0, 1.0])
        module = DensePreproc(shift=shift, scale=scale)
        out = module(self._make_dense_tensor(data, mask, batch_dim=1))

        self.assertEqual(out.batch_dimension(), 1)

    def test_jit_script_compiles(self) -> None:
        """torch.jit.script succeeds on A11Preproc."""
        shift = torch.zeros(4)
        scale = torch.ones(4)
        dense_preproc = DensePreproc(shift=shift, scale=scale)
        module = A11Preproc(dense_preproc=dense_preproc)
        scripted = torch.jit.script(module)
        self.assertIsNotNone(scripted)

    def test_jit_script_output_parity(self) -> None:
        """Scripted and eager A11Preproc outputs are identical."""
        shift = torch.tensor([-1.0, 0.0, 1.0])
        scale = torch.tensor([2.0, 1.0, 0.5])
        dense_preproc = DensePreproc(shift=shift, scale=scale)
        module = A11Preproc(dense_preproc=dense_preproc)
        scripted = torch.jit.script(module)

        data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        mask = torch.ones_like(data, dtype=torch.bool)
        x = A11PreprocInput(float_features=self._make_dense_tensor(data, mask))
        eager_out = module(x)
        scripted_out = scripted(x)
        torch.testing.assert_close(
            eager_out.float_features.tensor(),
            scripted_out.float_features.tensor(),
        )
        torch.testing.assert_close(
            eager_out.float_features.mask(),
            scripted_out.float_features.mask(),
        )

    def test_jit_save_and_load(self) -> None:
        """Scripted A11Preproc is serializable via jit.save/load."""
        shift = torch.tensor([1.0, 2.0])
        scale = torch.tensor([0.5, 0.5])
        dense_preproc = DensePreproc(shift=shift, scale=scale)
        module = A11Preproc(dense_preproc=dense_preproc)
        scripted = torch.jit.script(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "a11_preproc.pt")
            torch.jit.save(scripted, path)
            loaded = torch.jit.load(path)

            data = torch.tensor([[3.0, 4.0]])
            mask = torch.ones_like(data, dtype=torch.bool)
            x = A11PreprocInput(float_features=self._make_dense_tensor(data, mask))
            torch.testing.assert_close(
                scripted(x).float_features.tensor(),
                loaded(x).float_features.tensor(),
            )
            torch.testing.assert_close(
                scripted(x).float_features.mask(),
                loaded(x).float_features.mask(),
            )
