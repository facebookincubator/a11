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

import torch
from torch import nn, Tensor


class DensePreproc(nn.Module):
    """Minimal dense feature normalization using a11 DenseMaskedTensor.

    Applies per-feature shift+scale normalization, replaces nulls (via mask)
    and NaN with a default value, and clamps the result.

    forward(x):
        x: torch.classes.a11.DenseMaskedTensor with data shape [batch_size, num_features]
        returns: torch.classes.a11.DenseMaskedTensor with same shape
    """

    def __init__(
        self,
        shift: Tensor,
        scale: Tensor,
        default_value: float = 0.0,
        min_value: float = -10.0,
        max_value: float = 10.0,
    ) -> None:
        super().__init__()
        assert shift.dim() == 1, "shift must be 1-D (one value per feature)"
        assert scale.dim() == 1, "scale must be 1-D (one value per feature)"
        assert shift.shape == scale.shape, "shift and scale must have same length"
        self.register_buffer("shift", shift)
        self.register_buffer("scale", scale)
        self.default_value: float = default_value
        self.min_value: float = min_value
        self.max_value: float = max_value

    def forward(
        self, x: torch.classes.a11.DenseMaskedTensor
    ) -> torch.classes.a11.DenseMaskedTensor:
        data = x.tensor()
        mask = x.mask()
        out = (data + self.shift) * self.scale
        out = out.nan_to_num(self.default_value)
        out = out.clamp(self.min_value, self.max_value)
        # Set null positions (mask=False) to default_value
        out = torch.where(mask, out, torch.tensor(self.default_value))
        return torch.classes.a11.DenseMaskedTensor(out, mask, x.batch_dimension())
