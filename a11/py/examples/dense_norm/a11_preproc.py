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

from typing import NamedTuple

import torch
from torch import nn


class A11PreprocInput(NamedTuple):
    float_features: torch.classes.a11.DenseMaskedTensor


class A11PreprocOutput(NamedTuple):
    float_features: torch.classes.a11.DenseMaskedTensor


class A11Preproc(nn.Module):
    def __init__(self, dense_preproc: nn.Module) -> None:
        super().__init__()
        self.dense_preproc = dense_preproc

    def forward(self, x: A11PreprocInput) -> A11PreprocOutput:
        return A11PreprocOutput(float_features=self.dense_preproc(x.float_features))
