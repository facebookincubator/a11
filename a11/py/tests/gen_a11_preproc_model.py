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

import sys

import torch
from a11.py.examples.dense_norm.a11_preproc import A11Preproc
from a11.py.examples.dense_norm.dense_preproc import DensePreproc


def main() -> None:
    output_path = sys.argv[1]
    shift = torch.tensor([-1.0, 0.0, 1.0])
    scale = torch.tensor([2.0, 1.0, 0.5])
    dense_preproc = DensePreproc(shift=shift, scale=scale)
    module = A11Preproc(dense_preproc=dense_preproc)
    scripted = torch.jit.script(module)
    torch.jit.save(scripted, output_path)


if __name__ == "__main__":
    main()
