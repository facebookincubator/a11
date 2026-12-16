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


"""Op-count oracle for the JaggedTensor accessor optimization.

These tests profile the aten ops emitted by JaggedTensor construction (which
runs validate()) and offsets_to_lengths() via torch.profiler, and assert the
emitted counts of the per-element-access ops (aten::select, aten::as_strided,
aten::item, aten::_local_scalar_dense) stay at or below a snapshotted baseline.

The BASELINE_* constants are the optimized counts: this change replaces the
per-element offsets_[i].item() loops in validate() with bulk raw accessors, and
these baselines lock that in. The assertions use `measured <= BASELINE`, so a
regression that reintroduces per-element access trips the suite; tighten the
constants further if the counts drop again.

Note: torch.classes.a11.JaggedTensor exposes only construction, offsets(),
offsets_to_lengths(), and values() to Python — cat()/slice() are not registered
on the torchbind class, so they are not measured here. Construction is the key
hot path because it triggers validate()'s 2D per-feature monotonicity loop.
"""

import unittest

# Side-effect import to register torchbind classes.
import a11.py._a11_tensor  # noqa: F401
import torch
from a11.py.tests.op_count_utils import count_cpu_ops

# Ops emitted by the per-element offsets_[i].item() access pattern that the
# optimization targets. tensor[i] lowers to aten::select; .item() lowers to
# aten::item -> aten::_local_scalar_dense; 2D indexing tensor[i][j] also emits
# aten::as_strided.
_TRACKED_OPS: tuple[str, ...] = (
    "aten::select",
    "aten::as_strided",
    "aten::item",
    "aten::_local_scalar_dense",
)

# Construction case shape: F features x B batch elements.
_NUM_FEATURES: int = 32
_BATCH: int = 8

# --- Baseline op counts (optimized) ------------------------------------------
# Measured with F=32, B=8. With the bulk-accessor optimization, validate()'s 2D
# per-feature monotonicity check no longer does per-element offsets_[i][j].item()
# reads. Pre-optimization the counts were ~124 select / ~124 as_strided / ~62
# item / ~62 _local_scalar_dense (2 reads per boundary across F-1 boundaries);
# they now collapse to a single vectorized check plus a small fixed remainder.
# These are upper-bound guards -- a regression that reintroduced per-element
# access would exceed them.
#
# Construction (runs validate() with 2D [F, B] offsets).
BASELINE_CONSTRUCT_SELECT: int = 2
BASELINE_CONSTRUCT_AS_STRIDED: int = 5
BASELINE_CONSTRUCT_ITEM: int = 1
BASELINE_CONSTRUCT_LOCAL_SCALAR: int = 1

# offsets_to_lengths() on the same 2D tensor (already vectorized — no per-element
# .item() loop on the baseline; snapshotted for regression protection).
BASELINE_O2L_SELECT: int = 3
BASELINE_O2L_AS_STRIDED: int = 9
BASELINE_O2L_ITEM: int = 0
BASELINE_O2L_LOCAL_SCALAR: int = 0


def _make_2d_offsets(num_features: int, batch: int) -> torch.Tensor:
    """Build a valid, monotonic packed 2D offsets tensor [F, B]."""
    # Each feature contributes `batch` values; offsets are cumulative within a
    # feature and ordered across features so validate() accepts the layout.
    rows = []
    base = 0
    for _ in range(num_features):
        rows.append(torch.arange(base, base + batch, dtype=torch.int32))
        base += batch
    return torch.stack(rows)


def _total_values(num_features: int, batch: int) -> int:
    return num_features * batch


class JaggedOpCountTest(unittest.TestCase):
    def setUp(self) -> None:
        self._offsets: torch.Tensor = _make_2d_offsets(_NUM_FEATURES, _BATCH)
        total = _total_values(_NUM_FEATURES, _BATCH)
        self._values: torch.Tensor = torch.arange(total, dtype=torch.long)

    def _construct(self) -> object:
        dense = torch.classes.a11.DenseTensor(self._values, 0)
        return torch.classes.a11.JaggedTensor(dense, self._offsets)

    def test_construct_validate_op_counts(self) -> None:
        counts = count_cpu_ops(self._construct)

        select = counts.get("aten::select", 0)
        as_strided = counts.get("aten::as_strided", 0)
        item = counts.get("aten::item", 0)
        local_scalar = counts.get("aten::_local_scalar_dense", 0)

        print(
            f"[construct/validate F={_NUM_FEATURES} B={_BATCH}] "
            f"select={select} as_strided={as_strided} "
            f"item={item} _local_scalar_dense={local_scalar}"
        )

        self.assertLessEqual(select, BASELINE_CONSTRUCT_SELECT)
        self.assertLessEqual(as_strided, BASELINE_CONSTRUCT_AS_STRIDED)
        self.assertLessEqual(item, BASELINE_CONSTRUCT_ITEM)
        self.assertLessEqual(local_scalar, BASELINE_CONSTRUCT_LOCAL_SCALAR)

    def test_offsets_to_lengths_op_counts(self) -> None:
        st = self._construct()

        def run() -> None:
            st.offsets_to_lengths()

        counts = count_cpu_ops(run)

        select = counts.get("aten::select", 0)
        as_strided = counts.get("aten::as_strided", 0)
        item = counts.get("aten::item", 0)
        local_scalar = counts.get("aten::_local_scalar_dense", 0)

        print(
            f"[offsets_to_lengths F={_NUM_FEATURES} B={_BATCH}] "
            f"select={select} as_strided={as_strided} "
            f"item={item} _local_scalar_dense={local_scalar}"
        )

        self.assertLessEqual(select, BASELINE_O2L_SELECT)
        self.assertLessEqual(as_strided, BASELINE_O2L_AS_STRIDED)
        self.assertLessEqual(item, BASELINE_O2L_ITEM)
        self.assertLessEqual(local_scalar, BASELINE_O2L_LOCAL_SCALAR)

    def test_construct_value_correctness(self) -> None:
        # Sanity: the profiled construction produces the offsets we passed in,
        # so the op-count assertions are measuring a real, correct operation.
        st = self._construct()
        self.assertTrue(torch.equal(st.offsets(), self._offsets))
        self.assertTrue(torch.equal(st.values().as_dense().tensor(), self._values))
