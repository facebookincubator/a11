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

"""Shared op-count profiling harness for a11 op-count regression tests.

Profiles a CPU callable with ``torch.profiler`` and tallies aten-op dispatch
counts by name. Used by the op-count oracle tests that pin per-feature
host-sync / indexing op counts (``aten::select`` / ``aten::as_strided`` /
``aten::item`` / ``aten::_local_scalar_dense``) to a snapshotted baseline.

Counts are keyed by the raw profiler event name (e.g. ``"aten::select"``), so
callers look ops up by their fully-qualified ``aten::`` name.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import torch
from torch.profiler import profile, ProfilerActivity


def count_cpu_ops(fn: Callable[[], object], *, warmup: int = 1) -> Counter[str]:
    """Profile ``fn`` on CPU and tally aten-op invocations keyed by op name.

    ``fn`` is run ``warmup`` times under ``torch.no_grad()`` before the measured
    run so one-time lazy work (registration, caching) is not attributed to the
    counts. The returned :class:`~collections.Counter` is keyed by the raw
    profiler event name (e.g. ``"aten::select"``); absent ops read as ``0`` via
    ``Counter`` semantics.
    """
    for _ in range(warmup):
        with torch.no_grad():
            fn()

    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            fn()

    counts: Counter[str] = Counter()
    for event in prof.key_averages():
        counts[event.key] += int(event.count)
    return counts
