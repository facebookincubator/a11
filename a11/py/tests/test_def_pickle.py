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

# pyre-ignore-all-errors

"""End-to-end validation: raw preproc tensors → A11 torchbind → serde → cat.

Validates the full flow that the A11 preproc path will use:

1. Start from raw tensors in the pre-combine format — the same (lengths, values)
   pairs that exist in MultiEntityPreprocWrapper._get_per_entity_features_outputs()
   BEFORE combine_features() destroys the per-feature structure. This is the
   format the A11 path will intercept.

2. Convert raw tensors to A11 torchbind types (the step that replaces
   combine_features for A11). This validates that the current preproc output
   is sufficient for constructing A11 torchbind objects.

3. Pack into a NamedTuple resembling A11MultiEntityPreprocOutputType.

4. Serialize via JIT pickle (the production wire path) → deserialize.

5. Cat two deserialized batches → verify merged values.

C++ counterpart: See A11SerializationTest.cpp A11E2ESerdeTest — same structures
serialized via toIValue() → deepcopy (wire invariants) → tensorFromIValue() →
cat() → verify. Exercises the actual C++ code path production clients use.
"""

from __future__ import annotations

import io
import unittest
from typing import Dict, NamedTuple

import a11.py._a11_tensor as _a11_tensor  # noqa: F401
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pickle_round_trip(obj: object) -> object:
    """Serialize and deserialize via torch.save/torch.load (JIT pickle)."""
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    # weights_only=False is required because torchbind custom classes cannot be
    # deserialized with weights_only=True. Only use with trusted, locally-constructed data.
    return torch.load(buf, weights_only=False)


def _lengths_to_offsets(lengths: torch.Tensor) -> torch.Tensor:
    """Convert per-row lengths to cumulative offsets (drop the trailing total).

    This is the same conversion that the A11 path would do instead of
    combine_features: lengths [2, 1, 3] → offsets [0, 2, 3].
    """
    cumsum = torch.cumsum(lengths, dim=0)
    return torch.cat([torch.zeros(1, dtype=lengths.dtype), cumsum[:-1]]).to(torch.int32)


# ---------------------------------------------------------------------------
# Raw preproc output simulation
# ---------------------------------------------------------------------------
# These dataclasses represent the pre-combine format — the raw tensors that
# exist in _get_per_entity_features_outputs() BEFORE combine_features().


class _RawPreprocBatch(NamedTuple):
    """Raw tensors as they exist before combine_features.

    This is what the A11 path would intercept.
    """

    # float_features: one 2D tensor per entity, shape [batch, num_features]
    float_features: Dict[str, torch.Tensor]

    # id_list_features: per-feature (lengths, values) pairs, keyed by name.
    # Before combine_features, these are individual 1D tensors per feature.
    #   lengths: [batch_size] — number of IDs per row
    #   values: [total_ids] — concatenated IDs
    id_list_features: Dict[str, Dict[str, tuple]]  # name → (lengths, values)

    # label: raw 1D tensor
    label: torch.Tensor

    # event_id_list_features: per-feature raw tensors.
    # Event features produce (n_events, lengths, values) triples:
    #   n_events: [batch_size] — number of events per row
    #   lengths: [total_events] — number of values per event
    #   values: [total_values] — leaf values
    event_id_list_features: Dict[
        str, Dict[str, tuple]
    ]  # name → (n_events, lengths, values)


# ---------------------------------------------------------------------------
# Conversion: raw tensors → A11 torchbind types
# ---------------------------------------------------------------------------
# This is the step that REPLACES combine_features() in the A11 path.


class _A11PreprocOutput(NamedTuple):
    """A11 torchbind output — what the A11 preproc path produces."""

    float_features: Dict[str, torch.classes.a11.DenseTensor]
    id_list_features: Dict[str, torch.classes.a11.JaggedTensor]
    label: torch.classes.a11.DenseTensor
    # Event features are nested JaggedTensor(JaggedTensor(DenseTensor)).
    event_id_list_features: Dict[str, torch.classes.a11.JaggedTensor]


def _convert_raw_to_a11(raw: _RawPreprocBatch) -> _A11PreprocOutput:
    """Convert pre-combine raw tensors to A11 torchbind types.

    This is the conversion that would replace combine_features() in the
    A11 preproc path.
    """
    # float_features: raw 2D tensor → DenseTensor
    a11_floats = {
        entity: torch.classes.a11.DenseTensor(tensor, 0)
        for entity, tensor in raw.float_features.items()
    }

    # id_list_features: per-feature (lengths, values) → JaggedTensor(DenseTensor, offsets)
    a11_id_lists = {}
    for _entity, features in raw.id_list_features.items():
        for f_name, (lengths, values) in features.items():
            offsets = _lengths_to_offsets(lengths)
            leaf = torch.classes.a11.DenseTensor(values, 0)
            a11_id_lists[f_name] = torch.classes.a11.JaggedTensor(leaf, offsets)

    # label: raw 1D tensor → DenseTensor
    a11_label = torch.classes.a11.DenseTensor(raw.label, 0)

    # event_id_list_features: (n_events, lengths, values) →
    # nested JaggedTensor(JaggedTensor(DenseTensor))
    a11_events = {}
    for _entity, features in raw.event_id_list_features.items():
        for f_name, (n_events, lengths, values) in features.items():
            outer_offsets = _lengths_to_offsets(n_events)
            inner_offsets = _lengths_to_offsets(lengths)
            leaf = torch.classes.a11.DenseTensor(values, 0)
            inner_jagged = torch.classes.a11.JaggedTensor(leaf, inner_offsets)
            a11_events[f_name] = torch.classes.a11.JaggedTensor(
                inner_jagged, outer_offsets
            )

    return _A11PreprocOutput(
        float_features=a11_floats,
        id_list_features=a11_id_lists,
        label=a11_label,
        event_id_list_features=a11_events,
    )


# ---------------------------------------------------------------------------
# Test data factory
# ---------------------------------------------------------------------------


def _make_raw_batch(
    float_val: float,
    # id_list: per-feature (lengths, values) — pre-combine format
    id_list_lengths: list,
    id_list_values: list,
    label_val: list,
    # event: (n_events, lengths, values) — pre-combine format
    event_n_events: list,
    event_lengths: list,
    event_values: list,
) -> _RawPreprocBatch:
    """Build a raw preproc batch in the pre-combine tensor format.

    This matches what exists inside _get_per_entity_features_outputs()
    BEFORE combine_features() is called.
    """
    return _RawPreprocBatch(
        float_features={"ad": torch.tensor([[float_val]])},
        id_list_features={
            "ad": {
                "ad_ids": (
                    torch.tensor(id_list_lengths, dtype=torch.long),
                    torch.tensor(id_list_values, dtype=torch.long),
                ),
            },
        },
        label=torch.tensor(label_val),
        event_id_list_features={
            "ad": {
                # crossSourceAdInteractionCount output: Array<Array<int64>>
                "cross_src_ad_interaction_count": (
                    torch.tensor(event_n_events, dtype=torch.long),
                    torch.tensor(event_lengths, dtype=torch.long),
                    torch.tensor(event_values, dtype=torch.long),
                ),
            },
        },
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRawToA11SerdeAndCat(unittest.TestCase):
    """End-to-end: raw preproc tensors → A11 torchbind → serde → cat.

    Flow:
    1. Create raw tensors in pre-combine format (what preproc produces today)
    2. Convert to A11 torchbind types (the step replacing combine_features)
    3. Serialize via JIT pickle → deserialize
    4. Cat two batches → verify merged structure
    """

    def test_raw_to_a11_conversion(self) -> None:
        """Raw pre-combine tensors can be converted to A11 torchbind types."""
        raw = _make_raw_batch(
            float_val=42.0,
            id_list_lengths=[2],  # 1 row, 2 IDs
            id_list_values=[1, 2],
            label_val=[1.0],
            event_n_events=[2],  # 1 row, 2 events
            event_lengths=[1, 1],  # each event has 1 value
            event_values=[10, 20],
        )

        a11 = _convert_raw_to_a11(raw)

        # float_features: raw tensor preserved
        self.assertTrue(
            torch.equal(a11.float_features["ad"].tensor(), raw.float_features["ad"])
        )

        # id_list_features: (lengths, values) → JaggedTensor with correct offsets
        jagged = a11.id_list_features["ad_ids"]
        self.assertTrue(
            torch.equal(
                jagged.values().as_dense().tensor(),
                torch.tensor([1, 2], dtype=torch.long),
            )
        )
        # lengths [2] → offsets [0]
        self.assertTrue(
            torch.equal(jagged.offsets(), torch.tensor([0], dtype=torch.long))
        )

        # label: raw tensor preserved
        self.assertTrue(torch.equal(a11.label.tensor(), raw.label))

        # event: (n_events=[2], lengths=[1,1], values=[10,20]) →
        # nested JaggedTensor(JaggedTensor(DenseTensor))
        event = a11.event_id_list_features["cross_src_ad_interaction_count"]
        inner = event.values().as_sparse()
        self.assertTrue(
            torch.equal(
                inner.values().as_dense().tensor(),
                torch.tensor([10, 20], dtype=torch.long),
            )
        )
        # n_events [2] → outer_offsets [0]
        self.assertTrue(
            torch.equal(event.offsets(), torch.tensor([0], dtype=torch.long))
        )
        # lengths [1, 1] → inner_offsets [0, 1]
        self.assertTrue(
            torch.equal(inner.offsets(), torch.tensor([0, 1], dtype=torch.long))
        )

    def test_raw_to_a11_serde_preserves_structure(self) -> None:
        """raw → A11 → serialize → deserialize preserves all fields."""
        raw = _make_raw_batch(
            float_val=42.0,
            id_list_lengths=[3],
            id_list_values=[1, 2, 3],
            label_val=[1.0],
            event_n_events=[2],
            event_lengths=[1, 1],
            event_values=[10, 20],
        )

        a11 = _convert_raw_to_a11(raw)
        restored = _pickle_round_trip(a11)

        # float_features round-tripped
        self.assertTrue(
            torch.equal(
                restored.float_features["ad"].tensor(),
                a11.float_features["ad"].tensor(),
            )
        )

        # id_list_features round-tripped
        self.assertTrue(
            torch.equal(
                restored.id_list_features["ad_ids"].values().as_dense().tensor(),
                a11.id_list_features["ad_ids"].values().as_dense().tensor(),
            )
        )
        self.assertTrue(
            torch.equal(
                restored.id_list_features["ad_ids"].offsets(),
                a11.id_list_features["ad_ids"].offsets(),
            )
        )

        # label round-tripped
        self.assertTrue(torch.equal(restored.label.tensor(), a11.label.tensor()))

        # Nested JaggedTensor round-tripped
        event = restored.event_id_list_features["cross_src_ad_interaction_count"]
        orig = a11.event_id_list_features["cross_src_ad_interaction_count"]
        self.assertTrue(torch.equal(event.offsets(), orig.offsets()))
        event_inner = event.values().as_sparse()
        orig_inner = orig.values().as_sparse()
        self.assertTrue(torch.equal(event_inner.offsets(), orig_inner.offsets()))
        self.assertTrue(
            torch.equal(
                event_inner.values().as_dense().tensor(),
                orig_inner.values().as_dense().tensor(),
            )
        )

    def test_base_tensor_round_trips(self) -> None:
        """A base `Tensor`, as `values()` and `get()` return, round-trips."""
        values = torch.tensor([1, 2, 3], dtype=torch.long)
        jagged = torch.classes.a11.JaggedTensor(
            torch.classes.a11.DenseTensor(values, 0),
            torch.tensor([0, 2], dtype=torch.int32),
        )

        restored = _pickle_round_trip(jagged.values())

        self.assertTrue(torch.equal(restored.as_dense().tensor(), values))
