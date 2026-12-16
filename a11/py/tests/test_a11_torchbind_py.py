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

import unittest
from typing import Any, Dict, List, Tuple

# Side-effect import to register torchbind classes.
import a11.py._a11_tensor  # noqa: F401
import torch


class TestDenseMaskedTensorTorchbind(unittest.TestCase):
    def test_create_and_access(self) -> None:
        data = torch.randn(3, 4)
        mask = torch.ones(3, 4, dtype=torch.bool)
        dt = torch.classes.a11.DenseMaskedTensor(data, mask, 0)

        self.assertTrue(torch.equal(dt.tensor(), data))
        self.assertTrue(torch.equal(dt.mask(), mask))
        self.assertEqual(dt.batch_dimension(), 0)

    def test_batch_dimension_1(self) -> None:
        data = torch.randn(3, 4)
        mask = torch.ones(3, 4, dtype=torch.bool)
        dt = torch.classes.a11.DenseMaskedTensor(data, mask, 1)
        self.assertEqual(dt.batch_dimension(), 1)


class TestDenseTensorTorchbind(unittest.TestCase):
    def test_create_and_access(self) -> None:
        data = torch.randn(5, 3)
        dt = torch.classes.a11.DenseTensor(data, 0)

        self.assertTrue(torch.equal(dt.tensor(), data))
        self.assertEqual(dt.batch_dimension(), 0)

    def test_batch_dimension_1(self) -> None:
        data = torch.randn(2, 6)
        dt = torch.classes.a11.DenseTensor(data, 1)
        self.assertEqual(dt.batch_dimension(), 1)


class TestStartEndOffsetTensorTorchbind(unittest.TestCase):
    def test_create_and_access(self) -> None:
        offsets = torch.tensor([[0, 2], [2, 5]], dtype=torch.long)
        seo = torch.classes.a11.StartEndOffsetTensor(offsets)

        self.assertTrue(torch.equal(seo.tensor(), offsets))
        self.assertEqual(seo.batch_dimension(), 0)

    def test_rejects_bad_shape(self) -> None:
        with self.assertRaises(RuntimeError):
            torch.classes.a11.StartEndOffsetTensor(torch.zeros(3, dtype=torch.long))
        with self.assertRaises(RuntimeError):
            torch.classes.a11.StartEndOffsetTensor(torch.zeros(3, 3, dtype=torch.long))

    def test_downcast_through_base_from_dict_tensor(self) -> None:
        offsets = torch.tensor([[0, 2], [2, 5]], dtype=torch.long)
        dict_tensor = torch.classes.a11.DictTensor(
            {"ad": torch.classes.a11.StartEndOffsetTensor(offsets)}
        )

        base = dict_tensor.get("ad")
        self.assertTrue(base.is_start_end_offset())
        self.assertTrue(torch.equal(base.as_start_end_offset().tensor(), offsets))

    def test_scripted_constructor_and_downcast(self) -> None:
        @torch.jit.script
        def make_offsets(
            offsets: torch.Tensor,
        ) -> torch.classes.a11.StartEndOffsetTensor:
            return torch.classes.a11.StartEndOffsetTensor(offsets)

        @torch.jit.script
        def unpack_offsets(
            dict_tensor: torch.classes.a11.DictTensor,
        ) -> torch.Tensor:
            return dict_tensor.get("ad").as_start_end_offset().tensor()

        offsets = torch.tensor([[0, 2], [2, 5]], dtype=torch.long)
        seo = make_offsets(offsets)
        dict_tensor = torch.classes.a11.DictTensor({"ad": seo})

        self.assertTrue(torch.equal(unpack_offsets(dict_tensor), offsets))


class TestDictTensorBatchSizeTorchbind(unittest.TestCase):
    def test_explicit_batch_size(self) -> None:
        empty = torch.classes.a11.DictTensor.empty(3)
        self.assertEqual(empty.size(), 0)
        self.assertEqual(empty.batch_size(), 3)

        child = torch.classes.a11.DenseTensor(torch.zeros(4), 0)
        from_factory = torch.classes.a11.DictTensor({"feature": child}, 4)
        self.assertEqual(from_factory.size(), 1)
        self.assertEqual(from_factory.batch_size(), 4)
        self.assertEqual(from_factory.get("feature").as_dense().tensor().shape, (4,))
        with self.assertRaisesRegex(RuntimeError, "child batch size"):
            torch.classes.a11.DictTensor({"feature": child}, 7)
        self.assertEqual(torch.classes.a11.DictTensor.empty().batch_size(), 0)

    def test_scripted_empty_with_batch_size(self) -> None:
        @torch.jit.script
        def make_empty(batch_size: int) -> torch.classes.a11.DictTensor:
            entries = torch.jit.annotate(Dict[str, Any], {})
            return torch.classes.a11.DictTensor(entries, batch_size)

        self.assertEqual(make_empty(5).batch_size(), 5)


class TestListTensorBatchSizeTorchbind(unittest.TestCase):
    def test_explicit_batch_size_for_empty_list(self) -> None:
        empty = torch.classes.a11.ListTensor.empty(4)
        self.assertEqual(empty.size(), 0)
        self.assertEqual(empty.batch_size(), 4)

    def test_explicit_batch_preserves_structural_children(self) -> None:
        elements = torch.jit.annotate(List[Any], [])
        elements.append(torch.classes.a11.DenseTensor(torch.zeros(3), 0))
        structural = torch.classes.a11.ListTensor(elements, 2)

        self.assertEqual(structural.batch_size(), 2)
        self.assertEqual(structural.size(), 1)
        self.assertEqual(structural.get(0).as_dense().tensor().shape, (3,))

    def test_rejects_negative_batch_size(self) -> None:
        elements = torch.jit.annotate(List[Any], [])
        with self.assertRaises(RuntimeError):
            torch.classes.a11.ListTensor(elements, -1)

    def test_scripted_constructor_with_batch_size(self) -> None:
        @torch.jit.script
        def logical_batch_size(batch_size: int) -> int:
            elements = torch.jit.annotate(List[Any], [])
            return torch.classes.a11.ListTensor(elements, batch_size).batch_size()

        self.assertEqual(logical_batch_size(4), 4)


class TestWeightedJaggedTensorTorchbind(unittest.TestCase):
    def test_create_and_access(self) -> None:
        values = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
        # offsets stores row starts only (no trailing end): 2 rows → [10,20], [30,40,50]
        offsets = torch.tensor([0, 2], dtype=torch.int32)
        dwt = torch.classes.a11.DenseWeightedTensor(values, weights, 0)
        st = torch.classes.a11.JaggedTensor(dwt, offsets)
        weighted = st.values().as_dense_weighted()
        self.assertTrue(torch.equal(weighted.tensor(), values))
        self.assertTrue(torch.equal(weighted.weights(), weights))
        self.assertTrue(torch.equal(st.offsets(), offsets))


class TestJaggedTensorTorchbind(unittest.TestCase):
    def test_create_from_tensor_base(self) -> None:
        values = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
        offsets = torch.tensor([0, 2], dtype=torch.int32)
        dense = torch.classes.a11.DenseTensor(values, 0)
        st = torch.classes.a11.JaggedTensor(dense, offsets)

        self.assertTrue(torch.equal(st.values().as_dense().tensor(), values))
        self.assertTrue(torch.equal(st.offsets(), offsets))

    def test_empty_rows(self) -> None:
        # 3 rows: row0=[1], row1=[], row2=[2]
        values = torch.tensor([1, 2], dtype=torch.long)
        offsets = torch.tensor([0, 1, 1], dtype=torch.int32)
        dense = torch.classes.a11.DenseTensor(values, 0)
        st = torch.classes.a11.JaggedTensor(dense, offsets)

        self.assertTrue(torch.equal(st.values().as_dense().tensor(), values))
        self.assertTrue(torch.equal(st.offsets(), offsets))


class TestKeyedJaggedTensorTorchbind(unittest.TestCase):
    # 2 keys x 2 rows. f0: [1,2], [3]. f1: [4], [5,6].
    KEYS: List[str] = ["f0", "f1"]
    FLAT_LENGTHS: torch.Tensor = torch.tensor([2, 1, 1, 2], dtype=torch.int32)
    VALUES: torch.Tensor = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)

    def _make(self) -> Any:
        return torch.classes.a11.KeyedJaggedTensor(
            self.KEYS,
            self.FLAT_LENGTHS,
            torch.classes.a11.DenseTensor(self.VALUES, 0),
        )

    def test_create_and_access(self) -> None:
        kjt = self._make()

        self.assertEqual(kjt.keys(), self.KEYS)
        self.assertTrue(torch.equal(kjt.flat_lengths(), self.FLAT_LENGTHS))
        self.assertTrue(torch.equal(kjt.lengths(), self.FLAT_LENGTHS.reshape(2, 2)))
        self.assertTrue(
            torch.equal(kjt.length_per_key(), torch.tensor([3, 3], dtype=torch.long))
        )
        self.assertTrue(torch.equal(kjt.values().as_dense().tensor(), self.VALUES))

    def test_rejects_lengths_that_do_not_sum_to_the_values(self) -> None:
        with self.assertRaises(RuntimeError):
            torch.classes.a11.KeyedJaggedTensor(
                self.KEYS,
                torch.tensor([2, 1, 1, 9], dtype=torch.int32),
                torch.classes.a11.DenseTensor(self.VALUES, 0),
            )

    def test_downcast_through_base_from_dict_tensor(self) -> None:
        dict_tensor = torch.classes.a11.DictTensor({"ad": self._make()})

        base = dict_tensor.get("ad")
        self.assertTrue(base.is_keyed_jagged())
        self.assertFalse(base.is_sparse())
        self.assertTrue(
            torch.equal(base.as_keyed_jagged().flat_lengths(), self.FLAT_LENGTHS)
        )

    def test_scripted_constructor_and_downcast(self) -> None:
        @torch.jit.script
        def make_keyed_jagged(
            keys: List[str],
            lengths: torch.Tensor,
            values: torch.Tensor,
        ) -> torch.classes.a11.KeyedJaggedTensor:
            return torch.classes.a11.KeyedJaggedTensor(
                keys, lengths, torch.classes.a11.DenseTensor(values, 0)
            )

        @torch.jit.script
        def unpack_length_per_key(
            dict_tensor: torch.classes.a11.DictTensor,
        ) -> torch.Tensor:
            return dict_tensor.get("ad").as_keyed_jagged().length_per_key()

        kjt = make_keyed_jagged(self.KEYS, self.FLAT_LENGTHS, self.VALUES)
        dict_tensor = torch.classes.a11.DictTensor({"ad": kjt})

        self.assertTrue(
            torch.equal(
                unpack_length_per_key(dict_tensor),
                torch.tensor([3, 3], dtype=torch.long),
            )
        )


class TestDenseWeightedTensorTorchbind(unittest.TestCase):
    def test_create_and_access(self) -> None:
        data = torch.randn(3, 4)
        weights = torch.randn(3, 4)
        dwt = torch.classes.a11.DenseWeightedTensor(data, weights, 0)
        self.assertTrue(torch.equal(dwt.tensor(), data))
        self.assertTrue(torch.equal(dwt.weights(), weights))
        self.assertEqual(dwt.batch_dimension(), 0)


class TestNestedJaggedTensorTorchbind(unittest.TestCase):
    """Test nested JaggedTensor composition for event jagged features."""

    def test_create_and_access(self) -> None:
        outer_offsets = torch.tensor([0, 2], dtype=torch.int32)
        inner_offsets = torch.tensor([0, 2, 3], dtype=torch.int32)
        values = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
        inner_dense = torch.classes.a11.DenseTensor(values, 0)
        inner_jagged = torch.classes.a11.JaggedTensor(inner_dense, inner_offsets)
        outer = torch.classes.a11.JaggedTensor(inner_jagged, outer_offsets)

        self.assertTrue(torch.equal(outer.offsets(), outer_offsets))
        inner = outer.values().as_sparse()
        self.assertTrue(torch.equal(inner.offsets(), inner_offsets))
        self.assertTrue(torch.equal(inner.values().as_dense().tensor(), values))

    def test_empty_rows(self) -> None:
        # Row 0: 0 events, Row 1: 1 event [[10,20]]
        outer_offsets = torch.tensor([0, 0], dtype=torch.int32)
        inner_offsets = torch.tensor([0], dtype=torch.int32)
        values = torch.tensor([10, 20], dtype=torch.long)
        inner_dense = torch.classes.a11.DenseTensor(values, 0)
        inner_jagged = torch.classes.a11.JaggedTensor(inner_dense, inner_offsets)
        outer = torch.classes.a11.JaggedTensor(inner_jagged, outer_offsets)

        self.assertTrue(torch.equal(outer.offsets(), outer_offsets))
        inner = outer.values().as_sparse()
        self.assertTrue(torch.equal(inner.offsets(), inner_offsets))
        self.assertTrue(torch.equal(inner.values().as_dense().tensor(), values))


class TestDowncastThroughBase(unittest.TestCase):
    """Verify that as_* downcast methods on TensorBase work correctly
    when the object is received through a base-typed return (e.g.
    JaggedTensor.values() returns TensorBase)."""

    def test_as_dense_weighted_from_jagged_values(self) -> None:
        values = torch.tensor([10, 20, 30], dtype=torch.long)
        weights = torch.tensor([0.1, 0.2, 0.3])
        offsets = torch.tensor([0, 2], dtype=torch.int32)
        dwt = torch.classes.a11.DenseWeightedTensor(values, weights, 0)
        st = torch.classes.a11.JaggedTensor(dwt, offsets)

        # values() returns TensorBase; downcast to DenseWeightedTensor.
        inner = st.values()
        self.assertTrue(inner.is_dense_weighted())
        self.assertFalse(inner.is_dense_masked())
        self.assertFalse(inner.is_dense())
        self.assertFalse(inner.is_sparse())

        weighted = inner.as_dense_weighted()
        self.assertTrue(torch.equal(weighted.tensor(), values))
        self.assertTrue(torch.equal(weighted.weights(), weights))
        self.assertEqual(weighted.batch_dimension(), 0)

    def test_as_dense_from_jagged_values(self) -> None:
        values = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
        offsets = torch.tensor([0, 3], dtype=torch.int32)
        dense = torch.classes.a11.DenseTensor(values, 0)
        st = torch.classes.a11.JaggedTensor(dense, offsets)

        inner = st.values()
        self.assertTrue(inner.is_dense())
        self.assertFalse(inner.is_dense_weighted())

        dnm = inner.as_dense()
        self.assertTrue(torch.equal(dnm.tensor(), values))
        self.assertEqual(dnm.batch_dimension(), 0)

    def test_as_dense_masked_from_jagged_values(self) -> None:
        """DenseMaskedTensor wrapped in a JaggedTensor — downcast via TensorBase."""
        data = torch.randn(2, 3)
        mask = torch.ones(2, 3, dtype=torch.bool)
        dt = torch.classes.a11.DenseMaskedTensor(data, mask, 0)
        st = torch.classes.a11.JaggedTensor(dt, torch.tensor([0], dtype=torch.int32))

        inner = st.values()
        self.assertTrue(inner.is_dense_masked())
        d = inner.as_dense_masked()
        self.assertTrue(torch.equal(d.tensor(), data))
        self.assertTrue(torch.equal(d.mask(), mask))

    def test_wrong_downcast_raises(self) -> None:
        """Downcasting to wrong type should raise."""
        dense = torch.classes.a11.DenseTensor(torch.randn(3), 0)
        st = torch.classes.a11.JaggedTensor(dense, torch.tensor([0], dtype=torch.int32))
        inner = st.values()
        with self.assertRaises(RuntimeError):
            inner.as_dense_weighted()


class TestGenericNonTensorTorchbind(unittest.TestCase):
    def test_empty(self) -> None:
        gnt = torch.classes.a11.GenericNonTensor.empty()
        self.assertEqual(gnt.size(), 0)

    def test_create_from_int_list(self) -> None:
        values = [1, 2, 3]
        gnt = torch.classes.a11.GenericNonTensor(values)
        self.assertEqual(gnt.size(), 3)
        self.assertEqual(gnt.get(0), 1)
        self.assertEqual(gnt.get(1), 2)
        self.assertEqual(gnt.get(2), 3)

    def test_create_from_string_list(self) -> None:
        values = ["hello", "world"]
        gnt = torch.classes.a11.GenericNonTensor(values)
        self.assertEqual(gnt.size(), 2)
        self.assertEqual(gnt.get(0), "hello")
        self.assertEqual(gnt.get(1), "world")

    def test_get_out_of_range_raises(self) -> None:
        gnt = torch.classes.a11.GenericNonTensor([1, 2])
        with self.assertRaises(RuntimeError):
            gnt.get(2)

    def test_is_generic_from_jagged_values(self) -> None:
        # Wrap GenericNonTensor inside a JaggedTensor to get a TensorBase
        # reference, then test is_generic/as_generic on it.
        gnt = torch.classes.a11.GenericNonTensor([1, 2, 3])
        offsets = torch.tensor([0, 1], dtype=torch.int32)
        st = torch.classes.a11.JaggedTensor(gnt, offsets)
        inner = st.values()
        self.assertTrue(inner.is_generic())
        self.assertFalse(inner.is_dense_masked())
        self.assertFalse(inner.is_sparse())
        self.assertFalse(inner.is_list())
        self.assertFalse(inner.is_dict())

    def test_as_generic_from_jagged_values(self) -> None:
        gnt = torch.classes.a11.GenericNonTensor(["a", "b"])
        offsets = torch.tensor([0], dtype=torch.int32)
        st = torch.classes.a11.JaggedTensor(gnt, offsets)
        inner = st.values().as_generic()
        self.assertEqual(inner.size(), 2)
        self.assertEqual(inner.get(0), "a")
        self.assertEqual(inner.get(1), "b")

    def test_nested_list_values(self) -> None:
        values = [[1, 2], [3, 4, 5]]
        gnt = torch.classes.a11.GenericNonTensor(values)
        self.assertEqual(gnt.size(), 2)
        self.assertEqual(gnt.get(0), [1, 2])
        self.assertEqual(gnt.get(1), [3, 4, 5])

    def test_dict_values(self) -> None:
        values = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
        gnt = torch.classes.a11.GenericNonTensor(values)
        self.assertEqual(gnt.size(), 2)
        self.assertEqual(gnt.get(0), {"a": 1, "b": 2})
        self.assertEqual(gnt.get(1), {"a": 3, "b": 4})


class TestJaggedTensorBoundaryRepr(unittest.TestCase):
    """The optional third constructor argument, `boundary_repr`.

    It is the integer form of `JaggedRepr` because TorchScript has no enum
    type. Offsets(0) is the default, so a two-argument call is unchanged.
    Lengths(1) makes the buffer per-row counts: `offsets()` rejects it and
    `offsets_to_lengths()` hands it back verbatim instead of differencing it.
    """

    # Two rows holding one value each, written both ways.
    VALUES: torch.Tensor = torch.tensor([10, 20], dtype=torch.long)
    OFFSETS: torch.Tensor = torch.tensor([0, 1], dtype=torch.int32)
    LENGTHS: torch.Tensor = torch.tensor([1, 1], dtype=torch.int32)

    def _jagged(self, boundaries: torch.Tensor, boundary_repr: int) -> Any:
        return torch.classes.a11.JaggedTensor(
            torch.classes.a11.DenseTensor(self.VALUES, 0), boundaries, boundary_repr
        )

    def test_two_argument_form_defaults_to_offsets(self) -> None:
        dense = torch.classes.a11.DenseTensor(self.VALUES, 0)
        jagged = torch.classes.a11.JaggedTensor(dense, self.OFFSETS)

        self.assertEqual(jagged.boundary_repr(), 0)
        self.assertTrue(torch.equal(jagged.offsets(), self.OFFSETS))
        self.assertTrue(torch.equal(jagged.offsets_to_lengths(), self.LENGTHS))

    def test_lengths_repr_keeps_the_buffer_verbatim(self) -> None:
        jagged = self._jagged(self.LENGTHS, 1)

        self.assertEqual(jagged.boundary_repr(), 1)
        self.assertTrue(torch.equal(jagged.boundaries(), self.LENGTHS))
        self.assertTrue(torch.equal(jagged.offsets_to_lengths(), self.LENGTHS))
        with self.assertRaisesRegex(RuntimeError, "boundaries are lengths"):
            jagged.offsets()

    def test_explicit_offsets_repr_matches_the_default(self) -> None:
        jagged = self._jagged(self.OFFSETS, 0)

        self.assertEqual(jagged.boundary_repr(), 0)
        self.assertTrue(torch.equal(jagged.offsets(), self.OFFSETS))

    def test_unknown_repr_code_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "JAGGED repr must be"):
            self._jagged(self.LENGTHS, 2)

    def test_lengths_repr_under_torchscript(self) -> None:
        # The scripted preproc wrapper builds the float_map_enrichment no-data
        # marker this way, so the three-argument form has to type-check here.
        @torch.jit.script
        def build_lengths_jagged(
            values: torch.Tensor, lengths: torch.Tensor
        ) -> torch.Tensor:
            jagged = torch.classes.a11.JaggedTensor(
                torch.classes.a11.DenseTensor(values, 0), lengths, 1
            )
            return jagged.offsets_to_lengths()

        self.assertTrue(
            torch.equal(build_lengths_jagged(self.VALUES, self.LENGTHS), self.LENGTHS)
        )


class TestJaggedTensorScriptParity(unittest.TestCase):
    """Verify offsets_to_lengths produces identical results in eager and scripted mode."""

    def test_offsets_to_lengths_1d_script_parity(self) -> None:
        @torch.jit.script
        def scripted_offsets_to_lengths(
            st: torch.classes.a11.JaggedTensor,
        ) -> torch.Tensor:
            return st.offsets_to_lengths()

        values = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
        offsets = torch.tensor([0, 2, 5], dtype=torch.int32)
        dense = torch.classes.a11.DenseTensor(values, 0)
        st = torch.classes.a11.JaggedTensor(dense, offsets)

        eager_result = st.offsets_to_lengths()
        script_result = scripted_offsets_to_lengths(st)
        self.assertTrue(torch.equal(eager_result, script_result))

    def test_offsets_to_lengths_2d_script_parity(self) -> None:
        @torch.jit.script
        def scripted_offsets_to_lengths(
            st: torch.classes.a11.JaggedTensor,
        ) -> torch.Tensor:
            return st.offsets_to_lengths()

        values = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
        offsets = torch.tensor([0, 1, 2, 3, 3, 4], dtype=torch.int32).reshape(2, 3)
        dense = torch.classes.a11.DenseTensor(values, 0)
        st = torch.classes.a11.JaggedTensor(dense, offsets)

        eager_result = st.offsets_to_lengths()
        script_result = scripted_offsets_to_lengths(st)
        self.assertTrue(torch.equal(eager_result, script_result))


class TestDictIntTensorTorchbind(unittest.TestCase):
    def test_create_and_access(self) -> None:
        v1 = torch.classes.a11.DenseTensor(torch.tensor([1, 2, 3]), 0)
        v2 = torch.classes.a11.DenseTensor(torch.tensor([4, 5]), 0)
        s1 = torch.classes.a11.JaggedTensor(v1, torch.tensor([0, 2], dtype=torch.int32))
        s2 = torch.classes.a11.JaggedTensor(v2, torch.tensor([0, 1], dtype=torch.int32))
        d = torch.classes.a11.DictIntTensor({42: s1, 99: s2})
        self.assertEqual(d.size(), 2)
        self.assertEqual(d.batch_size(), 2)
        self.assertEqual(sorted(d.keys()), [42, 99])
        self.assertTrue(d.contains(42))
        self.assertFalse(d.contains(100))
        got = d.get(42).as_sparse()
        self.assertTrue(
            torch.equal(
                got.values().as_dense().tensor(),
                torch.tensor([1, 2, 3]),
            )
        )

    def test_empty(self) -> None:
        d = torch.classes.a11.DictIntTensor.empty()
        self.assertEqual(d.size(), 0)
        self.assertEqual(list(d.keys()), [])
        self.assertEqual(d.batch_size(), 0)

    def test_explicit_batch_size(self) -> None:
        empty = torch.classes.a11.DictIntTensor.empty(6)
        self.assertEqual(empty.size(), 0)
        self.assertEqual(empty.batch_size(), 6)

        child = torch.classes.a11.DenseTensor(torch.zeros(7), 0)
        from_factory = torch.classes.a11.DictIntTensor({42: child}, 7)
        self.assertEqual(from_factory.size(), 1)
        self.assertEqual(from_factory.batch_size(), 7)
        self.assertEqual(from_factory.get(42).as_dense().tensor().shape, (7,))
        with self.assertRaisesRegex(RuntimeError, "child batch size"):
            torch.classes.a11.DictIntTensor({42: child}, 5)

    def test_scripted_empty_with_batch_size(self) -> None:
        @torch.jit.script
        def make_empty(batch_size: int) -> torch.classes.a11.DictIntTensor:
            entries = torch.jit.annotate(Dict[int, Any], {})
            return torch.classes.a11.DictIntTensor(entries, batch_size)

        self.assertEqual(make_empty(6).batch_size(), 6)

    def test_script_access(self) -> None:
        @torch.jit.script
        def get_keys_and_size(
            d: torch.classes.a11.DictIntTensor,
        ) -> Tuple[List[int], int]:
            return d.keys(), d.size()

        v = torch.classes.a11.DenseTensor(torch.tensor([1, 2]), 0)
        s = torch.classes.a11.JaggedTensor(v, torch.tensor([0], dtype=torch.int32))
        d = torch.classes.a11.DictIntTensor({42: s})
        keys, size = get_keys_and_size(d)
        self.assertEqual(keys, [42])
        self.assertEqual(size, 1)


if __name__ == "__main__":
    unittest.main()
