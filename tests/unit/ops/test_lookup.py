from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Op, Var
from startorch.ops import Lookup, Lut, ReadRow, TakeRows

############################
#     Tests for Lookup     #
############################


def test_lookup_repr() -> None:
    assert str(Lookup([[1.0]])).startswith("Lookup(")


def test_lookup_apply() -> None:
    out = Lookup([[0.0, 1.0], [2.0, 3.0]]).apply(torch.tensor([[1], [0]]))
    assert objects_are_equal(out, torch.tensor([[2.0, 3.0], [0.0, 1.0]]))


def test_lookup_apply_integer_table() -> None:
    assert objects_are_equal(Lookup([[5], [6]]).apply(torch.tensor([1])), torch.tensor([6]))


@pytest.mark.parametrize("size", [(), (0,), (2, 3)])
def test_lookup_apply_shape(size: tuple[int, ...]) -> None:
    states = torch.zeros(*size, 1, dtype=torch.long)
    assert Lookup([[1.0, 2.0]]).apply(states).shape == (*size, 2)


def test_lookup_output_does_not_share_the_table() -> None:
    mechanism = Lookup([[1.0]])
    mechanism.apply(torch.tensor([0])).add_(1)
    assert objects_are_equal(mechanism.apply(torch.tensor([0])), torch.tensor([1.0]))


def test_lookup_does_not_share_data() -> None:
    table = torch.ones(1, 1)
    mechanism = Lookup(table)
    table.add_(1)
    assert objects_are_equal(mechanism.apply(torch.tensor([0])), torch.tensor([1.0]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_lookup_apply_incorrect_dtype(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match=r"states have to be integers"):
        Lookup([[1.0]]).apply(torch.zeros(2, 1, dtype=dtype))


def test_lookup_apply_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"last dimension of `inputs` has to be 1"):
        Lookup([[1.0]]).apply(torch.zeros(2, 2, dtype=torch.long))


@pytest.mark.parametrize("state", [-1, 2])
def test_lookup_apply_incorrect_state(state: int) -> None:
    with pytest.raises(ValueError, match=r"states have to be in \[0, 2\)"):
        Lookup([[1.0], [2.0]]).apply(torch.tensor([state]))


def test_lookup_incorrect_ndim() -> None:
    with pytest.raises(ValueError, match=r"`table` has to be a 2D tensor"):
        Lookup([1.0, 2.0])


def test_lookup_not_finite() -> None:
    with pytest.raises(ValueError, match=r"`table` values have to be finite"):
        Lookup([[math.nan]])


#########################
#     Tests for Lut     #
#########################


def test_lut_transform() -> None:
    assert objects_are_equal(
        Lut(torch.tensor([5.0, 4.0, 3.0])).apply(torch.tensor([[2, 0]])),
        torch.tensor([[3.0, 5.0]]),
    )


def test_lut_list() -> None:
    assert objects_are_equal(Lut([5, 4]).apply(torch.tensor([1])), torch.tensor([4]))


def test_lut_does_not_share_data() -> None:
    weights = torch.ones(2)
    transformer = Lut(weights)
    weights.fill_(3.0)
    assert objects_are_equal(transformer.apply(torch.tensor([0])), torch.ones(1))


def test_lut_output_does_not_share_table() -> None:
    transformer = Lut([1.0, 2.0])
    transformer.apply(torch.tensor(0)).fill_(3.0)
    assert objects_are_equal(transformer.apply(torch.tensor(0)), torch.tensor(1.0))


def test_lut_scalar_weights() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        Lut(1.0)


@pytest.mark.parametrize("index", [-1, 3])
def test_lut_index_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"All the indices have to be in \[0, 3\)"):
        Lut([1, 2, 3]).apply(torch.tensor([0, index]))


@pytest.mark.parametrize("indices", [torch.tensor([True, False]), torch.tensor([1.0])])
def test_lut_index_not_integer(indices: torch.Tensor) -> None:
    with pytest.raises(TypeError, match=r"The indices have to be integers"):
        Lut([1, 2, 3]).apply(indices)


def test_lut_uint8_indices() -> None:
    assert objects_are_equal(
        Lut([5, 4]).apply(torch.tensor([1, 0], dtype=torch.uint8)), torch.tensor([4, 5])
    )


def test_lut_empty_indices() -> None:
    assert objects_are_equal(
        Lut([5, 4]).apply(torch.empty(0, dtype=torch.long)), torch.empty(0, dtype=torch.long)
    )


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (Lut([1.0, 2.0]), [Var("int", (3,))], Var("float", (3,))),
        (Lut([1.0, 2.0]), [Var("int")], Var("float")),
        (Lut([[1.0, 2.0]]), [Var("int")], Var("float", (2,))),
        (Lookup([[1.0, 2.0]]), [Var("int", (1,))], Var("float", (2,))),
    ],
)
def test_lookup_infer(operation: Op, inputs: list[Var], output: Var) -> None:
    assert operation.infer(*inputs) == output


def test_lut_infer_float_indices() -> None:
    with pytest.raises(TypeError, match=r"The indices have to be integers"):
        Lut([1.0]).infer(Var("float"))


def test_lookup_infer_float_states() -> None:
    with pytest.raises(TypeError, match=r"The states have to be integers"):
        Lookup([[1.0]]).infer(Var("float"))


def test_lookup_infer_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"`inputs` has to have 1 features"):
        Lookup([[1.0]]).infer(Var("int", (3,)))


def test_lookup_infer_too_many_categories() -> None:
    with pytest.raises(ValueError, match=r"at most 2 categories"):
        Lookup([[1.0], [2.0]]).infer(Var("int", (1,), categories=3))


def test_lut_infer_too_many_categories() -> None:
    with pytest.raises(ValueError, match=r"at most 2 categories"):
        Lut([1.0, 2.0]).infer(Var("int", categories=3))


##############################
#     Tests for TakeRows     #
##############################


TABLE = torch.tensor([[[0.0], [1.0]], [[2.0], [3.0]]])


def test_take_rows_apply() -> None:
    assert objects_are_equal(
        TakeRows().apply(torch.tensor([[1, 0], [0, 1]]), TABLE),
        torch.tensor([[[1.0], [0.0]], [[2.0], [3.0]]]),
    )


def test_take_rows_apply_no_key() -> None:
    assert TakeRows().apply(torch.empty(2, 0, dtype=torch.long), TABLE).shape == (2, 0, 1)


def test_take_rows_axis() -> None:
    assert TakeRows(axis="event").axis == "event"


def test_take_rows_incorrect_axis() -> None:
    with pytest.raises(TypeError, match=r"axis"):
        TakeRows(axis=1)


@pytest.mark.parametrize("key", [-1, 2])
def test_take_rows_apply_key_out_of_range(key: int) -> None:
    with pytest.raises(ValueError, match=r"All the keys have to be in \[0, 2\)"):
        TakeRows().apply(torch.full((2, 1), key), TABLE)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_take_rows_apply_incorrect_dtype(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match=r"keys have to be integers"):
        TakeRows().apply(torch.zeros(2, 1, dtype=dtype), TABLE)


def test_take_rows_infer() -> None:
    var = TakeRows().infer(Var("int", categories=2), Var("float", (2, 3)))
    assert var == Var("float", (3,))


def test_take_rows_infer_keeps_categories() -> None:
    var = TakeRows().infer(Var("int"), Var("int", (2,), categories=5))
    assert var == Var("int", (), categories=5)


def test_take_rows_infer_keys_not_integers() -> None:
    with pytest.raises(TypeError, match=r"keys have to be integers"):
        TakeRows().infer(Var("float"), Var("float", (2,)))


def test_take_rows_infer_keys_not_scalars() -> None:
    with pytest.raises(ValueError, match=r"keys have to be scalars"):
        TakeRows().infer(Var("int", (2,)), Var("float", (2,)))


def test_take_rows_infer_scalar_table() -> None:
    with pytest.raises(ValueError, match=r"dimension of rows"):
        TakeRows().infer(Var("int"), Var("float"))


def test_take_rows_infer_too_many_categories() -> None:
    with pytest.raises(ValueError, match=r"at most 2 categories"):
        TakeRows().infer(Var("int", categories=3), Var("float", (2,)))


#############################
#     Tests for ReadRow     #
#############################


def test_read_row_apply() -> None:
    table = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    output = ReadRow().apply(torch.tensor([1, 0]), table)
    assert objects_are_equal(output, torch.tensor([[3, 4], [5, 6]]))


@pytest.mark.parametrize("index", [-1, 2])
def test_read_row_apply_incorrect_index(index: int) -> None:
    with pytest.raises(ValueError, match=r"All the indices have to be in"):
        ReadRow().apply(torch.tensor([index]), torch.zeros(1, 2))


def test_read_row_infer() -> None:
    inferred = ReadRow().infer(Var("int", (), categories=3), Var("float", (3, 2)))
    assert inferred == Var("float", (2,))


def test_read_row_infer_incorrect_kind() -> None:
    with pytest.raises(TypeError, match=r"The indices have to be integers"):
        ReadRow().infer(Var("float", ()), Var("float", (3,)))


def test_read_row_infer_incorrect_index_shape() -> None:
    with pytest.raises(ValueError, match=r"The indices have to be scalars"):
        ReadRow().infer(Var("int", (2,)), Var("float", (3,)))


def test_read_row_infer_scalar_table() -> None:
    with pytest.raises(ValueError, match=r"a dimension of rows"):
        ReadRow().infer(Var("int", ()), Var("float", ()))
