from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.mechanism import Lookup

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
