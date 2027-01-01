from __future__ import annotations

import math

import pytest
import torch

from startorch.core import Op, Var
from startorch.ops import Cast, Clamp, Logit, Round

###########################
#     Tests for Clamp     #
###########################


@pytest.mark.parametrize(
    ("transformer", "expected"),
    [
        (Clamp(min_value=0.0, max_value=1.0), [0.0, 0.5, 1.0]),
        (Clamp(min_value=0.0), [0.0, 0.5, 2.0]),
        (Clamp(max_value=1.0), [-1.0, 0.5, 1.0]),
        (Round(), [-1.0, 0.0, 2.0]),
    ],
)
def test_transform(transformer: Op, expected: list[float]) -> None:
    values = transformer.apply(torch.tensor([-1.0, 0.5, 2.0]))
    assert torch.equal(values, torch.tensor(expected))


def test_clamp_without_bounds() -> None:
    with pytest.raises(ValueError, match=r"`min_value` and `max_value` cannot be both None"):
        Clamp()


###########################
#     Tests for Logit     #
###########################


def test_logit_transform() -> None:
    values = Logit(eps=0.1).apply(torch.tensor([0.0, 0.5]))
    assert torch.allclose(values, torch.tensor([-2.197224577, 0.0]))


##########################
#     Tests for Cast     #
##########################


@pytest.mark.parametrize("dtype", ["long", torch.long])
def test_cast_transform(dtype: str | torch.dtype) -> None:
    values = Cast(dtype).apply(torch.tensor([1.7, -2.3]))
    assert torch.equal(values, torch.tensor([1, -2]))


def test_cast_transform_returns_a_copy() -> None:
    tensor = torch.ones(2)
    Cast("float32").apply(tensor).add_(1)
    assert torch.equal(tensor, torch.ones(2))


@pytest.mark.parametrize("dtype", ["nope", "abs", 1])
def test_cast_incorrect_dtype(dtype: object) -> None:
    with pytest.raises(TypeError, match=r"Incorrect data type"):
        Cast(dtype)


@pytest.mark.parametrize(
    ("min_value", "max_value"), [(math.nan, None), (None, math.nan), (2.0, 1.0)]
)
def test_clamp_incorrect_bounds(min_value: float | None, max_value: float | None) -> None:
    with pytest.raises(ValueError, match=r"must be greater than or equal to"):
        Clamp(min_value=min_value, max_value=max_value)


def test_round_incorrect_decimals() -> None:
    with pytest.raises(TypeError, match=r"decimals must be an int"):
        Round(decimals="a")


@pytest.mark.parametrize("eps", [-0.1, 0.6, math.nan])
def test_logit_incorrect_eps(eps: float) -> None:
    with pytest.raises(ValueError, match=r"eps must be in the range"):
        Logit(eps=eps)


@pytest.mark.parametrize("name", ["min_value", "max_value"])
def test_clamp_bool_bound(name: str) -> None:
    with pytest.raises(TypeError, match=rf"{name} must be a real number"):
        Clamp(**{name: True})


def test_logit_bool_eps() -> None:
    with pytest.raises(TypeError, match=r"eps must be a real number"):
        Logit(eps=False)


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (Clamp(min_value=0), [Var("int", (3,))], Var("int", (3,))),
        (Clamp(min_value=0.5), [Var("int", (3,))], Var("float", (3,))),
        (Round(), [Var("float", (3,))], Var("float", (3,))),
        (Logit(), [Var("int", (3,))], Var("float", (3,))),
        (Cast(torch.long), [Var("float", (3,))], Var("int", (3,))),
    ],
)
def test_math_infer(operation: Op, inputs: list[Var], output: Var) -> None:
    assert operation.infer(*inputs) == output


@pytest.mark.parametrize(
    ("operation", "kind"),
    [(Clamp(min_value=0), "bool"), (Round(), "bool"), (Round(), "int")],
)
def test_math_infer_unsupported_kind(operation: Op, kind: str) -> None:
    with pytest.raises(TypeError, match=rf"does not support values of kind '{kind}'"):
        operation.infer(Var(kind))


def test_cast_infer_num_categories() -> None:
    assert Cast("long", num_categories=3).infer(Var("float")) == Var("int", categories=3)


def test_cast_infer_keeps_the_categories() -> None:
    assert Cast("int32").infer(Var("int", categories=3)) == Var("int", categories=3)


def test_cast_infer_float_drops_the_categories() -> None:
    assert Cast("float32").infer(Var("int", categories=3)) == Var("float")


def test_cast_num_categories_of_floats() -> None:
    with pytest.raises(ValueError, match=r"Only integer data types have categories"):
        Cast("float32", num_categories=2)


def test_cast_num_categories_incorrect() -> None:
    with pytest.raises(ValueError, match=r"num_categories"):
        Cast("long", num_categories=0)


def test_cast_apply_not_a_category() -> None:
    with pytest.raises(ValueError, match=r"have to be categories in \[0, 2\)"):
        Cast("long", num_categories=2).apply(torch.tensor([2.0]))
