from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch

from startorch.core import Field, Op
from startorch.op import Cast, Clamp, Logit, Pow, Round

if TYPE_CHECKING:
    from startorch.core import Op

###########################
#     Tests for Clamp     #
###########################


@pytest.mark.parametrize(
    ("transformer", "expected"),
    [
        (Clamp(min_value=0.0, max_value=1.0), [0.0, 0.5, 1.0]),
        (Clamp(min_value=0.0), [0.0, 0.5, 2.0]),
        (Clamp(max_value=1.0), [-1.0, 0.5, 1.0]),
        (Pow(2), [1.0, 0.25, 4.0]),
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


@pytest.mark.parametrize("exponent", [math.nan, math.inf])
def test_pow_not_finite_exponent(exponent: float) -> None:
    with pytest.raises(ValueError, match=r"exponent must be finite"):
        Pow(exponent)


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
        (Clamp(min_value=0), [Field("int", (3,), time=True)], Field("int", (3,), time=True)),
        (Clamp(min_value=0.5), [Field("int", (3,), time=True)], Field("float", (3,), time=True)),
        (Pow(2), [Field("int", (3,), time=True)], Field("int", (3,), time=True)),
        (Pow(0.5), [Field("int", (3,), time=True)], Field("float", (3,), time=True)),
        (Round(), [Field("int", (3,), time=True)], Field("int", (3,), time=True)),
        (Logit(), [Field("int", (3,), time=True)], Field("float", (3,), time=True)),
        (Cast(torch.long), [Field("float", (3,), time=True)], Field("int", (3,), time=True)),
    ],
)
def test_math_infer(operation: Op, inputs: list[Field], output: Field) -> None:
    assert operation.infer(*inputs) == output
