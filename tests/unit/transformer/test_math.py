from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from startorch.transformer import Cast, Clamp, Logit, Pow, Round

if TYPE_CHECKING:
    from startorch.transformer import TensorTransformer

###########################
#     Tests for Clamp     #
###########################


@pytest.mark.parametrize(
    ("transformer", "expected"),
    [
        (Clamp(min=0.0, max=1.0), [0.0, 0.5, 1.0]),
        (Clamp(min=0.0), [0.0, 0.5, 2.0]),
        (Clamp(max=1.0), [-1.0, 0.5, 1.0]),
        (Pow(2), [1.0, 0.25, 4.0]),
        (Round(), [-1.0, 0.0, 2.0]),
    ],
)
def test_transform(transformer: TensorTransformer, expected: list[float]) -> None:
    values = transformer.transform(torch.tensor([-1.0, 0.5, 2.0]))
    assert torch.equal(values, torch.tensor(expected))


def test_clamp_without_bounds() -> None:
    with pytest.raises(ValueError, match=r"`min` and `max` cannot be both None"):
        Clamp()


###########################
#     Tests for Logit     #
###########################


def test_logit_transform() -> None:
    values = Logit(eps=0.1).transform(torch.tensor([0.0, 0.5]))
    assert torch.allclose(values, torch.tensor([-2.197224577, 0.0]))


##########################
#     Tests for Cast     #
##########################


@pytest.mark.parametrize("dtype", ["long", torch.long])
def test_cast_transform(dtype: str | torch.dtype) -> None:
    values = Cast(dtype).transform(torch.tensor([1.7, -2.3]))
    assert torch.equal(values, torch.tensor([1, -2]))


def test_cast_transform_returns_a_copy() -> None:
    tensor = torch.ones(2)
    Cast("float32").transform(tensor).add_(1)
    assert torch.equal(tensor, torch.ones(2))


@pytest.mark.parametrize("dtype", ["nope", "abs", 1])
def test_cast_incorrect_dtype(dtype: object) -> None:
    with pytest.raises(TypeError, match=r"Incorrect data type"):
        Cast(dtype)
