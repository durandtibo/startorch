from __future__ import annotations

import math

import pytest
import torch

from startorch.tensor import Add, AsinhUniform, Integer, LogUniform, Uniform
from startorch.tensor.uniform import _validate_integer_range

#############################################
#     Tests for _validate_integer_range     #
#############################################


def test_validate_integer_range_valid() -> None:
    _validate_integer_range(torch.tensor([0, 1]), torch.tensor([1, 2]))


def test_validate_integer_range_invalid() -> None:
    with pytest.raises(ValueError, match=r"All the `low` values have to be lower than"):
        _validate_integer_range(torch.tensor([0, 2]), torch.tensor([1, 2]))


@pytest.mark.parametrize(("low", "high"), [(0.5, 2.9), (0.0, 2.9), (0.5, 3.0)])
def test_integer_fractional_bounds(low: float, high: float) -> None:
    with pytest.raises(ValueError, match=r"values have to be integers"):
        Integer(low, high)


def test_integer_fractional_sampled_bounds() -> None:
    generator = Integer(Uniform(0.2, 0.8), 3)
    with pytest.raises(ValueError, match=r"`low` values have to be integers"):
        generator.generate((4,))


@pytest.mark.parametrize("cls", [Uniform, LogUniform, AsinhUniform])
def test_uniform_infinite_bound(cls: type) -> None:
    with pytest.raises(ValueError, match=r"`high` values have to be finite"):
        cls(1.0, math.inf)


def test_uniform_infinite_sampled_bound() -> None:
    generator = Uniform(0.0, Add([math.inf]))
    with pytest.raises(ValueError, match=r"`high` values have to be finite"):
        generator.generate((4,))
