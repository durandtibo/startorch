from __future__ import annotations

import math
from unittest.mock import Mock

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.compose import Map
from startorch.core import Full
from startorch.op import Add
from startorch.tensor import AsinhUniform, Integer, LogUniform, Uniform
from startorch.tensor.uniform import _UniformFamilyGenerator, _validate_integer_range

#############################################
#     Tests for _validate_integer_range     #
#############################################


def test_validate_integer_range_valid() -> None:
    _validate_integer_range(torch.tensor([0, 1]), torch.tensor([1, 2]))


def test_validate_integer_range_invalid() -> None:
    with pytest.raises(ValueError, match=r"All the `low` values have to be lower than"):
        _validate_integer_range(torch.tensor([0, 2]), torch.tensor([1, 2]))


def test_validate_integer_range_too_large() -> None:
    with pytest.raises(ValueError, match=r"`high - low` values have to be lower or equal"):
        _validate_integer_range(torch.tensor([0]), torch.tensor([2**53 + 1]))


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
    generator = Uniform(0.0, Map(Add(), [math.inf]))
    with pytest.raises(ValueError, match=r"`high` values have to be finite"):
        generator.generate((4,))


def test_uniform_range_overflow() -> None:
    with pytest.raises(ValueError, match=r"`high - low` values have to be finite"):
        Uniform(-3e38, 3e38)


def test_uniform_range_overflow_sampled_bound() -> None:
    generator = Uniform(-3e38, Map(Add(), [3e38]))
    with pytest.raises(ValueError, match=r"`high - low` values have to be finite"):
        generator.generate((4,))


def test_uniform_large_range() -> None:
    values = Uniform(0.0, 3e38).generate((100,), rng=make_torch_generator(42))
    assert torch.unique(values).numel() == 100


def test_integer_largest_range() -> None:
    values = Integer(0, 2**53).generate((1000,), rng=make_torch_generator(42))
    assert torch.any(values % 2 == 1)


@pytest.mark.parametrize(
    ("low", "high"), [(0, 2**53 + 1), (0, 2**62), (-(2**62), 2**62), (-(2**53), 1)]
)
def test_integer_too_large_range(low: int, high: int) -> None:
    with pytest.raises(ValueError, match=r"`high - low` values have to be lower or equal"):
        Integer(low, high)


def test_integer_too_large_sampled_range() -> None:
    generator = Integer(Map(Add(), [0]), 2**62)
    with pytest.raises(ValueError, match=r"`high - low` values have to be lower or equal"):
        generator.generate((4,))


def test__uniform_family_generator_calls_the_law() -> None:
    law = Mock(return_value=torch.ones(2))
    _UniformFamilyGenerator(law, Full(1.0), Full(2.0)).generate((2,))
    assert objects_are_equal(law.call_args.args, (torch.ones(2), torch.full((2,), 2.0)))


def test__uniform_family_generator_incorrect_bounds() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher"):
        _UniformFamilyGenerator(Mock(), Full(2.0), Full(1.0))
