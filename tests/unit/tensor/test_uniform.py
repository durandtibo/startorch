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
from startorch.tensor.uniform import (
    _check_range,
    _range_conditions,
    _UniformFamilyGenerator,
    _validate_integer_range,
)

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


#######################################
#     Tests for _range_conditions     #
#######################################


@pytest.mark.parametrize(
    ("law", "low", "high", "expected"),
    [
        ("uniform", torch.tensor([0.0]), 1.0, [True, True]),
        ("uniform", torch.tensor([2.0]), 1.0, [False, True]),
        ("uniform", torch.tensor([-3e38]), 3e38, [True, False]),
        ("log_uniform", 1.0, torch.tensor([2.0]), [True]),
    ],
)
def test__range_conditions(
    law: str, low: float | torch.Tensor, high: float | torch.Tensor, expected: list[bool]
) -> None:
    conditions = _range_conditions(law, {"low": low, "high": high})
    assert [bool(condition) for condition in conditions] == expected


##################################
#     Tests for _check_range     #
##################################


def test__check_range_valid() -> None:
    assert _check_range("uniform", {"low": 0.0, "high": torch.ones(3)}) is None


def test__check_range_not_ordered() -> None:
    with pytest.raises(ValueError, match=r"higher than its associated value"):
        _check_range("log_uniform", {"low": torch.tensor([2.0]), "high": 1.0})


def test__check_range_infinite_width() -> None:
    with pytest.raises(ValueError, match=r"`high - low` values have to be finite"):
        _check_range("uniform", {"low": torch.tensor([-3e38]), "high": 3e38})


def test_integer_constant_bounds_values() -> None:
    values = Integer(3, 5).generate((100,), rng=make_torch_generator(1))
    assert values.unique().tolist() == [3, 4]


def test_integer_constant_bounds_same_values_as_generated_bounds() -> None:
    constant = Integer(3, 50).generate((10,), rng=make_torch_generator(1))
    generated = Integer(Integer(3, 4), 50).generate((10,), rng=make_torch_generator(1))
    assert objects_are_equal(constant, generated)


def test__check_range_valid_without_width() -> None:
    assert _check_range("log_uniform", {"low": 1.0, "high": 2.0}) is None
