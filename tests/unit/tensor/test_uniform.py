from __future__ import annotations

import math
from unittest.mock import Mock

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.tensor import Add, AsinhUniform, Full, Integer, LogUniform, Uniform
from startorch.tensor.uniform import _UniformFamilyGenerator, _validate_integer_range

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


def test__uniform_family_generator_calls_the_law() -> None:
    law = Mock(return_value=torch.ones(2))
    _UniformFamilyGenerator(law, Full(1.0), Full(2.0)).generate((2,))
    assert objects_are_equal(law.call_args.args, (torch.ones(2), torch.full((2,), 2.0)))


def test__uniform_family_generator_incorrect_bounds() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher"):
        _UniformFamilyGenerator(Mock(), Full(2.0), Full(1.0))
