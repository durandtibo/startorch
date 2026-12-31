from __future__ import annotations

import math
from typing import Any
from unittest.mock import patch

import pytest
import torch

from startorch.compose import Vanilla
from startorch.sequence import AutoRegressive
from startorch.tensor import Uniform

####################################
#     Tests for AutoRegressive     #
####################################


def make(**kwargs: Any) -> AutoRegressive:
    parameters = {
        "value": 1.0,
        "coefficient": 1.0,
        "noise": 0.0,
        "order": 2,
        "max_abs_value": 100.0,
        "warmup": 0,
    }
    parameters.update(kwargs)
    return AutoRegressive(**parameters)


def test_auto_regressive_generate() -> None:
    values = make().generate((1, 5))
    assert torch.equal(values, torch.tensor([[1.0, 1.0, 2.0, 3.0, 5.0]]))


def test_auto_regressive_generate_clamps() -> None:
    values = make(max_abs_value=2.5).generate((1, 5))
    assert torch.equal(values, torch.tensor([[1.0, 1.0, 2.0, 2.5, 2.5]]))


def test_auto_regressive_generate_warmup() -> None:
    values = make(warmup=1).generate((1, 3))
    assert torch.equal(values, torch.tensor([[2.0, 3.0, 5.0]]))


@pytest.mark.parametrize(("value", "expected"), [(100.0, 1.0), (-100.0, -1.0)])
def test_auto_regressive_generate_clamps_initial_values(value: float, expected: float) -> None:
    values = make(value=value, coefficient=0.0, max_abs_value=1.0).generate((1, 2))
    assert torch.equal(values, torch.full((1, 2), expected))


def test_auto_regressive_generate_does_not_modify_initial_values() -> None:
    data = torch.full((1, 2), 100.0)
    make(value=Vanilla(data), max_abs_value=1.0).generate((1, 4))
    assert torch.equal(data, torch.full((1, 2), 100.0))


@pytest.mark.parametrize("order", [0, -1])
def test_auto_regressive_incorrect_constant_order(order: int) -> None:
    with pytest.raises(
        ValueError, match=r"All the `order` values have to be greater or equal to 1"
    ):
        make(order=order)


def test_auto_regressive_incorrect_sampled_order() -> None:
    generator = make(order=Uniform(0.2, 0.8))
    with pytest.raises(ValueError, match=r"All the `order` values have to be integers"):
        generator.generate((2, 4))


def test_auto_regressive_incorrect_max_abs_value() -> None:
    with pytest.raises(ValueError, match=r"max_abs_value must be greater than 0"):
        make(max_abs_value=0.0)


def test_auto_regressive_incorrect_warmup() -> None:
    with pytest.raises(ValueError, match=r"warmup must be greater than or equal to 0"):
        make(warmup=-1)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_auto_regressive_not_finite_max_abs_value(value: float) -> None:
    with pytest.raises(ValueError, match=r"max_abs_value must be finite"):
        make(max_abs_value=value)


def test_auto_regressive_incorrect_warmup_type() -> None:
    with pytest.raises(TypeError, match=r"warmup must be an int"):
        make(warmup=1.5)


def test_auto_regressive_value_size() -> None:
    value = Uniform()
    with patch.object(value, "generate", wraps=value.generate) as generate:
        AutoRegressive(
            value=value, coefficient=0.0, noise=0.0, order=3, max_abs_value=1.0
        ).generate((2, 5, 4))
    assert [call.args for call in generate.call_args_list] == [((2, 3, 4),)]


@pytest.mark.parametrize("warmup", [0, 1])
def test_auto_regressive_sequence_shorter_than_order(warmup: int) -> None:
    generator = AutoRegressive(
        value=1.0, coefficient=0.0, noise=0.0, order=3, max_abs_value=5.0, warmup=warmup
    )
    assert generator.generate((2, 1)).shape == (2, 1)


@pytest.mark.parametrize("name", ["value", "coefficient", "noise"])
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_auto_regressive_not_finite_parameter(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=rf"`{name}` values have to be finite"):
        make(**{name: value})
