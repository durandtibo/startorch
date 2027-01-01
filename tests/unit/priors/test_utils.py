from __future__ import annotations

import math

import pytest
import torch

from startorch import Model
from startorch.laws import Normal
from startorch.priors.utils import (
    draw_int,
    draw_uniform,
    make_network,
    validate_bounds,
    validate_int_bounds,
)

#####################################
#     Tests for validate_bounds     #
#####################################


@pytest.mark.parametrize("bounds", [(1, 5), [1, 5]])
def test_validate_bounds(bounds: list | tuple) -> None:
    assert validate_bounds(bounds, low=1, name="x") == (1, 5)


@pytest.mark.parametrize("bounds", [(0, 5), (5, 1), (1, 2, 3), (1, math.inf), (math.nan, 1)])
def test_validate_bounds_incorrect_value(bounds: tuple) -> None:
    with pytest.raises(ValueError, match=r"x"):
        validate_bounds(bounds, low=1, name="x")


@pytest.mark.parametrize("bounds", [1, ("a", "b")])
def test_validate_bounds_incorrect_type(bounds: object) -> None:
    with pytest.raises(TypeError, match=r"x"):
        validate_bounds(bounds, low=1, name="x")


##############################
#     Tests for draw_int     #
##############################


def test_draw_int_both_bounds() -> None:
    generator = torch.Generator().manual_seed(1)
    assert {draw_int(1, 3, generator) for _ in range(100)} == {1, 2, 3}


##################################
#     Tests for draw_uniform     #
##################################


def test_draw_uniform() -> None:
    generator = torch.Generator().manual_seed(1)
    assert 2.0 <= draw_uniform(2.0, 3.0, generator) < 3.0


#########################################
#     Tests for validate_int_bounds     #
#########################################


def test_validate_int_bounds() -> None:
    assert validate_int_bounds([2, 5], low=1, name="size") == (2, 5)


def test_validate_int_bounds_not_an_integer() -> None:
    with pytest.raises(TypeError, match=r"size"):
        validate_int_bounds((1.5, 2), low=1, name="size")


def test_validate_int_bounds_too_low() -> None:
    with pytest.raises(ValueError, match=r"size"):
        validate_int_bounds((0, 2), low=1, name="size")


##################################
#     Tests for make_network     #
##################################


def test_make_network_variables() -> None:
    weights, _ = make_network("f", Normal(shape=(3,)), in_size=3, hidden_size=4)
    assert list(weights) == ["f_hidden_weights", "f_hidden_bias", "f_out_weights", "f_out_bias"]


def test_make_network_output_shape() -> None:
    weights, output = make_network("f", Normal(shape=(3,)), in_size=3, hidden_size=4)
    assert Model({**weights, "y": output}).schema["y"].shape == (1,)


def test_make_network_weights_are_shared() -> None:
    weights, output = make_network("f", Normal(shape=(3,)), in_size=3, hidden_size=4)
    schema = Model({**weights, "y": output}).schema
    assert [schema[name].shared for name in weights] == [True, True, True, True]
