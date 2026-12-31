from __future__ import annotations

import math

import pytest
import torch

from startorch.priors.utils import draw_int, draw_uniform, validate_bounds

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
