from __future__ import annotations

import math
from fractions import Fraction

import pytest

from startorch.utils.number import make_float, to_python_number

######################################
#     Tests for to_python_number     #
######################################


@pytest.mark.parametrize("value", [-2, 0, 3, True])
def test_to_python_number_integer(value: int) -> None:
    assert type(to_python_number(value)) is int


@pytest.mark.parametrize("value", [-2.5, 0.0, Fraction(1, 2)])
def test_to_python_number_float(value: float) -> None:
    assert type(to_python_number(value)) is float


def test_to_python_number_value() -> None:
    assert to_python_number(Fraction(1, 4)) == 0.25


################################
#     Tests for make_float     #
################################


@pytest.mark.parametrize(("name", "value"), [("inf", math.inf), ("-inf", -math.inf), ("1.5", 1.5)])
def test_make_float(name: str, value: float) -> None:
    assert make_float(name) == value


def test_make_float_nan() -> None:
    assert math.isnan(make_float("nan"))


def test_make_float_incorrect() -> None:
    with pytest.raises(ValueError, match=r"could not convert string to float"):
        make_float("abc")
