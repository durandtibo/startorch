from __future__ import annotations

from fractions import Fraction

import pytest

from startorch.utils.number import to_python_number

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
