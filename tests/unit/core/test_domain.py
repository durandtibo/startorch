from __future__ import annotations

import math

import pytest

from startorch.core import Full, resolve
from startorch.tensor import Uniform
from startorch.utils.domain import POSITIVE, REAL

#############################
#     Tests for resolve     #
#############################


def test_resolve_number() -> None:
    assert repr(resolve(2.0, "std", POSITIVE)) == "Full(value=2.0, dtype=None)"


def test_resolve_generator() -> None:
    generator = Uniform()
    assert resolve(generator, "std", POSITIVE) is generator


def test_resolve_non_constant_is_not_checked() -> None:
    assert isinstance(resolve(Uniform(-2.0, -1.0), "std", POSITIVE), Uniform)


@pytest.mark.parametrize("value", [-1.0, 0.0])
def test_resolve_out_of_domain(value: float) -> None:
    with pytest.raises(ValueError, match=r"`std` values have to be greater than 0"):
        resolve(value, "std", POSITIVE)


def test_resolve_full_not_finite() -> None:
    with pytest.raises(ValueError, match=r"`mean` values have to be finite"):
        resolve(Full(math.nan), "mean", REAL)


def test_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"not a Generator instance"):
        resolve("a", "std", REAL)
