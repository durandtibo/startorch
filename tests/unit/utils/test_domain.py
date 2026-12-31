from __future__ import annotations

import math

import pytest
import torch

from startorch.utils.domain import (
    INTEGER,
    NON_NEGATIVE_INTEGER,
    POSITIVE,
    POSITIVE_BOUND,
    POSITIVE_INTEGER,
    POSITIVE_PROBABILITY,
    PROBABILITY,
    REAL,
    Domain,
)

############################
#     Tests for Domain     #
############################


@pytest.mark.parametrize(
    ("domain", "values"),
    [
        (REAL, [-1.0, 0.0, 1.0]),
        (POSITIVE, [1e-6, 1.0]),
        (PROBABILITY, [0.0, 0.5, 1.0]),
        (POSITIVE_PROBABILITY, [1e-6, 1.0]),
        (INTEGER, [-2.0, 0.0, 3.0]),
        (NON_NEGATIVE_INTEGER, [0, 5]),
        (POSITIVE_INTEGER, [1, 5]),
        (POSITIVE_BOUND, [1.0, math.inf]),
        (REAL, []),
    ],
)
def test_domain_check_valid(domain: Domain, values: list[float]) -> None:
    assert domain.check(torch.tensor(values), name="x") is None


@pytest.mark.parametrize("domain", [REAL, POSITIVE, PROBABILITY, INTEGER])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_domain_check_not_finite(domain: Domain, value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `x` values have to be finite"):
        domain.check(torch.tensor([1.0, value]), name="x")


@pytest.mark.parametrize("domain", [INTEGER, POSITIVE_INTEGER])
def test_domain_check_not_integer(domain: Domain) -> None:
    with pytest.raises(ValueError, match=r"All the `x` values have to be integers"):
        domain.check(torch.tensor([1.0, 1.5]), name="x")


@pytest.mark.parametrize(
    ("domain", "value", "message"),
    [
        (POSITIVE, 0.0, r"have to be greater than 0$"),
        (POSITIVE, -1.0, r"have to be greater than 0$"),
        (POSITIVE_BOUND, math.nan, r"have to be greater than 0$"),
        (NON_NEGATIVE_INTEGER, -1.0, r"have to be greater or equal to 0$"),
        (POSITIVE_INTEGER, 0.0, r"have to be greater or equal to 1$"),
        (PROBABILITY, -0.5, r"have to be in \[0, 1\]$"),
        (PROBABILITY, 1.5, r"have to be in \[0, 1\]$"),
        (POSITIVE_PROBABILITY, 0.0, r"have to be in \(0, 1\]$"),
    ],
)
def test_domain_check_out_of_bounds(domain: Domain, value: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        domain.check(torch.tensor([1.0, value]), name="x")


def test_domain_check_integer_tensor_too_low() -> None:
    with pytest.raises(ValueError, match=r"greater or equal to 0"):
        NON_NEGATIVE_INTEGER.check(torch.tensor([-1]), name="x")


@pytest.mark.parametrize(
    ("domain", "values", "expected"),
    [
        (REAL, [1.0, -1.0], True),
        (REAL, [math.inf], False),
        (POSITIVE, [1.0], True),
        (POSITIVE, [0.0], False),
        (PROBABILITY, [0.0, 1.0], True),
        (PROBABILITY, [1.5], False),
        (NON_NEGATIVE_INTEGER, [0.0, 2.0], True),
        (NON_NEGATIVE_INTEGER, [0.5], False),
        (POSITIVE_BOUND, [math.inf], True),
        (POSITIVE_BOUND, [math.nan], False),
        (POSITIVE, [], True),
    ],
)
def test_domain_contains(domain: Domain, values: list[float], expected: bool) -> None:
    assert bool(domain.contains(torch.tensor(values))) == expected
