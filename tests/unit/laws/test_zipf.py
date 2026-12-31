from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Zipf

##########################
#     Tests for Zipf     #
##########################


def test_zipf_repr() -> None:
    assert repr(Zipf()) == "Zipf(exponent=2.0, shape=None, time=False)"


@pytest.mark.parametrize(
    ("exponent", "value", "probability"),
    # value ** -exponent / zeta(exponent)
    [(2.0, 1, 0.607927), (2.0, 2, 0.151982), (3.5, 1, 0.887520)],
)
def test_zipf_frequency(exponent: float, value: int, probability: float) -> None:
    values = Zipf(exponent).sample(20000, rng=1)
    assert (values == value).float().mean().item() == pytest.approx(probability, abs=0.015)


def test_zipf_close_to_one() -> None:
    assert bool((Zipf(1.01).sample(1000, rng=1) >= 1).all())


def test_zipf_empty() -> None:
    assert Zipf().sample(0, rng=1).shape == (0,)


@pytest.mark.parametrize(
    ("value", "expected"),
    # -2 log(value) - log(pi ** 2 / 6)
    [(1, -0.4977003), (2, -1.8839946), (0, -math.inf)],
)
def test_zipf_log_prob(value: int, expected: float) -> None:
    output = Zipf().log_prob(torch.tensor(value), torch.tensor(2.0))
    assert output.item() == pytest.approx(expected)


@pytest.mark.parametrize("exponent", [1.0, 0.5])
def test_zipf_incorrect_exponent(exponent: float) -> None:
    with pytest.raises(ValueError, match=r"`exponent` values have to be greater than 1"):
        Zipf(exponent)
