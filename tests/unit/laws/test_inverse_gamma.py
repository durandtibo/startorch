from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import InverseGamma

##################################
#     Tests for InverseGamma     #
##################################


def test_inverse_gamma_repr() -> None:
    assert repr(InverseGamma()) == (
        "InverseGamma(concentration=1.0, rate=1.0, shape=None, time=False)"
    )


def test_inverse_gamma_mean() -> None:
    values = InverseGamma(concentration=5.0, rate=2.0).sample(20000, rng=1)
    # rate / (concentration - 1)
    assert values.mean().item() == pytest.approx(0.5, abs=0.02)


def test_inverse_gamma_log_prob() -> None:
    value = InverseGamma().log_prob(torch.tensor(2.0), torch.tensor(3.0), torch.tensor(1.0))
    # -log(2) - 4 log(2) - 1 / 2
    assert value.item() == pytest.approx(-3.9657359)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_inverse_gamma_log_prob_outside(value: float) -> None:
    output = InverseGamma().log_prob(torch.tensor(value), torch.tensor(3.0), torch.tensor(1.0))
    assert output.item() == pytest.approx(-math.inf)


@pytest.mark.parametrize("name", ["concentration", "rate"])
def test_inverse_gamma_incorrect_parameter(name: str) -> None:
    with pytest.raises(ValueError, match=rf"`{name}`"):
        InverseGamma(**{name: 0.0})
