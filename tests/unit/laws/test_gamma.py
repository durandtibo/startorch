from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Gamma

###########################
#     Tests for Gamma     #
###########################


def test_gamma_mean() -> None:
    values = Gamma(concentration=4.0, rate=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(2.0, abs=0.05)


def test_gamma_log_prob() -> None:
    value = Gamma().log_prob(torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-1.0)


def test_gamma_log_prob_negative() -> None:
    value = Gamma().log_prob(torch.tensor(-1.0), torch.tensor(2.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-math.inf)


def test_gamma_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"`rate`"):
        Gamma(rate=0.0)
