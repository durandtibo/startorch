from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Poisson

#############################
#     Tests for Poisson     #
#############################


def test_poisson_mean() -> None:
    values = Poisson(rate=3.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(3.0, abs=0.05)


def test_poisson_log_prob() -> None:
    value = Poisson().log_prob(torch.tensor(0.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(-2.0)


def test_poisson_log_prob_negative() -> None:
    value = Poisson().log_prob(torch.tensor(-1.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(-math.inf)


def test_poisson_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"`rate`"):
        Poisson(rate=0.0)
