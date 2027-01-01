from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Binomial

##############################
#     Tests for Binomial     #
##############################


def test_binomial_mean() -> None:
    values = Binomial(num_trials=10, prob=0.3).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(3.0, abs=0.05)


def test_binomial_log_prob() -> None:
    value = Binomial().log_prob(torch.tensor(1.0), torch.tensor(2.0), torch.tensor(0.5))
    assert value.item() == pytest.approx(-0.6931472)


def test_binomial_log_prob_outside() -> None:
    value = Binomial().log_prob(torch.tensor(3.0), torch.tensor(2.0), torch.tensor(0.5))
    assert value.item() == pytest.approx(-math.inf)


def test_binomial_incorrect_num_trials() -> None:
    with pytest.raises(ValueError, match=r"have to be integers"):
        Binomial(num_trials=1.5)
