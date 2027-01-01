from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import NegativeBinomial

######################################
#     Tests for NegativeBinomial     #
######################################


def test_negative_binomial_mean() -> None:
    values = NegativeBinomial(num_successes=4.0, prob=0.8).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(1.0, abs=0.05)


def test_negative_binomial_log_prob() -> None:
    value = NegativeBinomial().log_prob(torch.tensor(0.0), torch.tensor(2.0), torch.tensor(0.5))
    assert value.item() == pytest.approx(-1.3862944)


def test_negative_binomial_log_prob_negative() -> None:
    value = NegativeBinomial().log_prob(torch.tensor(-1.0), torch.tensor(2.0), torch.tensor(0.5))
    assert value.item() == pytest.approx(-math.inf)


def test_negative_binomial_incorrect_prob() -> None:
    with pytest.raises(ValueError, match=r"`prob`"):
        NegativeBinomial(prob=0.0)


def test_negative_binomial_infinite_rate() -> None:
    with pytest.raises(ValueError, match=r"`rate`"):
        NegativeBinomial(num_successes=1e38, prob=1e-30).sample(1)
