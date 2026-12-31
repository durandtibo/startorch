from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Binomial, NegativeBinomial, Poisson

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
