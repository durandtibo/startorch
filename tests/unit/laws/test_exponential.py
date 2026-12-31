from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Exponential, Laplace, Pareto, Weibull

#################################
#     Tests for Exponential     #
#################################


def test_exponential_mean() -> None:
    values = Exponential(rate=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(0.5, abs=0.02)


def test_exponential_log_prob() -> None:
    value = Exponential().log_prob(torch.tensor(1.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(-1.3068528)


def test_exponential_log_prob_negative() -> None:
    value = Exponential().log_prob(torch.tensor(-1.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(-math.inf)


def test_exponential_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"`rate`"):
        Exponential(rate=0.0)


def test_exponential_truncation() -> None:
    truncation = Exponential().truncation(torch.tensor(2.0))
    assert truncation.forward(torch.tensor(1.0)).item() == pytest.approx(2.0)


def test_exponential_truncation_inverse() -> None:
    truncation = Exponential().truncation(torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(2.0)).item() == pytest.approx(1.0)


#############################
#     Tests for Laplace     #
#############################


def test_laplace_mean() -> None:
    values = Laplace(loc=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(2.0, abs=0.05)


def test_laplace_log_prob() -> None:
    value = Laplace().log_prob(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-0.6931472)


def test_laplace_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        Laplace(scale=0.0)


def test_laplace_truncation() -> None:
    truncation = Laplace().truncation(torch.tensor(1.0), torch.tensor(2.0))
    assert truncation.forward(torch.tensor(5.0)).item() == pytest.approx(2.0)


def test_laplace_truncation_inverse() -> None:
    truncation = Laplace().truncation(torch.tensor(1.0), torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(2.0)).item() == pytest.approx(5.0)


############################
#     Tests for Pareto     #
############################


def test_pareto_mean() -> None:
    values = Pareto(concentration=4.0, scale=3.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(4.0, abs=0.05)


def test_pareto_log_prob() -> None:
    value = Pareto().log_prob(torch.tensor(2.0), torch.tensor(1.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-1.3862944)


def test_pareto_log_prob_below_scale() -> None:
    value = Pareto().log_prob(torch.tensor(0.5), torch.tensor(1.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-math.inf)


def test_pareto_incorrect_concentration() -> None:
    with pytest.raises(ValueError, match=r"`concentration`"):
        Pareto(concentration=0.0)


def test_pareto_truncation() -> None:
    truncation = Pareto().truncation(torch.tensor(2.0), torch.tensor(1.0))
    assert truncation.forward(torch.tensor(2.718281828459045)).item() == pytest.approx(2.0)


def test_pareto_truncation_inverse() -> None:
    truncation = Pareto().truncation(torch.tensor(2.0), torch.tensor(1.0))
    assert truncation.inverse(torch.tensor(2.0)).item() == pytest.approx(2.718281828459045)


#############################
#     Tests for Weibull     #
#############################


def test_weibull_mean() -> None:
    values = Weibull(concentration=1.0, scale=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(2.0, abs=0.05)


def test_weibull_log_prob() -> None:
    value = Weibull().log_prob(torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-1.0)


def test_weibull_log_prob_negative() -> None:
    value = Weibull().log_prob(torch.tensor(-1.0), torch.tensor(1.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-math.inf)


def test_weibull_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        Weibull(scale=0.0)


def test_weibull_truncation() -> None:
    truncation = Weibull().truncation(torch.tensor(2.0), torch.tensor(1.0))
    assert truncation.forward(torch.tensor(3.0)).item() == pytest.approx(9.0)


def test_weibull_truncation_inverse() -> None:
    truncation = Weibull().truncation(torch.tensor(2.0), torch.tensor(1.0))
    assert truncation.inverse(torch.tensor(9.0)).item() == pytest.approx(3.0)
