from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Pareto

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
