from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Weibull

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
