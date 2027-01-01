from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Exponential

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
