from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import LogNormal

###############################
#     Tests for LogNormal     #
###############################


def test_log_normal_mean() -> None:
    values = LogNormal(std=0.5).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(1.1331485, abs=0.05)


def test_log_normal_log_prob() -> None:
    value = LogNormal().log_prob(torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-0.9189385)


def test_log_normal_log_prob_negative() -> None:
    value = LogNormal().log_prob(torch.tensor(-1.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-math.inf)


def test_log_normal_incorrect_std() -> None:
    with pytest.raises(ValueError, match=r"`std`"):
        LogNormal(std=-1.0)


def test_log_normal_truncation() -> None:
    truncation = LogNormal().truncation(torch.tensor(0.0), torch.tensor(2.0))
    assert truncation.forward(torch.tensor(7.389056)).item() == pytest.approx(1.0)


def test_log_normal_truncation_inverse() -> None:
    truncation = LogNormal().truncation(torch.tensor(0.0), torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(1.0)).item() == pytest.approx(7.389056)
