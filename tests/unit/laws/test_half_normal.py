from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import HalfNormal

################################
#     Tests for HalfNormal     #
################################


def test_half_normal_mean() -> None:
    values = HalfNormal(std=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(1.5957691, abs=0.05)


def test_half_normal_log_prob() -> None:
    value = HalfNormal().log_prob(torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-0.2257913)


def test_half_normal_log_prob_negative() -> None:
    value = HalfNormal().log_prob(torch.tensor(-1.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-math.inf)


def test_half_normal_incorrect_std() -> None:
    with pytest.raises(ValueError, match=r"`std`"):
        HalfNormal(std=0.0)


def test_half_normal_truncation() -> None:
    truncation = HalfNormal().truncation(torch.tensor(2.0))
    assert truncation.forward(torch.tensor(4.0)).item() == pytest.approx(2.0)


def test_half_normal_truncation_inverse() -> None:
    truncation = HalfNormal().truncation(torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(2.0)).item() == pytest.approx(4.0)
