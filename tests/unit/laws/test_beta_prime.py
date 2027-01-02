from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import BetaPrime

###############################
#     Tests for BetaPrime     #
###############################


def test_beta_prime_mean() -> None:
    values = BetaPrime(alpha=2.0, beta=5.0, scale=2.0).sample(20000, rng=1)
    # scale * alpha / (beta - 1)
    assert values.double().mean().item() == pytest.approx(1.0, abs=0.05)


def test_beta_prime_log_prob() -> None:
    value = BetaPrime().log_prob(
        torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0)
    )
    # log(1 / 4)
    assert value.item() == pytest.approx(-1.3862943611198906)


def test_beta_prime_log_prob_negative() -> None:
    value = BetaPrime().log_prob(
        torch.tensor(-1.0), torch.tensor(2.0), torch.tensor(1.0), torch.tensor(1.0)
    )
    assert value.item() == -math.inf


def test_beta_prime_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        BetaPrime(scale=0.0)
