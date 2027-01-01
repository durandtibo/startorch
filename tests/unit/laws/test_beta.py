from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Beta

##########################
#     Tests for Beta     #
##########################


def test_beta_mean() -> None:
    values = Beta(alpha=1.0, beta=3.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(0.25, abs=0.02)


def test_beta_log_prob() -> None:
    value = Beta().log_prob(torch.tensor(0.5), torch.tensor(2.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(0.4054651)


def test_beta_log_prob_outside() -> None:
    value = Beta().log_prob(torch.tensor(2.0), torch.tensor(2.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(-math.inf)


def test_beta_incorrect_alpha() -> None:
    with pytest.raises(ValueError, match=r"`alpha`"):
        Beta(alpha=0.0)
