from __future__ import annotations

import pytest
import torch

from startorch.laws import Logistic

##############################
#     Tests for Logistic     #
##############################


def test_logistic_mean() -> None:
    values = Logistic(loc=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(2.0, abs=0.05)


def test_logistic_log_prob() -> None:
    # the density at the location is 1 / (4 * scale)
    value = Logistic().log_prob(torch.tensor(1.0), torch.tensor(1.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(-2.0794415416798357)


def test_logistic_noise_is_finite() -> None:
    assert torch.isfinite(Logistic().sample(10000, rng=1)).all()


def test_logistic_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        Logistic(scale=0.0)
