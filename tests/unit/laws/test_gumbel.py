from __future__ import annotations

import pytest
import torch

from startorch.laws import Gumbel

############################
#     Tests for Gumbel     #
############################


def test_gumbel_mean() -> None:
    # the mean is the Euler-Mascheroni constant
    values = Gumbel().sample(50000, rng=1)
    assert values.double().mean().item() == pytest.approx(0.5772156649, abs=0.03)


def test_gumbel_log_prob() -> None:
    value = Gumbel().log_prob(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-1.0)


def test_gumbel_noise_is_finite() -> None:
    assert torch.isfinite(Gumbel().sample(10000, rng=1)).all()


def test_gumbel_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        Gumbel(scale=0.0)
