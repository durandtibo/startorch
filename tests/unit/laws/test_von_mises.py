from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import VonMises

##############################
#     Tests for VonMises     #
##############################


def test_von_mises_repr() -> None:
    assert repr(VonMises()) == "VonMises(loc=0.0, concentration=1.0, shape=None, time=False)"


def test_von_mises_range() -> None:
    values = VonMises(loc=3.0, concentration=0.5).sample(1000, rng=1)
    assert bool(((values >= -math.pi) & (values <= math.pi)).all())


@pytest.mark.parametrize(
    ("concentration", "resultant"),
    # I1(k) / I0(k)
    [(0.0, 0.0), (1e-6, 0.0), (1.0, 0.446390), (10.0, 0.948600), (1000.0, 0.999500)],
)
def test_von_mises_mean_resultant(concentration: float, resultant: float) -> None:
    values = VonMises(loc=1.0, concentration=concentration).sample(20000, rng=1)
    assert torch.cos(values - 1.0).mean().item() == pytest.approx(resultant, abs=0.02)


def test_von_mises_mean_direction() -> None:
    values = VonMises(loc=-2.0, concentration=3.0).sample(20000, rng=1)
    mean = torch.atan2(values.sin().mean(), values.cos().mean())
    assert mean.item() == pytest.approx(-2.0, abs=0.02)


def test_von_mises_empty() -> None:
    assert VonMises().sample(0, rng=1).shape == (0,)


def test_von_mises_log_prob() -> None:
    value = torch.tensor([0.0, 1.0, 4.0])
    loc, concentration = torch.tensor(0.5), torch.tensor(2.0)
    expected = torch.distributions.VonMises(loc, concentration).log_prob(value)
    assert torch.allclose(VonMises().log_prob(value, loc, concentration), expected)


def test_von_mises_log_prob_large_concentration() -> None:
    value = VonMises().log_prob(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1000.0))
    assert value.item() == pytest.approx(2.5348, abs=1e-3)


def test_von_mises_incorrect_concentration() -> None:
    with pytest.raises(ValueError, match=r"`concentration`"):
        VonMises(concentration=-1.0)
