from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.sequence import OrnsteinUhlenbeck

#######################################
#     Tests for OrnsteinUhlenbeck     #
#######################################


def test_ornstein_uhlenbeck_repr() -> None:
    assert str(OrnsteinUhlenbeck()).startswith("OrnsteinUhlenbeck(")


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0), (2, 5, 3)])
def test_ornstein_uhlenbeck_generate_shape(size: tuple[int, ...]) -> None:
    assert OrnsteinUhlenbeck().generate(size).shape == size


def test_ornstein_uhlenbeck_generate_without_volatility() -> None:
    values = OrnsteinUhlenbeck(mean=3.0, sigma=0.0).generate((2, 4))
    assert objects_are_equal(values, torch.full((2, 4), 3.0))


def make_stationary_values() -> torch.Tensor:
    return OrnsteinUhlenbeck(mean=1.0, theta=2.0, sigma=2.0).generate(
        (10000, 20), rng=make_torch_generator(1)
    )[:, -1]


def test_ornstein_uhlenbeck_generate_stationary_mean() -> None:
    assert 0.95 < make_stationary_values().mean().item() < 1.05


def test_ornstein_uhlenbeck_generate_stationary_std() -> None:
    assert 0.95 < make_stationary_values().std().item() < 1.05


def test_ornstein_uhlenbeck_generate_correlation() -> None:
    values = OrnsteinUhlenbeck(theta=1.0, dt=0.5).generate((10000, 2), rng=make_torch_generator(1))
    # the correlation of two steps is exp(-theta * dt) = 0.6065
    assert 0.58 < torch.corrcoef(values.T)[0, 1].item() < 0.63


@pytest.mark.parametrize(
    ("name", "value"), [("mean", math.inf), ("theta", 0.0), ("sigma", -1.0), ("dt", 0.0)]
)
def test_ornstein_uhlenbeck_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        OrnsteinUhlenbeck(**{name: value})
