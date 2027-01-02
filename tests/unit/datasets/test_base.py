from __future__ import annotations

import pytest

from startorch.core.expr import Ref
from startorch.datasets.base import add_noise
from startorch.laws import Normal

###############################
#     Tests for add_noise     #
###############################


def test_add_noise_without_noise() -> None:
    value = Ref("x")
    assert add_noise(value, 0.0) is value


def test_add_noise_std() -> None:
    model = add_noise(Normal(std=1e-6, shape=(2,)), 3.0, (2,))
    assert model.sample(20000, rng=1).std().item() == pytest.approx(3.0, abs=0.05)
