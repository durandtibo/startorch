from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.sequence import ColoredNoise
from startorch.sequence.colored import _make_gain

################################
#     Tests for _make_gain     #
################################


def test_make_gain_white() -> None:
    gain = _make_gain(4, 0.0)
    assert gain.allclose(torch.tensor([0.0, 1.0, 1.0, 1.0]) * math.sqrt(4 / 3))


def test_make_gain_single_step() -> None:
    assert objects_are_equal(_make_gain(1, 1.0), torch.zeros(1))


@pytest.mark.parametrize("exponent", [-100.0, 1.0, 100.0])
def test_make_gain_unit_power(exponent: float) -> None:
    assert _make_gain(64, exponent).square().mean().allclose(torch.tensor(1.0))


##################################
#     Tests for ColoredNoise     #
##################################


def test_colored_noise_repr() -> None:
    assert repr(ColoredNoise()) == "ColoredNoise(exponent=1.0)"


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0), (2, 5, 3)])
def test_colored_noise_generate_shape(size: tuple[int, ...]) -> None:
    assert ColoredNoise().generate(size).shape == size


def test_colored_noise_generate_zero_mean() -> None:
    values = ColoredNoise().generate((4, 64), rng=make_torch_generator(1))
    assert values.mean(dim=1).abs().max().item() < 1e-5


def test_colored_noise_generate_variance() -> None:
    values = ColoredNoise(exponent=1.0).generate((2000, 64), rng=make_torch_generator(1))
    assert 0.95 < values.var(correction=0).item() < 1.05


def test_colored_noise_generate_brown_is_smoother_than_white() -> None:
    values = ColoredNoise(exponent=2.0).generate((100, 64), rng=make_torch_generator(1))
    assert values.diff(dim=1).var().item() < 0.5


def test_colored_noise_incorrect_exponent() -> None:
    with pytest.raises(ValueError, match=r"exponent"):
        ColoredNoise(exponent=math.inf)


def test_colored_noise_generate_single_step_is_zero() -> None:
    assert ColoredNoise().generate((3, 1)).equal(torch.zeros(3, 1))
