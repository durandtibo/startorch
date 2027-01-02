from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.core import Var
from startorch.processes.pde import (
    BurgersStep,
    HeatStep,
    WaveStep,
    _validate_grid,
    _wavenumbers,
)

# one period of a sine on a line of length 1
SINE = torch.sin(2 * math.pi * torch.arange(64) / 64)
COSINE = torch.cos(2 * math.pi * torch.arange(64) / 64)


##############################
#     Tests for HeatStep     #
##############################


def test_heat_step_sine() -> None:
    value = HeatStep(diffusivity=0.1, dt=0.5).apply(SINE)
    # the mode decays by exp(-0.1 * (2 * pi) ** 2 * 0.5)
    assert objects_are_allclose(value, 0.13891113 * SINE, atol=1e-5)


def test_heat_step_infer() -> None:
    assert HeatStep(diffusivity=1.0, dt=1.0).infer(Var("float", (8,))) == Var("float", (8,))


def test_heat_step_incorrect_diffusivity() -> None:
    with pytest.raises(ValueError, match=r"diffusivity"):
        HeatStep(diffusivity=-1.0, dt=1.0)


##############################
#     Tests for WaveStep     #
##############################


def test_wave_step_standing_wave() -> None:
    # a quarter of a period
    state = WaveStep(speed=1.0, dt=0.25).apply(torch.stack([SINE, torch.zeros(64)]))
    assert objects_are_allclose(
        state, torch.stack([torch.zeros(64), -2 * math.pi * SINE]), atol=1e-4
    )


def test_wave_step_constant_velocity() -> None:
    state = WaveStep(speed=1.0, dt=0.5).apply(torch.stack([torch.zeros(4), torch.ones(4)]))
    assert objects_are_allclose(state, torch.stack([torch.full((4,), 0.5), torch.ones(4)]))


def test_wave_step_infer() -> None:
    var = Var("float", (2, 8))
    assert WaveStep(speed=1.0, dt=1.0).infer(var) == var


def test_wave_step_infer_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"shape \(..., 2, size\)"):
        WaveStep(speed=1.0, dt=1.0).infer(Var("float", (3, 8)))


def test_wave_step_incorrect_speed() -> None:
    with pytest.raises(ValueError, match=r"speed"):
        WaveStep(speed=-1.0, dt=1.0)


#################################
#     Tests for BurgersStep     #
#################################


def test_burgers_step_keeps_the_mean() -> None:
    value = BurgersStep(viscosity=0.01, dt=0.001).apply(1.0 + SINE)
    assert value.mean().item() == pytest.approx(1.0, abs=1e-6)


def test_burgers_step_derivative() -> None:
    derivative = BurgersStep(viscosity=0.0, dt=0.1).derivative(SINE)
    # -u * du/dx
    assert objects_are_allclose(derivative, -2 * math.pi * SINE * COSINE, atol=0.03)


def test_burgers_step_incorrect_viscosity() -> None:
    with pytest.raises(ValueError, match=r"viscosity"):
        BurgersStep(viscosity=-1.0, dt=1.0)


####################################
#     Tests for _validate_grid     #
####################################


@pytest.mark.parametrize(("dt", "length", "match"), [(0.0, 1.0, r"dt"), (1.0, 0.0, r"length")])
def test_validate_grid_incorrect(dt: float, length: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _validate_grid(dt, length)


##################################
#     Tests for _wavenumbers     #
##################################


def test_wavenumbers() -> None:
    assert objects_are_allclose(
        _wavenumbers(4, 2.0, torch.device("cpu")), torch.tensor([0.0, math.pi, 2 * math.pi])
    )
