from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.datasets.timeseries import double_pendulum
from startorch.datasets.timeseries.pendulum import DoublePendulumStep

########################################
#     Tests for DoublePendulumStep     #
########################################


def make_step() -> DoublePendulumStep:
    return DoublePendulumStep(mass1=1.0, mass2=1.0, length1=1.0, length2=1.0, gravity=10.0, dt=0.01)


def test_double_pendulum_step_derivative_horizontal() -> None:
    # both pendulums are horizontal and at rest: the first falls with g, the second not yet
    state = torch.tensor([math.pi / 2, math.pi / 2, 0.0, 0.0])
    assert objects_are_allclose(
        make_step().derivative(state), torch.tensor([0.0, 0.0, -10.0, 0.0]), atol=1e-5
    )


def test_double_pendulum_step_derivative_velocities() -> None:
    derivative = make_step().derivative(torch.tensor([0.0, 0.0, 1.0, 2.0]))
    assert objects_are_allclose(derivative[:2], torch.tensor([1.0, 2.0]))


####################################
#     Tests for double_pendulum     #
####################################


def test_double_pendulum_energy_is_constant() -> None:
    values = double_pendulum(dt=0.002).sample(4, sizes={"time": 500}, rng=1)["value"].double()
    angle1, angle2, velocity1, velocity2 = values.unbind(dim=-1)
    kinetic = (
        velocity1.square()
        + 0.5 * velocity2.square()
        + velocity1 * velocity2 * torch.cos(angle1 - angle2)
    )
    potential = -9.81 * (2.0 * angle1.cos() + angle2.cos())
    energy = kinetic + potential
    assert torch.allclose(energy, energy[:, :1].expand_as(energy), atol=1e-2)


def test_double_pendulum_starts_at_rest() -> None:
    values = double_pendulum(max_angle=0.0).sample(1, sizes={"time": 2}, rng=1)["value"]
    assert objects_are_allclose(values, torch.zeros(1, 2, 4))


def test_double_pendulum_noise() -> None:
    clean = double_pendulum().sample(2000, sizes={"time": 1}, rng=1)["value"]
    noisy = double_pendulum(noise_std=0.5).sample(2000, sizes={"time": 1}, rng=1)["value"]
    assert (noisy - clean).std().item() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("name", ["mass1", "mass2", "length1", "length2", "gravity", "dt"])
def test_double_pendulum_incorrect_parameter(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        double_pendulum(**{name: 0.0})


@pytest.mark.parametrize("max_angle", [-1.0, 4.0])
def test_double_pendulum_incorrect_max_angle(max_angle: float) -> None:
    with pytest.raises(ValueError, match=r"max_angle"):
        double_pendulum(max_angle=max_angle)


def test_double_pendulum_step_gradient() -> None:
    state = torch.tensor([[0.5, 1.0, -0.5, 0.3]], dtype=torch.float64, requires_grad=True)
    step = DoublePendulumStep(mass1=1.0, mass2=2.0, length1=1.0, length2=0.5, gravity=9.81, dt=0.01)
    assert torch.autograd.gradcheck(step.apply, (state,))
