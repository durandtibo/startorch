from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.datasets.timeseries import lotka_volterra, sir
from startorch.datasets.timeseries.population import LotkaVolterraStep, SIRStep

#######################################
#     Tests for LotkaVolterraStep     #
#######################################


def test_lotka_volterra_step_derivative() -> None:
    step = LotkaVolterraStep(alpha=1.0, beta=2.0, delta=3.0, gamma=4.0, dt=0.1)
    # (x (1 - 2 y), y (3 x - 4))
    assert objects_are_allclose(
        step.derivative(torch.tensor([2.0, 3.0])), torch.tensor([-10.0, 6.0])
    )


#############################
#     Tests for SIRStep     #
#############################


def test_sir_step_derivative() -> None:
    step = SIRStep(beta=0.5, gamma=0.2, dt=0.1)
    assert objects_are_allclose(
        step.derivative(torch.tensor([0.8, 0.2, 0.0])), torch.tensor([-0.08, 0.04, 0.04])
    )


###################################
#     Tests for lotka_volterra     #
###################################


def test_lotka_volterra_invariant() -> None:
    values = lotka_volterra(dt=0.01).sample(4, sizes={"time": 500}, rng=1)["value"].double()
    prey, predator = values.unbind(dim=-1)
    # delta x - gamma log x + beta y - alpha log y is constant along a trajectory
    invariant = 0.1 * prey - 0.4 * prey.log() + 0.4 * predator - 1.1 * predator.log()
    assert torch.allclose(invariant, invariant[:, :1].expand_as(invariant), atol=1e-4)


def test_lotka_volterra_start() -> None:
    values = lotka_volterra(dt=1e-6).sample(1000, sizes={"time": 1}, rng=1)["value"]
    assert bool(((values[:, 0, 0] > 4.9) & (values[:, 0, 0] < 15.1)).all())


def test_lotka_volterra_noise() -> None:
    clean = lotka_volterra().sample(2000, sizes={"time": 1}, rng=1)["value"]
    noisy = lotka_volterra(noise_std=0.5).sample(2000, sizes={"time": 1}, rng=1)["value"]
    assert (noisy - clean).std().item() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("name", ["alpha", "beta", "delta", "gamma", "prey", "predator", "dt"])
def test_lotka_volterra_incorrect_parameter(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        lotka_volterra(**{name: 0.0})


def test_lotka_volterra_incorrect_noise_std() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        lotka_volterra(noise_std=-1.0)


#########################
#     Tests for sir     #
#########################


def test_sir_population_is_constant() -> None:
    values = sir().sample(4, sizes={"time": 100}, rng=1)["value"]
    assert torch.allclose(values.sum(dim=-1), torch.ones(4, 100))


def test_sir_recovered_increase() -> None:
    values = sir().sample(4, sizes={"time": 100}, rng=1)["value"]
    assert bool((values[:, 1:, 2] >= values[:, :-1, 2]).all())


def test_sir_without_infected() -> None:
    values = sir(min_infected=0.0, max_infected=0.0).sample(1, sizes={"time": 2}, rng=1)["value"]
    assert objects_are_allclose(values, torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]))


@pytest.mark.parametrize("name", ["beta", "gamma", "dt"])
def test_sir_incorrect_rate(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        sir(**{name: 0.0})


@pytest.mark.parametrize(("name", "value"), [("min_infected", -0.1), ("max_infected", 1.1)])
def test_sir_incorrect_infected(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        sir(**{name: value})


def test_sir_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"max_infected"):
        sir(min_infected=0.5, max_infected=0.1)
