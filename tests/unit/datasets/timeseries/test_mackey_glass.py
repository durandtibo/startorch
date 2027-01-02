from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.timeseries import mackey_glass

#################################
#     Tests for mackey_glass     #
#################################


def test_mackey_glass_follows_the_equation() -> None:
    values = mackey_glass(tau=3.0, warmup=0).sample(2, sizes={"time": 10}, rng=1)["value"].double()
    delayed = values[:, :-3]
    current = values[:, 2:-1]
    expected = current + 0.2 * delayed / (1.0 + delayed**10) - 0.1 * current
    assert torch.allclose(values[:, 3:], expected)


def test_mackey_glass_delay_in_steps() -> None:
    assert objects_are_equal(
        mackey_glass(tau=2.0, dt=0.5).sample(1, sizes={"time": 5}, rng=1),
        mackey_glass(tau=2.1, dt=0.5).sample(1, sizes={"time": 5}, rng=1),
    )


def test_mackey_glass_bounded() -> None:
    values = mackey_glass().sample(4, sizes={"time": 500}, rng=1)["value"]
    assert bool(((values > 0.0) & (values < 2.0)).all())


def test_mackey_glass_series_differ() -> None:
    values = mackey_glass().sample(2, sizes={"time": 10}, rng=1)["value"]
    assert not torch.equal(values[0], values[1])


def test_mackey_glass_noise() -> None:
    clean = mackey_glass(warmup=10).sample(2000, sizes={"time": 2}, rng=1)["value"]
    noisy = mackey_glass(warmup=10, noise_std=0.5).sample(2000, sizes={"time": 2}, rng=1)["value"]
    assert (noisy - clean).std().item() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("name", ["beta", "gamma", "exponent", "tau", "dt"])
def test_mackey_glass_incorrect_parameter(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        mackey_glass(**{name: 0.0})


def test_mackey_glass_tau_lower_than_dt() -> None:
    with pytest.raises(ValueError, match=r"tau"):
        mackey_glass(tau=0.5, dt=1.0)


@pytest.mark.parametrize(("name", "value"), [("warmup", -1), ("noise_std", -1.0)])
def test_mackey_glass_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        mackey_glass(**{name: value})
