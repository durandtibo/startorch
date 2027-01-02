from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Model
from startorch.processes import SDE, prev

#########################
#     Tests for SDE     #
#########################


def test_sde_repr() -> None:
    assert repr(SDE()) == "SDE(drift=0.0, diffusion=1.0, init=0.0, dt=0.01, shape=(), warmup=0)"


def test_sde_deterministic_values() -> None:
    values = SDE(drift=2.0, diffusion=0.0, init=1.0, dt=0.5).sample(1, sizes={"time": 3})
    assert objects_are_equal(values, torch.tensor([[2.0, 3.0, 4.0]]))


def test_sde_drift_reads_previous_value() -> None:
    values = SDE(drift=prev("x"), diffusion=0.0, init=1.0, dt=1.0).sample(1, sizes={"time": 3})
    assert objects_are_equal(values, torch.tensor([[2.0, 4.0, 8.0]]))


def test_sde_brownian_variance() -> None:
    values = SDE(dt=0.1).sample(20000, sizes={"time": 20}, rng=1)
    assert values[:, -1].var().item() == pytest.approx(2.0, abs=0.1)


def test_sde_ornstein_uhlenbeck_stationary_std() -> None:
    process = SDE(drift=-prev("x"), diffusion=1.0, dt=0.01, warmup=1000)
    values = process.sample(5000, sizes={"time": 1}, rng=1)
    assert values.std().item() == pytest.approx(math.sqrt(0.5), abs=0.03)


def test_sde_shape() -> None:
    assert SDE(shape=(3,)).sample(2, sizes={"time": 5}, rng=1).shape == (2, 5, 3)


def test_sde_reads_model_variable() -> None:
    model = Model({"mu": 3.0, "x": SDE(drift="mu", diffusion=0.0, dt=1.0)})
    assert objects_are_equal(model.sample(1, sizes={"time": 2})["x"], torch.tensor([[3.0, 6.0]]))


def test_sde_is_causal() -> None:
    long = SDE().sample(3, sizes={"time": 10}, rng=1)
    assert objects_are_allclose(SDE().sample(3, sizes={"time": 4}, rng=1), long[:, :4])


def test_sde_diverges() -> None:
    with pytest.raises(ValueError, match=r"diverges"):
        SDE(drift=prev("x") ** 3, init=10.0, dt=1.0).sample(1, sizes={"time": 10})


def test_sde_configuration() -> None:
    process = SDE(drift=-prev("x"), diffusion=0.5, init=1.0, dt=0.1)
    resolved = SDE.resolve(process.to_config())
    assert objects_are_allclose(
        resolved.sample(3, sizes={"time": 5}, rng=1), process.sample(3, sizes={"time": 5}, rng=1)
    )


@pytest.mark.parametrize("dt", [0.0, -1.0, math.inf])
def test_sde_incorrect_dt(dt: float) -> None:
    with pytest.raises(ValueError, match=r"dt"):
        SDE(dt=dt)
