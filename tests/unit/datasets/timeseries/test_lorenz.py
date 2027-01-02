from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.timeseries import lorenz
from startorch.datasets.timeseries.lorenz import LorenzStep

################################
#     Tests for LorenzStep     #
################################


def test_lorenz_step_derivative() -> None:
    step = LorenzStep(sigma=2.0, rho=1.0, beta=3.0, dt=0.01)
    derivative = step.derivative(torch.tensor([[1.0, 2.0, 4.0]]))
    assert objects_are_equal(derivative, torch.tensor([[2.0, -5.0, -10.0]]))


def test_lorenz_step_fixed_point() -> None:
    step = LorenzStep(sigma=10.0, rho=28.0, beta=2.0, dt=0.01)
    assert objects_are_equal(step.apply(torch.zeros(1, 3)), torch.zeros(1, 3))


############################
#     Tests for lorenz     #
############################


def test_lorenz_repr() -> None:
    assert repr(lorenz(beta=2.0)) == "lorenz(beta=2.0)"


@pytest.mark.parametrize("size", [(4, 1), (4, 5), (0, 3), (2, 0)])
def test_lorenz_sample_shape(size: tuple[int, int]) -> None:
    batch = lorenz(warmup=2).sample(size[0], sizes={"time": size[1]}, rng=1)
    assert batch["value"].shape == (*size, 3)


def test_lorenz_sample_warmup() -> None:
    values = lorenz(warmup=3).sample(2, sizes={"time": 4}, rng=1)["value"]
    long = lorenz(warmup=0).sample(2, sizes={"time": 7}, rng=1)["value"]
    assert objects_are_equal(values, long[:, 3:])


def test_lorenz_sample_bounded() -> None:
    assert lorenz(warmup=10).sample(4, sizes={"time": 200}, rng=1)["value"].abs().max().item() < 60


def test_lorenz_sample_diverges() -> None:
    with pytest.raises(ValueError, match=r"diverges"):
        lorenz(dt=1.0, warmup=10).sample(2, sizes={"time": 5}, rng=1)


@pytest.mark.parametrize(("name", "value"), [("sigma", float("nan")), ("dt", 0.0), ("warmup", -1)])
def test_lorenz_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        lorenz(**{name: value})


def test_lorenz_step_gradient() -> None:
    state = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64, requires_grad=True)
    step = LorenzStep(sigma=10.0, rho=28.0, beta=8.0 / 3.0, dt=0.01)
    assert torch.autograd.gradcheck(step.apply, (state,))
