from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.timeseries import Lorenz

############################
#     Tests for Lorenz     #
############################


def test_lorenz_repr() -> None:
    assert str(Lorenz()).startswith("Lorenz(")


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0)])
def test_lorenz_generate_shape(size: tuple[int, int]) -> None:
    assert Lorenz(warmup=2).generate(size)["value"].shape == (*size, 3)


def test_lorenz_derivative() -> None:
    derivative = Lorenz(sigma=2.0, rho=5.0, beta=3.0)._derivative(torch.tensor([[1.0, 2.0, 4.0]]))
    assert objects_are_equal(derivative, torch.tensor([[2.0, -1.0, -10.0]]))


def test_lorenz_step_fixed_point() -> None:
    assert objects_are_equal(Lorenz()._step(torch.zeros(1, 3)), torch.zeros(1, 3))


def test_lorenz_generate_warmup() -> None:
    long = Lorenz(warmup=0).generate((2, 5), rng=make_torch_generator(1))["value"]
    values = Lorenz(warmup=3).generate((2, 2), rng=make_torch_generator(1))["value"]
    assert objects_are_equal(values, long[:, 3:])


def test_lorenz_generate_bounded() -> None:
    values = Lorenz().generate((4, 500), rng=make_torch_generator(1))["value"]
    assert values.abs().max().item() < 60


@pytest.mark.parametrize(("size", "match"), [((4,), "at least 2"), ((2, 4, 1), "at most 2")])
def test_lorenz_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Lorenz().generate(size)


@pytest.mark.parametrize(("name", "value"), [("sigma", math.inf), ("dt", 0.0), ("warmup", -1)])
def test_lorenz_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Lorenz(**{name: value})
