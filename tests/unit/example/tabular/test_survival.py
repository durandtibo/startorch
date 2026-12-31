from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.tabular import Survival

##############################
#     Tests for Survival     #
##############################


def test_survival_repr() -> None:
    assert str(Survival(seed=1)).startswith("Survival(")


@pytest.mark.parametrize("size", [(8,), (2, 3), (0,)])
def test_survival_generate_shape(size: tuple[int, ...]) -> None:
    batch = Survival(feature_size=3, seed=1).generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "feature": (*size, 3),
        "time": size,
        "event": size,
    }


def test_survival_generate_without_censoring() -> None:
    batch = Survival(censoring_scale=None, seed=1).generate((100,))
    assert objects_are_equal(batch["event"], torch.ones(100).long())


def test_survival_generate_censoring() -> None:
    batch = Survival(seed=1).generate((100,), rng=make_torch_generator(1))
    assert batch["event"].unique().tolist() == [0, 1]


def test_survival_generate_censoring_shortens_times() -> None:
    censored = Survival(censoring_scale=0.01, seed=1).generate((1000,), rng=make_torch_generator(1))
    assert censored["time"].mean().item() < 0.02


def test_survival_generate_times_are_positive() -> None:
    batch = Survival(seed=1).generate((1000,), rng=make_torch_generator(1))
    assert batch["time"].min().item() >= 0


def test_survival_generate_proportional_hazards() -> None:
    generator = Survival(feature_size=1, censoring_scale=None, seed=1)
    batch = generator.generate((10000,), rng=make_torch_generator(1))
    # with shape=1, time * exp(x * coefficient) is a standard exponential value
    coefficient = torch.randn(1, generator=make_torch_generator(1))
    hazard = batch["time"] * torch.exp(batch["feature"] @ coefficient)
    assert 0.95 < hazard.mean().item() < 1.05


@pytest.mark.parametrize(
    ("name", "value"),
    [("feature_size", 0), ("shape", 0.0), ("scale", math.inf), ("censoring_scale", -1.0)],
)
def test_survival_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Survival(**{"seed": 1, name: value})


@pytest.mark.parametrize("name", ["feature_size", "seed"])
def test_survival_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Survival(**{"seed": 1, name: 1.5})
