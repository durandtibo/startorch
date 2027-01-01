from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.timeseries import RegimeSwitching

#####################################
#     Tests for RegimeSwitching     #
#####################################

CYCLE = [[0.0, 1.0], [1.0, 0.0]]


def test_regime_switching_repr() -> None:
    assert repr(RegimeSwitching(CYCLE, means=[0.0, 1.0], stds=[1.0, 1.0])).startswith(
        "RegimeSwitching("
    )


def test_regime_switching_values_follow_the_states() -> None:
    batch = RegimeSwitching(CYCLE, means=[1.0, 2.0], stds=[0.0, 0.0]).sample(
        5, sizes={"time": 6}, rng=1
    )
    assert objects_are_equal(batch["value"], (batch["state"] + 1).float())


def test_regime_switching_coefficients() -> None:
    dataset = RegimeSwitching([[1.0]], means=[1.0], stds=[0.0], coefficients=[0.5])
    assert objects_are_equal(
        dataset.sample(1, sizes={"time": 3}),
        {"value": torch.tensor([[1.0, 1.5, 1.75]]), "state": torch.tensor([[0, 0, 0]])},
    )


def test_regime_switching_noise() -> None:
    batch = RegimeSwitching(CYCLE, means=[0.0, 0.0], stds=[1.0, 10.0]).sample(
        2000, sizes={"time": 4}, rng=1
    )
    assert batch["value"][batch["state"] == 1].std().item() == pytest.approx(10.0, abs=0.3)


@pytest.mark.parametrize("name", ["means", "stds", "coefficients"])
def test_regime_switching_incorrect_shape(name: str) -> None:
    kwargs = {"means": [0.0, 1.0], "stds": [1.0, 1.0], name: [1.0]}
    with pytest.raises(ValueError, match=rf"`{name}` has to have the shape \(2,\)"):
        RegimeSwitching(CYCLE, **kwargs)


def test_regime_switching_incorrect_stds() -> None:
    with pytest.raises(ValueError, match=r"`stds` values have to be non-negative"):
        RegimeSwitching(CYCLE, means=[0.0, 1.0], stds=[1.0, -1.0])


def test_regime_switching_incorrect_means() -> None:
    with pytest.raises(ValueError, match=r"means"):
        RegimeSwitching(CYCLE, means=[0.0, float("nan")], stds=[1.0, 1.0])


def test_regime_switching_incorrect_transition() -> None:
    with pytest.raises(ValueError, match=r"transition"):
        RegimeSwitching([[1.0, 1.0]], means=[0.0], stds=[1.0])
