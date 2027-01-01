from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model
from startorch.core import Component
from startorch.priors import TimeSeriesPrior

#####################################
#     Tests for TimeSeriesPrior     #
#####################################


def test_time_series_prior_repr() -> None:
    assert repr(TimeSeriesPrior()).startswith("TimeSeriesPrior(")


def test_time_series_prior_shape() -> None:
    batch = TimeSeriesPrior().sample(seed=1).sample(3, sizes={"time": 7}, rng=1)
    assert {name: value.shape for name, value in batch.items()} == {"value": (3, 7)}


def test_time_series_prior_same_seed() -> None:
    assert repr(TimeSeriesPrior().sample(seed=1)) == repr(TimeSeriesPrior().sample(seed=1))


def test_time_series_prior_different_seeds() -> None:
    assert repr(TimeSeriesPrior().sample(seed=1)) != repr(TimeSeriesPrior().sample(seed=2))


@pytest.mark.parametrize("seed", range(10))
def test_time_series_prior_does_not_diverge(seed: int) -> None:
    task = TimeSeriesPrior(max_order=5, trend_std=0.0).sample(seed=seed)
    assert task.sample(4, sizes={"time": 200}, rng=1)["value"].abs().max() < 50.0


def test_time_series_prior_without_noise_is_trend_and_season() -> None:
    task = TimeSeriesPrior(noise_std=(1e-6, 1e-6)).sample(seed=1)
    batch = task.sample(1, sizes={"time": 10}, rng=1, keep="all")
    assert torch.allclose(batch["value"], batch["trend"] + batch["season"], atol=1e-4)


def test_time_series_prior_task_configuration() -> None:
    task = TimeSeriesPrior().sample(seed=1)
    resolved = Model.resolve(task.to_config())
    assert objects_are_equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), task.sample(3, sizes={"time": 5}, rng=1)
    )


def test_time_series_prior_configuration() -> None:
    prior = TimeSeriesPrior(max_order=3, period=(2.0, 8.0))
    assert repr(Component.resolve(prior.to_config()).sample(seed=1)) == repr(prior.sample(seed=1))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_order": 0},
        {"period": (0.0, 2.0)},
        {"amplitude": (2.0, 1.0)},
        {"trend_std": -1.0},
        {"noise_std": (0.0, 1.0)},
    ],
)
def test_time_series_prior_incorrect_value(kwargs: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        TimeSeriesPrior(**kwargs)


def test_time_series_prior_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"max_order"):
        TimeSeriesPrior(max_order=1.5)
