from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.timeseries import irregular_series
from startorch.datasets.timeseries.irregular import factor_series

###################################
#     Tests for factor_series     #
###################################


def test_factor_series_without_gap() -> None:
    noise = torch.tensor([[[1.0], [5.0]]])
    values = factor_series.apply(noise, torch.zeros(1, 2), torch.ones(1, 2, 1, 1), theta=1.0)
    assert values.tolist() == [[[1.0], [1.0]]]


def test_factor_series_long_gap() -> None:
    noise = torch.tensor([[[1.0], [5.0]]])
    gaps = torch.full((1, 2), 100.0)
    values = factor_series.apply(noise, gaps, torch.ones(1, 2, 1, 1), theta=1.0)
    assert values.tolist() == [[[1.0], [5.0]]]


def test_factor_series_does_not_mutate() -> None:
    noise = torch.tensor([[[1.0], [5.0]]])
    factor_series.apply(noise, torch.ones(1, 2), torch.ones(1, 2, 1, 1), theta=1.0)
    assert noise.tolist() == [[[1.0], [5.0]]]


######################################
#     Tests for irregular_series     #
######################################


def test_irregular_series_input_is_the_observed_values() -> None:
    batch = irregular_series().sample(4, sizes={"time": 20}, rng=1)
    assert objects_are_equal(batch["input"], batch["target"] * batch["observed"])


def test_irregular_series_periods() -> None:
    batch = irregular_series(missing_bias=100.0).sample(2, sizes={"time": 12}, rng=1, keep="all")
    steps = torch.arange(12).unsqueeze(-1)
    assert objects_are_equal(batch["observed"][0], steps % batch["period"] == 0)


def test_irregular_series_unusual_values_are_measured_more() -> None:
    batch = irregular_series(max_period=1, missing_bias=-2.0, missing_slope=2.0).sample(
        64, sizes={"time": 30}, rng=1
    )
    values, observed = batch["target"].abs(), batch["observed"]
    assert values[observed].mean().item() > values[~observed].mean().item()


def test_irregular_series_timestamps_increase() -> None:
    timestamp = irregular_series().sample(4, sizes={"time": 20}, rng=1)["timestamp"]
    assert torch.all(timestamp.diff(dim=1) >= 0)


@pytest.mark.parametrize("name", ["num_series", "num_factors", "max_period", "theta", "noise_std"])
def test_irregular_series_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        irregular_series(**{name: -1})


@pytest.mark.parametrize("name", ["missing_bias", "missing_slope"])
def test_irregular_series_not_finite(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        irregular_series(**{name: float("inf")})
