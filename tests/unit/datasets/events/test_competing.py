from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.core import Var
from startorch.datasets.events import CompetingRisks

####################################
#     Tests for CompetingRisks     #
####################################


def test_competing_risks_schema() -> None:
    assert CompetingRisks(num_causes=3, seed=1).schema["event"] == Var("int", (), categories=4)


def test_competing_risks_first_cause() -> None:
    batch = CompetingRisks(censoring_scale=None, seed=1).sample(100, rng=1, keep="all")
    assert objects_are_allclose(batch["time"], batch["cause_time"].min(dim=-1).values)


def test_competing_risks_event_without_censoring() -> None:
    batch = CompetingRisks(censoring_scale=None, seed=1).sample(100, rng=1, keep="all")
    assert torch.equal(batch["event"], batch["cause_time"].argmin(dim=-1) + 1)


def test_competing_risks_censored() -> None:
    batch = CompetingRisks(censoring_scale=1.0, seed=1).sample(100, rng=1, keep="all")
    censored = batch["censoring"] < batch["cause_time"].min(dim=-1).values
    assert torch.equal(batch["event"] == 0, censored)


def test_competing_risks_seed() -> None:
    first = CompetingRisks(seed=1).sample(100, rng=1)
    second = CompetingRisks(seed=2).sample(100, rng=1)
    assert not torch.equal(first["time"], second["time"])


@pytest.mark.parametrize(
    ("name", "value"), [("num_causes", 0), ("feature_size", 0), ("censoring_scale", 0.0)]
)
def test_competing_risks_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        CompetingRisks(seed=1, **{name: value})
