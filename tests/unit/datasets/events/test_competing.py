from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.core import Var
from startorch.datasets.events import competing_risks

####################################
#     Tests for competing_risks     #
####################################


def test_competing_risks_schema() -> None:
    assert competing_risks(num_causes=3).schema["event"] == Var("int", (), categories=4)


def test_competing_risks_first_cause() -> None:
    batch = competing_risks(censoring_scale=None).sample(100, rng=1, keep="all")
    assert objects_are_allclose(batch["time"], batch["cause_time"].min(dim=-1).values)


def test_competing_risks_event_without_censoring() -> None:
    batch = competing_risks(censoring_scale=None).sample(100, rng=1, keep="all")
    assert torch.equal(batch["event"], batch["cause_time"].argmin(dim=-1) + 1)


def test_competing_risks_censored() -> None:
    batch = competing_risks(censoring_scale=1.0).sample(100, rng=1, keep="all")
    censored = batch["censoring"] < batch["cause_time"].min(dim=-1).values
    assert torch.equal(batch["event"] == 0, censored)


def test_competing_risks_coefficients_are_shared_by_the_examples() -> None:
    batch = competing_risks(num_causes=3).sample(4, rng=1, keep="all")
    assert batch["coefficients"].shape == (5, 3)


@pytest.mark.parametrize(
    ("name", "value"), [("num_causes", 0), ("feature_size", 0), ("censoring_scale", 0.0)]
)
def test_competing_risks_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        competing_risks(**{name: value})
