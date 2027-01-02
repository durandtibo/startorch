from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from coola.equality import objects_are_allclose

from startorch.datasets.causal import instrumental_variable

if TYPE_CHECKING:
    import torch

##########################################
#     Tests for instrumental_variable     #
##########################################


def covariance(x: torch.Tensor, y: torch.Tensor) -> float:
    return ((x - x.mean()) * (y - y.mean())).mean().item()


def test_instrumental_variable_ratio_gives_the_effect() -> None:
    batch = instrumental_variable(effect=2.0, confounding=2.0).sample(40000, rng=1)
    ratio = covariance(batch["instrument"], batch["target"]) / covariance(
        batch["instrument"], batch["treatment"]
    )
    assert ratio == pytest.approx(2.0, abs=0.05)


def test_instrumental_variable_regression_is_biased() -> None:
    batch = instrumental_variable(effect=2.0, confounding=2.0).sample(40000, rng=1)
    slope = covariance(batch["treatment"], batch["target"]) / covariance(
        batch["treatment"], batch["treatment"]
    )
    # 2 + 4 / (1 + 4 + 1)
    assert slope == pytest.approx(2.667, abs=0.05)


def test_instrumental_variable_intervention() -> None:
    dataset = instrumental_variable(effect=3.0)
    treated = dataset.do(treatment=1.0).sample(10, rng=1)
    control = dataset.do(treatment=0.0).sample(10, rng=1)
    assert objects_are_allclose(
        treated["target"] - control["target"], 3.0 * control["instrument"] ** 0
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("effect", float("nan")),
        ("strength", float("inf")),
        ("confounding", -1.0),
        ("noise_std", -1.0),
    ],
)
def test_instrumental_variable_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        instrumental_variable(**{name: value})
