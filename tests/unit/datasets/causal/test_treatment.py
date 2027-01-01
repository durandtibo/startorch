from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from coola.equality import objects_are_allclose

from startorch.datasets.causal import TreatmentEffect

if TYPE_CHECKING:
    import torch

#####################################
#     Tests for TreatmentEffect     #
#####################################


@pytest.mark.parametrize("binary", [False, True])
def test_treatment_effect_outputs(binary: bool) -> None:
    batch = TreatmentEffect(binary=binary, seed=1).sample(4, rng=1)
    assert list(batch) == ["feature", "treatment", "target", "effect"]


def test_treatment_effect_counterfactual_difference() -> None:
    dataset = TreatmentEffect(hidden_confounding=1.0, seed=1)
    treated = dataset.do(treatment=1).sample(100, rng=1)
    control = dataset.do(treatment=0).sample(100, rng=1)
    assert objects_are_allclose(treated["target"] - control["target"], treated["effect"], atol=1e-5)


def test_treatment_effect_average() -> None:
    batch = TreatmentEffect(average_effect=2.0, seed=1).sample(20000, rng=1)
    assert batch["effect"].mean().item() == pytest.approx(2.0, abs=0.02)


def test_treatment_effect_heterogeneity() -> None:
    batch = TreatmentEffect(heterogeneity=0.5, seed=1).sample(20000, rng=1)
    assert batch["effect"].std().item() == pytest.approx(0.5, abs=0.02)


def naive_difference(batch: dict[str, torch.Tensor]) -> float:
    treated = batch["treatment"] == 1
    return (batch["target"][treated].mean() - batch["target"][~treated].mean()).item()


def test_treatment_effect_randomized_trial() -> None:
    dataset = TreatmentEffect(confounding=0.0, heterogeneity=0.0, seed=1)
    assert naive_difference(dataset.sample(20000, rng=1)) == pytest.approx(1.0, abs=0.05)


def test_treatment_effect_hidden_confounding_biases_the_difference() -> None:
    dataset = TreatmentEffect(confounding=0.0, heterogeneity=0.0, hidden_confounding=2.0, seed=1)
    assert naive_difference(dataset.sample(20000, rng=1)) > 2.0


def test_treatment_effect_binary_uplift() -> None:
    dataset = TreatmentEffect(binary=True, average_effect=2.0, confounding=0.0, seed=1)
    batch = dataset.sample(40000, rng=1)
    assert naive_difference({**batch, "target": batch["target"].float()}) == pytest.approx(
        batch["effect"].mean().item(), abs=0.02
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("feature_size", 0),
        ("average_effect", float("nan")),
        ("heterogeneity", -1.0),
        ("confounding", -1.0),
        ("hidden_confounding", -1.0),
        ("noise_std", -1.0),
    ],
)
def test_treatment_effect_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        TreatmentEffect(seed=1, **{name: value})


def test_treatment_effect_incorrect_binary() -> None:
    with pytest.raises(TypeError, match=r"binary"):
        TreatmentEffect(binary=1, seed=1)
