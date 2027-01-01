from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.causal import Mediation

###############################
#     Tests for Mediation     #
###############################


def test_mediation_batch() -> None:
    batch = Mediation(feature_size=3, seed=1).sample(4, rng=1)
    assert {name: value.shape for name, value in batch.items()} == {
        "feature": (4, 3),
        "treatment": (4,),
        "mediator": (4,),
        "target": (4,),
        "direct_effect": (4,),
        "indirect_effect": (4,),
    }


def test_mediation_true_effects() -> None:
    batch = Mediation(treatment_effect=2.0, mediator_effect=3.0, direct_effect=0.5, seed=1).sample(
        2, rng=1
    )
    assert objects_are_equal(
        [batch["direct_effect"], batch["indirect_effect"]],
        [torch.full((2,), 0.5), torch.full((2,), 6.0)],
    )


def test_mediation_total_effect() -> None:
    model = Mediation(treatment_effect=2.0, mediator_effect=3.0, direct_effect=0.5, seed=1)
    treated = model.do(treatment=1).sample(5, rng=1)["target"]
    control = model.do(treatment=0).sample(5, rng=1)["target"]
    assert objects_are_allclose(treated - control, torch.full((5,), 6.5), atol=1e-5)


def test_mediation_direct_effect_with_a_fixed_mediator() -> None:
    model = Mediation(direct_effect=0.5, seed=1)
    treated = model.do(treatment=1, mediator=0.0).sample(5, rng=1)["target"]
    control = model.do(treatment=0, mediator=0.0).sample(5, rng=1)["target"]
    assert objects_are_allclose(treated - control, torch.full((5,), 0.5), atol=1e-5)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("feature_size", 0),
        ("treatment_effect", float("inf")),
        ("mediator_effect", float("nan")),
        ("direct_effect", float("inf")),
        ("confounding", -1.0),
        ("noise_std", -1.0),
    ],
)
def test_mediation_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Mediation(**{name: value}, seed=1)


@pytest.mark.parametrize("name", ["feature_size", "direct_effect", "noise_std", "seed"])
def test_mediation_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Mediation(**{"seed": 1, name: "1"})
