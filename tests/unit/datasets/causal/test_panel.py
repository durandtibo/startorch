from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.causal import staggered_adoption

#######################################
#     Tests for staggered_adoption     #
#######################################


def test_staggered_adoption_batch() -> None:
    batch = staggered_adoption(num_units=4).sample(2, sizes={"time": 12}, rng=1)
    assert {name: value.shape for name, value in batch.items()} == {
        "target": (2, 12, 4),
        "treatment": (2, 12, 4),
        "effect": (2, 12, 4),
        "adoption": (2, 4),
    }


def test_staggered_adoption_treatment_starts_at_the_adoption() -> None:
    batch = staggered_adoption().sample(3, sizes={"time": 12}, rng=1)
    step = torch.arange(12).reshape(1, 12, 1)
    adoption = batch["adoption"].unsqueeze(1)
    assert objects_are_equal(batch["treatment"], ((adoption >= 0) & (step >= adoption)).long())


def test_staggered_adoption_dates_are_in_the_range() -> None:
    adoption = staggered_adoption(first_adoption=2, last_adoption=3).sample(
        10, sizes={"time": 5}, rng=1
    )["adoption"]
    assert adoption.unique().tolist() == [-1, 2, 3]


def test_staggered_adoption_effect_grows() -> None:
    # all the units adopt at the step 1
    batch = staggered_adoption(
        num_units=50, first_adoption=1, last_adoption=1, effect_growth=0.5, selection=0.0
    ).sample(1, sizes={"time": 4}, rng=1)
    unit = int((batch["adoption"][0] == 1).long().argmax())
    assert objects_are_equal(batch["effect"][0, :, unit], torch.tensor([0.0, 1.0, 1.5, 2.0]))


def test_staggered_adoption_counterfactual() -> None:
    model = staggered_adoption()
    batch = model.sample(2, sizes={"time": 12}, rng=1)
    control = model.do(treatment=0).sample(2, sizes={"time": 12}, rng=1)
    assert objects_are_allclose(batch["target"] - control["target"], batch["effect"], atol=1e-5)


def test_staggered_adoption_parallel_trends() -> None:
    batch = staggered_adoption(average_effect=0.0, noise_std=0.0).sample(
        2, sizes={"time": 6}, rng=1
    )
    change = batch["target"].diff(dim=1)
    assert objects_are_allclose(change, change[..., :1].expand_as(change), atol=1e-5)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_units", 0),
        ("first_adoption", -1),
        ("last_adoption", 2),
        ("average_effect", float("inf")),
        ("effect_growth", float("nan")),
        ("selection", -1.0),
        ("noise_std", -1.0),
    ],
)
def test_staggered_adoption_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        staggered_adoption(**{name: value})


@pytest.mark.parametrize("name", ["num_units", "first_adoption", "last_adoption", "selection"])
def test_staggered_adoption_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        staggered_adoption(**{name: "1"})
