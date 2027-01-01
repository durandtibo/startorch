from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.priors import TabularPrior

##################################
#     Tests for TabularPrior     #
##################################


def test_tabular_prior_repr() -> None:
    assert str(TabularPrior()).startswith("TabularPrior(")


def test_tabular_prior_shapes() -> None:
    prior = TabularPrior(num_numerical=(3, 3), num_categorical=(2, 2))
    batch = prior.sample(seed=1).sample(4, rng=1)
    assert {name: value.shape for name, value in batch.items()} == {
        "numerical": (4, 3),
        "missing": (4, 3),
        "categorical": (4, 2),
        "target": (4,),
    }


def test_tabular_prior_missing_values() -> None:
    task = TabularPrior(missing_rate=(0.5, 0.5)).sample(seed=1)
    batch = task.sample(20, rng=1)
    assert objects_are_equal(batch["numerical"].isnan(), batch["missing"].bool())


def test_tabular_prior_present_values_are_clean() -> None:
    task = TabularPrior(missing_rate=(0.0, 0.0)).sample(seed=1)
    batch = task.sample(5, rng=1, keep="all")
    assert objects_are_equal(batch["numerical"], batch["clean_numerical"])


def test_tabular_prior_categories() -> None:
    task = TabularPrior(num_categories=(3, 3)).sample(seed=1)
    assert task.sample(100, rng=1)["categorical"].unique().tolist() == [0, 1, 2]


def test_tabular_prior_same_seed() -> None:
    prior = TabularPrior()
    first = prior.sample(seed=1).sample(4, rng=1)
    second = prior.sample(seed=1).sample(4, rng=1)
    assert torch.equal(first["target"], second["target"])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_numerical", (0, 1)),
        ("num_categorical", (0, 1)),
        ("num_categories", (1, 2)),
        ("missing_rate", (0.0, 1.5)),
        ("hidden_size", 0),
        ("noise_std", (0.0, 1.0)),
    ],
)
def test_tabular_prior_incorrect_value(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        TabularPrior(**{name: value})


@pytest.mark.parametrize("name", ["num_numerical", "num_categorical", "num_categories"])
def test_tabular_prior_bound_not_an_integer(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        TabularPrior(**{name: (2.5, 3)})
