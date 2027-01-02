from __future__ import annotations

import pytest
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Model, sample_recipe

########################################
#     Integration tests of recipes     #
########################################

# the choice changes the class, the features and the structure of the recipe
TEMPLATE = {
    "_sample_": "choice",
    "values": [
        {
            "_target_": "startorch.datasets.tabular.friedman1_regression",
            "feature_size": {"_sample_": "int", "low": 5, "high": 20},
            "noise_std": {"_sample_": "log_uniform", "low": 0.01, "high": 1.0},
        },
        {
            "_target_": "startorch.core.Model",
            "variables": {
                "value": {
                    "_target_": "startorch.laws.Normal",
                    "std": {"_sample_": "uniform", "low": 0.5, "high": 1.5},
                }
            },
        },
    ],
}


@pytest.mark.parametrize("seed", range(5))
def test_sample_recipe_resolve_and_sample(seed: int) -> None:
    config = sample_recipe(TEMPLATE, rng=make_torch_generator(seed))
    assert len(Model.resolve(config).sample(4, rng=1)) > 0


@pytest.mark.parametrize("seed", range(5))
def test_sample_recipe_rebuild_from_to_config(seed: int) -> None:
    model = Model.resolve(sample_recipe(TEMPLATE, rng=make_torch_generator(seed)))
    rebuilt = Model.resolve(model.to_config())
    assert objects_are_equal(rebuilt.sample(4, rng=1), model.sample(4, rng=1))
