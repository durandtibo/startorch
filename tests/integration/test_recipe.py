from __future__ import annotations

import pytest
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example import ExampleGenerator
from startorch.utils.recipe import sample_recipe

########################################
#     Integration tests of recipes     #
########################################

# the choice changes the class, the features and the structure of the recipe
TEMPLATE = {
    "_sample_": "choice",
    "values": [
        {
            "_target_": "startorch.example.Friedman1Regression",
            "feature_size": {"_sample_": "int", "low": 5, "high": 20},
            "noise_std": {"_sample_": "log_uniform", "low": 0.01, "high": 1.0},
        },
        {
            "_target_": "startorch.example.Fields",
            "generators": {
                "value": {
                    "_target_": "startorch.tensor.Normal",
                    "std": {"_sample_": "uniform", "low": 0.5, "high": 1.5},
                }
            },
        },
    ],
}


@pytest.mark.parametrize("seed", range(5))
def test_sample_recipe_resolve_and_generate(seed: int) -> None:
    config = sample_recipe(TEMPLATE, rng=make_torch_generator(seed))
    assert len(ExampleGenerator.resolve(config).generate((4,))) > 0


@pytest.mark.parametrize("seed", range(5))
def test_sample_recipe_rebuild_from_to_config(seed: int) -> None:
    generator = ExampleGenerator.resolve(sample_recipe(TEMPLATE, rng=make_torch_generator(seed)))
    rebuilt = ExampleGenerator.resolve(generator.to_config())
    assert objects_are_equal(
        rebuilt.generate((4,), rng=make_torch_generator(1)),
        generator.generate((4,), rng=make_torch_generator(1)),
    )
