from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.example import (
    BaseExampleGenerator,
    HypercubeClassification,
)

#########################################################
#     Tests for is_config with BaseExampleGenerator     #
#########################################################


def test_is_config_example_generator_true() -> None:
    assert is_config(
        {OBJECT_TARGET: "startorch.example.HypercubeClassification"}, BaseExampleGenerator
    )


def test_is_config_example_generator_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BaseExampleGenerator)


##################################################
#     Tests for BaseExampleGenerator.resolve     #
##################################################


def test_example_generator_resolve_object() -> None:
    generator = HypercubeClassification()
    assert BaseExampleGenerator.resolve(generator) is generator


def test_example_generator_resolve_dict() -> None:
    assert isinstance(
        BaseExampleGenerator.resolve({OBJECT_TARGET: "startorch.example.HypercubeClassification"}),
        HypercubeClassification,
    )


def test_example_generator_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BaseExampleGenerator.resolve(
            {OBJECT_TARGET: "startorch.tensor.RandInt", "low": 0, "high": 10}
        )
