from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.transition import (
    BaseTransitionGenerator,
    Diagonal,
)

############################################################
#     Tests for is_config with BaseTransitionGenerator     #
############################################################


def test_is_config_transition_generator_true() -> None:
    assert is_config({OBJECT_TARGET: "startorch.transition.Diagonal"}, BaseTransitionGenerator)


def test_is_config_transition_generator_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BaseTransitionGenerator)


#####################################################
#     Tests for BaseTransitionGenerator.resolve     #
#####################################################


def test_transition_generator_resolve_object() -> None:
    generator = Diagonal()
    assert BaseTransitionGenerator.resolve(generator) is generator


def test_transition_generator_resolve_dict() -> None:
    assert isinstance(
        BaseTransitionGenerator.resolve({OBJECT_TARGET: "startorch.transition.Diagonal"}),
        Diagonal,
    )


def test_transition_generator_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BaseTransitionGenerator.resolve(
            {OBJECT_TARGET: "startorch.sequence.RandInt", "low": 0, "high": 10}
        )
