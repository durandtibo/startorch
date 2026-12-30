from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.sequence import (
    BaseSequenceGenerator,
    RandUniform,
)

##########################################################
#     Tests for is_config with BaseSequenceGenerator     #
##########################################################


def test_is_config_sequence_generator_true() -> None:
    assert is_config({OBJECT_TARGET: "startorch.sequence.RandUniform"}, BaseSequenceGenerator)


def test_is_config_sequence_generator_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BaseSequenceGenerator)


###################################################
#     Tests for BaseSequenceGenerator.resolve     #
###################################################


def test_sequence_generator_resolve_object() -> None:
    generator = RandUniform()
    assert BaseSequenceGenerator.resolve(generator) is generator


def test_sequence_generator_resolve_dict() -> None:
    assert isinstance(
        BaseSequenceGenerator.resolve({OBJECT_TARGET: "startorch.sequence.RandUniform"}),
        RandUniform,
    )


def test_sequence_generator_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BaseSequenceGenerator.resolve(
            {OBJECT_TARGET: "startorch.tensor.Integer", "low": 0, "high": 10}
        )
