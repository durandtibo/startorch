from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.periodic.sequence import (
    BasePeriodicSequenceGenerator,
    Repeat,
)
from startorch.sequence import RandUniform

##################################################################
#     Tests for is_config with BasePeriodicSequenceGenerator     #
##################################################################


def test_is_config_periodic_sequence_generator_true() -> None:
    assert is_config(
        {
            OBJECT_TARGET: "startorch.periodic.sequence.Repeat",
            "generator": {OBJECT_TARGET: "startorch.sequence.RandUniform"},
        },
        BasePeriodicSequenceGenerator,
    )


def test_is_periodic_sequence_generator_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BasePeriodicSequenceGenerator)


###########################################################
#     Tests for BasePeriodicSequenceGenerator.resolve     #
###########################################################


def test_periodic_sequence_generator_resolve_object() -> None:
    generator = Repeat(RandUniform())
    assert BasePeriodicSequenceGenerator.resolve(generator) is generator


def test_periodic_sequence_generator_resolve_dict() -> None:
    assert isinstance(
        BasePeriodicSequenceGenerator.resolve(
            {
                OBJECT_TARGET: "startorch.periodic.sequence.Repeat",
                "generator": {OBJECT_TARGET: "startorch.sequence.RandUniform"},
            }
        ),
        Repeat,
    )


def test_periodic_sequence_generator_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BasePeriodicSequenceGenerator.resolve(
            {OBJECT_TARGET: "startorch.sequence.RandInt", "low": 0, "high": 10}
        )
