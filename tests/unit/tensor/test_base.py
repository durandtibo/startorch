from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.tensor import (
    BaseTensorGenerator,
    RandUniform,
)

########################################################
#     Tests for is_config with BaseTensorGenerator     #
########################################################


def test_is_config_tensor_generator_true() -> None:
    assert is_config({OBJECT_TARGET: "startorch.tensor.RandUniform"}, BaseTensorGenerator)


def test_is_config_tensor_generator_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BaseTensorGenerator)


#################################################
#     Tests for BaseTensorGenerator.resolve     #
#################################################


def test_tensor_generator_resolve_object() -> None:
    generator = RandUniform()
    assert BaseTensorGenerator.resolve(generator) is generator


def test_tensor_generator_resolve_dict() -> None:
    assert isinstance(
        BaseTensorGenerator.resolve({OBJECT_TARGET: "startorch.tensor.RandUniform"}),
        RandUniform,
    )


def test_tensor_generator_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BaseTensorGenerator.resolve(
            {OBJECT_TARGET: "startorch.sequence.RandInt", "low": 0, "high": 10}
        )
