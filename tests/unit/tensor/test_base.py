from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.tensor import (
    RandUniform,
    is_tensor_generator_config,
    setup_tensor_generator,
)

################################################
#     Tests for is_tensor_generator_config     #
################################################


def test_is_tensor_generator_config_true() -> None:
    assert is_tensor_generator_config({OBJECT_TARGET: "startorch.tensor.RandUniform"})


def test_is_tensor_generator_config_false() -> None:
    assert not is_tensor_generator_config({OBJECT_TARGET: "torch.nn.Identity"})


############################################
#     Tests for setup_tensor_generator     #
############################################


def test_setup_tensor_generator_object() -> None:
    generator = RandUniform()
    assert setup_tensor_generator(generator) is generator


def test_setup_tensor_generator_dict() -> None:
    assert isinstance(
        setup_tensor_generator({OBJECT_TARGET: "startorch.tensor.RandUniform"}),
        RandUniform,
    )


def test_setup_tensor_generator_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        setup_tensor_generator({OBJECT_TARGET: "startorch.sequence.RandInt", "low": 0, "high": 10})
