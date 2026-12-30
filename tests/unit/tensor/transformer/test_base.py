from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.tensor.transformer import (
    Identity,
    is_tensor_transformer_config,
    setup_tensor_transformer,
)

##################################################
#     Tests for is_tensor_transformer_config     #
##################################################


def test_is_tensor_transformer_config_true() -> None:
    assert is_tensor_transformer_config({OBJECT_TARGET: "startorch.tensor.transformer.Identity"})


def test_is_tensor_transformer_config_false() -> None:
    assert not is_tensor_transformer_config({OBJECT_TARGET: "torch.nn.Identity"})


##############################################
#     Tests for setup_tensor_transformer     #
##############################################


def test_setup_tensor_transformer_object() -> None:
    transformer = Identity()
    assert setup_tensor_transformer(transformer) is transformer


def test_setup_tensor_transformer_dict() -> None:
    assert isinstance(
        setup_tensor_transformer({OBJECT_TARGET: "startorch.tensor.transformer.Identity"}),
        Identity,
    )


def test_setup_tensor_transformer_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        setup_tensor_transformer(
            {OBJECT_TARGET: "startorch.sequence.RandInt", "low": 0, "high": 10}
        )
