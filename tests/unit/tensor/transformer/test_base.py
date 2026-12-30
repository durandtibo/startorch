from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.tensor.transformer import (
    BaseTensorTransformer,
    Identity,
)

##########################################################
#     Tests for is_config with BaseTensorTransformer     #
##########################################################


def test_is_config_tensor_transformer_true() -> None:
    assert is_config(
        {OBJECT_TARGET: "startorch.tensor.transformer.Identity"}, BaseTensorTransformer
    )


def test_is_config_tensor_transformer_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BaseTensorTransformer)


###################################################
#     Tests for BaseTensorTransformer.resolve     #
###################################################


def test_tensor_transformer_resolve_object() -> None:
    transformer = Identity()
    assert BaseTensorTransformer.resolve(transformer) is transformer


def test_tensor_transformer_resolve_dict() -> None:
    assert isinstance(
        BaseTensorTransformer.resolve({OBJECT_TARGET: "startorch.tensor.transformer.Identity"}),
        Identity,
    )


def test_tensor_transformer_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BaseTensorTransformer.resolve(
            {OBJECT_TARGET: "startorch.sequence.RandInt", "low": 0, "high": 10}
        )
