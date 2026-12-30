from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.transformer import (
    BaseTransformer,
    Identity,
)

####################################################
#     Tests for is_config with BaseTransformer     #
####################################################


def test_is_config_transformer_true() -> None:
    assert is_config({OBJECT_TARGET: "startorch.transformer.Identity"}, BaseTransformer)


def test_is_config_transformer_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BaseTransformer)


#############################################
#     Tests for BaseTransformer.resolve     #
#############################################


def test_transformer_resolve_object() -> None:
    transformer = Identity()
    assert BaseTransformer.resolve(transformer) is transformer


def test_transformer_resolve_dict() -> None:
    assert isinstance(
        BaseTransformer.resolve({OBJECT_TARGET: "startorch.transformer.Identity"}),
        Identity,
    )


def test_transformer_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BaseTransformer.resolve({OBJECT_TARGET: "startorch.sequence.RandInt", "low": 0, "high": 10})
