from __future__ import annotations

from coola.factory.config import OBJECT_TARGET

from startorch.transformer import ExampleTransformer, Identity, TensorTransformer
from startorch.transformer.example import Identity as ExampleIdentity

#######################################
#     Tests for TensorTransformer     #
#######################################


def test_tensor_transformer_resolve_dict() -> None:
    transformer = TensorTransformer.resolve({OBJECT_TARGET: "startorch.transformer.Identity"})
    assert isinstance(transformer, Identity)


########################################
#     Tests for ExampleTransformer     #
########################################


def test_example_transformer_resolve_dict() -> None:
    transformer = ExampleTransformer.resolve(
        {OBJECT_TARGET: "startorch.transformer.example.Identity"}
    )
    assert isinstance(transformer, ExampleIdentity)
