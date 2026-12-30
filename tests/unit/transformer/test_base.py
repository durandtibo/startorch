from __future__ import annotations

from coola.factory.config import OBJECT_TARGET

from startorch.transformer import ExampleTransformer, Round, TensorTransformer
from startorch.transformer.example import Remove

#######################################
#     Tests for TensorTransformer     #
#######################################


def test_tensor_transformer_resolve_dict() -> None:
    transformer = TensorTransformer.resolve({OBJECT_TARGET: "startorch.transformer.Round"})
    assert isinstance(transformer, Round)


########################################
#     Tests for ExampleTransformer     #
########################################


def test_example_transformer_resolve_dict() -> None:
    transformer = ExampleTransformer.resolve(
        {OBJECT_TARGET: "startorch.transformer.example.Remove", "keys": ["a"]}
    )
    assert isinstance(transformer, Remove)
