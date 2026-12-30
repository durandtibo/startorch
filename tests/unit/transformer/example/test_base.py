from __future__ import annotations

from coola.factory import OBJECT_TARGET

from startorch.transformer.example import ExampleTransformer, Remove

########################################
#     Tests for ExampleTransformer     #
########################################


def test_example_transformer_resolve_dict() -> None:
    transformer = ExampleTransformer.resolve(
        {OBJECT_TARGET: "startorch.transformer.example.Remove", "keys": ["a"]}
    )
    assert isinstance(transformer, Remove)
