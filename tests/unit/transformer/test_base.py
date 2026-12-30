from __future__ import annotations

from coola.factory.config import OBJECT_TARGET

from startorch.transformer import Round, TensorTransformer

#######################################
#     Tests for TensorTransformer     #
#######################################


def test_tensor_transformer_resolve_dict() -> None:
    transformer = TensorTransformer.resolve({OBJECT_TARGET: "startorch.transformer.Round"})
    assert isinstance(transformer, Round)
