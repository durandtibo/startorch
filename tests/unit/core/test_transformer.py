from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.core import Transformer
from startorch.transformer.example import Remove

#################################
#     Tests for Transformer     #
#################################


class Identity(Transformer):
    def transform(self, data: dict, **kwargs: object) -> dict:
        return {**data, **kwargs}


def test_transformer_resolve_dict() -> None:
    transformer = Transformer.resolve(
        {OBJECT_TARGET: "startorch.transformer.example.Remove", "keys": ["a"]}
    )
    assert isinstance(transformer, Remove)


@pytest.mark.parametrize("keys", [(), ("a",), ("a", "b")])
def test_transformer_out_keys(keys: tuple[str, ...]) -> None:
    assert Identity().out_keys(keys) == keys


def test_transformer_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        Transformer()
