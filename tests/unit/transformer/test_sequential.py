from __future__ import annotations

import pytest
import torch
from coola.factory.config import OBJECT_TARGET

from startorch.transformer import Sequential, Unary

################################
#     Tests for Sequential     #
################################


def test_sequential_transform_order() -> None:
    transformer = Sequential(
        [Unary("neg"), {OBJECT_TARGET: "startorch.transformer.Unary", "op": "exp"}]
    )
    assert torch.equal(transformer.transform(torch.tensor([0.0])), torch.tensor([1.0]))


def test_sequential_empty() -> None:
    with pytest.raises(ValueError, match=r"transformers must not be empty"):
        Sequential([])
