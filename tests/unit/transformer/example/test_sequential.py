from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.transformer.example import Combine, Remove, Sequential

################################
#     Tests for Sequential     #
################################


def test_sequential_transform_order() -> None:
    transformer = Sequential([Combine("add", input_keys=["a", "a"], output_key="b"), Remove(["a"])])
    out = transformer.transform({"a": torch.ones(1)})
    assert objects_are_equal(out, {"b": torch.tensor([2.0])})


def test_sequential_empty() -> None:
    with pytest.raises(ValueError, match=r"transformers must not be empty"):
        Sequential([])


def test_sequential_out_keys() -> None:
    transformer = Sequential(
        [Combine("add", input_keys=["a", "b"], output_key="c"), Remove(["a", "b"])]
    )
    assert transformer.out_keys(("a", "b")) == ("c",)
