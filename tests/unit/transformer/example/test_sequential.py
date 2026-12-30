from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.transformer.example import Binary, Remove, Sequential

################################
#     Tests for Sequential     #
################################


def test_sequential_transform_order() -> None:
    transformer = Sequential([Binary("add", left="a", right="a", output="b"), Remove(["a"])])
    out = transformer.transform({"a": torch.ones(1)})
    assert objects_are_equal(out, {"b": torch.tensor([2.0])})
