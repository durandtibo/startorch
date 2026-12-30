from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.example import Fields, Transform
from startorch.transformer import Unary
from startorch.transformer.example import Apply

###############################
#     Tests for Transform     #
###############################


def test_transform_generate() -> None:
    generator = Transform(Fields({"a": -1.0}), Apply(Unary("abs"), input_key="a", output_key="b"))
    assert objects_are_equal(
        generator.generate((2,)), {"a": torch.full((2,), -1.0), "b": torch.ones(2)}
    )
