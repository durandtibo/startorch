from __future__ import annotations

import torch

from startorch.tensor import Full, Transform
from startorch.tensor.transformer import Abs

###############################
#     Tests for Transform     #
###############################


def test_transform_generate() -> None:
    generator = Transform(generator=-2.0, transformer=Abs())
    assert torch.equal(generator.generate((2,)), torch.tensor([2.0, 2.0]))


def test_transform_repr() -> None:
    assert repr(Transform(Full(1.0), Abs())).startswith("Transform(\n  (generator): ")
