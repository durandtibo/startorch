from __future__ import annotations

import torch

from startorch.tensor import Full, Transform
from startorch.transformer import Unary

###############################
#     Tests for Transform     #
###############################


def test_transform_generate() -> None:
    generator = Transform(generator=-2.0, transformer=Unary("abs"))
    assert torch.equal(generator.generate((2,)), torch.tensor([2.0, 2.0]))


def test_transform_repr() -> None:
    assert repr(Transform(Full(1.0), Unary("abs"))).startswith("Transform(\n  (generator): ")
