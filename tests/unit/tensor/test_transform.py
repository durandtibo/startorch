from __future__ import annotations

import pytest
import torch

from startorch.core import Full
from startorch.tensor import Transform
from startorch.transformer import Lut, Unary

###############################
#     Tests for Transform     #
###############################


def test_transform_generate() -> None:
    generator = Transform(generator=-2.0, transformer=Unary("abs"))
    assert torch.equal(generator.generate((2,)), torch.tensor([2.0, 2.0]))


def test_transform_repr() -> None:
    assert repr(Transform(Full(1.0), Unary("abs"))).startswith("Transform(\n  (generator): ")


def test_transform_generate_changed_shape() -> None:
    generator = Transform(Full(1), Lut(torch.ones(2, 3)))
    with pytest.raises(ValueError, match=r"changed the shape: expected \(4,\) but received"):
        generator.generate((4,))
