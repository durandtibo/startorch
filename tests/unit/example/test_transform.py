from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from typing_extensions import override

from startorch.core import Op
from startorch.example import Fields, Transform
from startorch.op import Abs, Lut
from startorch.transformer import Apply

###############################
#     Tests for Transform     #
###############################


def test_transform_generate() -> None:
    generator = Transform(Fields({"a": -1.0}), Apply(Abs(), ["a"], "b"))
    assert objects_are_equal(
        generator.generate((2,)), {"a": torch.full((2,), -1.0), "b": torch.ones(2)}
    )


def test_transform_generate_extra_dimensions() -> None:
    generator = Transform(Fields({"a": 1}), Apply(Lut(torch.ones(2, 3)), ["a"], "b"))
    assert generator.generate((4,))["b"].shape == (4, 3)


class Truncate(Op):
    @override
    def _apply(self, *inputs: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
        return inputs[0][:3]


@pytest.mark.parametrize("size", [(4,), (4, 1), (5, 3)])
def test_transform_generate_incorrect_leading_shape(size: tuple[int, ...]) -> None:
    generator = Transform(Fields({"a": 1.0}), Apply(Truncate(), ["a"], "b"))
    with pytest.raises(ValueError, match=r"The shape of the value of 'b' has to start with"):
        generator.generate(size)
