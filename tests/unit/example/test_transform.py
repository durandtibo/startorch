from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.example import Fields, Transform
from startorch.transformer import Lut, TensorTransformer, Unary
from startorch.transformer.example import Apply

###############################
#     Tests for Transform     #
###############################


def test_transform_generate() -> None:
    generator = Transform(Fields({"a": -1.0}), Apply(Unary("abs"), input_key="a", output_key="b"))
    assert objects_are_equal(
        generator.generate((2,)), {"a": torch.full((2,), -1.0), "b": torch.ones(2)}
    )


def test_transform_generate_extra_dimensions() -> None:
    generator = Transform(
        Fields({"a": 1}), Apply(Lut(torch.ones(2, 3)), input_key="a", output_key="b")
    )
    assert generator.generate((4,))["b"].shape == (4, 3)


class Truncate(TensorTransformer):
    def transform(
        self, tensor: torch.Tensor, *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return tensor[:3]


@pytest.mark.parametrize("size", [(4,), (4, 1), (5, 3)])
def test_transform_generate_incorrect_leading_shape(size: tuple[int, ...]) -> None:
    generator = Transform(Fields({"a": 1.0}), Apply(Truncate(), input_key="a", output_key="b"))
    with pytest.raises(ValueError, match=r"The shape of the value of 'b' has to start with"):
        generator.generate(size)
