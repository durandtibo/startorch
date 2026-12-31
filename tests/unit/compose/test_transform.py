from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from typing_extensions import override

from startorch.compose import Transform
from startorch.core import Full, Op
from startorch.example import Fields
from startorch.op import Abs, Lut, Sub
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


def test_transform_generate_tensor() -> None:
    generator = Transform(generator=-2.0, transformer=Abs())
    assert torch.equal(generator.generate((2,)), torch.tensor([2.0, 2.0]))


def test_transform_repr() -> None:
    assert repr(Transform(Full(1.0), Abs())).startswith("Transform(\n  (generator): ")


def test_transform_generate_changed_shape() -> None:
    generator = Transform(Full(1), Lut(torch.ones(2, 3)))
    with pytest.raises(ValueError, match=r"changed the shape: expected \(4,\) but received"):
        generator.generate((4,))


def test_transform_operation_with_two_inputs() -> None:
    with pytest.raises(ValueError, match=r"Sub takes 2 input"):
        Transform(Full(1.0), Sub())


def test_transform_batch_with_operation() -> None:
    with pytest.raises(TypeError, match=r"Transformer"):
        Transform(Fields({"a": 1.0}), Abs())


def test_transform_tensor_with_transformer() -> None:
    with pytest.raises(TypeError, match=r"Op"):
        Transform(1.0, Apply(Abs(), ["a"], "b"))


def test_transform_keys() -> None:
    assert Transform(Fields({"a": 1.0}), Apply(Abs(), ["a"], "b")).keys == ("a", "b")


def test_transform_keys_tensor() -> None:
    assert Transform(1.0, Abs()).keys is None
