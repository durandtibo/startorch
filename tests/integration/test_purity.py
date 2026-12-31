r"""Check that generating data does not change the generators."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import compose, op
from startorch.core import Full

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from startorch.core import Generator


def modify(output: Any) -> None:
    for value in output.values() if isinstance(output, dict) else [output]:
        value.add_(1)


@pytest.mark.parametrize(
    "make",
    [
        compose.Vanilla,
        lambda data: compose.Map(op.Add(), [compose.Vanilla(data), 1.0]),
        lambda data: compose.Map(op.Mul(), [compose.Vanilla(data), 2.0]),
        lambda data: compose.Map(op.Fmod(), [compose.Vanilla(data), 2.0]),
    ],
)
def test_sequence_generate_does_not_change_data(
    make: Callable[[torch.Tensor], Generator],
) -> None:
    data = torch.full((2, 3), 3.0)
    generator = make(data)
    modify(generator.generate((2, 3)))
    modify(generator.generate((2, 3)))
    assert torch.equal(data, torch.full((2, 3), 3.0))


@pytest.mark.parametrize(
    "make",
    [
        lambda child: compose.Map(op.Add(), [child, 1.0]),
        lambda child: compose.Map(op.Mul(), [child, 2.0]),
        lambda child: compose.Map(op.Add(), [child, child]),
        lambda child: compose.Map(op.Mul(), [child, child]),
        lambda child: compose.Map(op.Fmod(), [child, 2.0]),
    ],
)
def test_tensor_generate_twice(
    make: Callable[[Generator], Generator],
) -> None:
    generator = make(Full(3.0))
    first = generator.generate((2, 3))
    modify(first)
    assert torch.equal(generator.generate((2, 3)), first - 1)


def test_tensor_add_integer_and_float() -> None:
    generator = compose.Map(op.Add(), [Full(1, dtype=torch.long), 0.5])
    assert torch.equal(generator.generate((2,)), torch.tensor([1.5, 1.5]))


def test_example_vanilla_does_not_change_data() -> None:
    data = {"value": torch.ones(2, 3)}
    modify(compose.Vanilla(data).generate((2,)))
    assert objects_are_equal(data, {"value": torch.ones(2, 3)})
