r"""Check that generating data does not change the generators."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import example, sequence, tensor, timeseries

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any


def modify(output: Any) -> None:
    for value in output.values() if isinstance(output, dict) else [output]:
        value.add_(1)


@pytest.mark.parametrize(
    "make",
    [
        sequence.VanillaSequenceGenerator,
        lambda data: sequence.AddScalar(sequence.VanillaSequenceGenerator(data), 1.0),
        lambda data: sequence.MulScalar(sequence.VanillaSequenceGenerator(data), 2.0),
        lambda data: sequence.Add(
            [sequence.VanillaSequenceGenerator(data), sequence.VanillaSequenceGenerator(data)]
        ),
        lambda data: sequence.Mul(
            [sequence.VanillaSequenceGenerator(data), sequence.VanillaSequenceGenerator(data)]
        ),
        lambda data: sequence.Fmod(sequence.VanillaSequenceGenerator(data), 2.0),
    ],
)
def test_sequence_generate_does_not_change_data(
    make: Callable[[torch.Tensor], sequence.BaseSequenceGenerator],
) -> None:
    data = torch.full((2, 3), 3.0)
    generator = make(data)
    modify(generator.generate(seq_len=3, batch_size=2))
    modify(generator.generate(seq_len=3, batch_size=2))
    assert torch.equal(data, torch.full((2, 3), 3.0))


@pytest.mark.parametrize(
    "make",
    [
        lambda child: tensor.AddScalar(child, 1.0),
        lambda child: tensor.MulScalar(child, 2.0),
        lambda child: tensor.Add([child, child]),
        lambda child: tensor.Mul([child, child]),
        lambda child: tensor.Fmod(child, 2.0),
    ],
)
def test_tensor_generate_twice(
    make: Callable[[tensor.BaseTensorGenerator], tensor.BaseTensorGenerator],
) -> None:
    generator = make(tensor.Full(3.0))
    first = generator.generate((2, 3))
    modify(first)
    assert torch.equal(generator.generate((2, 3)), first - 1)


def test_tensor_add_integer_and_float() -> None:
    generator = tensor.AddScalar(tensor.Full(1, dtype=torch.long), 0.5)
    assert torch.equal(generator.generate((2,)), torch.tensor([1.5, 1.5]))


def test_timeseries_vanilla_does_not_change_data() -> None:
    data = {"value": torch.ones(2, 3), "time": torch.ones(2, 3)}
    modify(timeseries.VanillaTimeSeriesGenerator(data).generate(seq_len=3, batch_size=2))
    assert objects_are_equal(data, {"value": torch.ones(2, 3), "time": torch.ones(2, 3)})


def test_example_vanilla_does_not_change_data() -> None:
    data = {"value": torch.ones(2, 3)}
    modify(example.VanillaExampleGenerator(data).generate(batch_size=2))
    assert objects_are_equal(data, {"value": torch.ones(2, 3)})
