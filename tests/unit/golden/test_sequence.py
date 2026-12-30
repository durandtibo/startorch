r"""Golden values of the sequence generators: ``seed -> output``.

A change of these values is a change of the random draws. It has to be
reviewed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from startorch import sequence as s, tensor as t
from startorch.utils.seed import get_torch_generator

if TYPE_CHECKING:
    from startorch.tensor import TensorGenerator


@pytest.mark.parametrize(
    ("generator", "expected"),
    [
        (
            s.AutoRegressive(
                value=t.Normal(),
                coefficient=t.Uniform(-1.0, 1.0),
                noise=t.Normal(),
                order=2,
                max_abs_value=5.0,
            ),
            [
                [-4.895927429, 5.0, -5.0, 5.0],
                [-2.875745773, 1.511350632, 0.891827106, -0.915186524],
            ],
        ),
        (s.Markov(torch.ones(3, 3)), [[0, 2, 2, 2], [0, 0, 1, 2]]),
        (
            s.Wiener(),
            [
                [0.0, 0.128809407, 0.363271773, 0.593604803],
                [0.0, -0.186328292, 2.021872997, 1.383876085],
            ],
        ),
        (
            s.Cat([t.Uniform(), t.Normal()], changepoints=[t.Integer(1, 3)]),
            [
                [0.382863760, 0.234462366, 0.230333030, -1.122856379],
                [0.959305644, -0.186328292, 2.208201408, -0.637997031],
            ],
        ),
        (
            s.Periodic(t.Uniform(), period=t.Integer(2, 4)),
            [
                [0.382863760, 0.959305644, 0.382863760, 0.959305644],
                [0.390448213, 0.600895345, 0.390448213, 0.600895345],
            ],
        ),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, list) else "",
)
def test_golden_values(generator: TensorGenerator, expected: list) -> None:
    values = generator.generate((2, 4), rng=get_torch_generator(42))
    assert torch.allclose(values.double(), torch.tensor(expected, dtype=torch.float64))
