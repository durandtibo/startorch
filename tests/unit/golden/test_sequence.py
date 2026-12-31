r"""Golden values of the sequence generators: ``seed -> output``.

A change of these values is a change of the random draws. It has to be
reviewed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch import sequence as s, tensor as t
from startorch.compose import Cat, Periodic
from startorch.core import Generator

if TYPE_CHECKING:
    from startorch.core import Generator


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
                [-0.770928979, 0.739931822, 1.18948162, 2.6123867],
                [2.61076689, 1.78160977, 0.485719293, 0.806295633],
            ],
        ),
        (s.Markov(torch.ones(3, 3)), [[0, 0, 1, 1], [1, 0, 0, 0]]),
        (
            s.Wiener(),
            [
                [0.0, -0.817535996, -0.00715112686, -0.00448652729],
                [0.0, -0.280439109, 0.893425107, -0.748795748],
            ],
        ),
        (
            Cat([t.Uniform(), t.Normal()], changepoints=[t.Integer(1, 3)]),
            [
                [0.0888721943, 0.989022672, 0.179830045, -1.38159621],
                [0.720050991, 0.263035536, 1.40131199, -0.0114411656],
            ],
        ),
        (
            Periodic(t.Uniform(), period=t.Integer(2, 4)),
            [
                [0.235891104, 0.834681213, 0.235891104, 0.834681213],
                [0.976620734, 0.390301347, 0.976620734, 0.390301347],
            ],
        ),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, list) else "",
)
def test_golden_values(generator: Generator, expected: list) -> None:
    values = generator.generate((2, 4), rng=make_torch_generator(42))
    assert torch.allclose(values.double(), torch.tensor(expected, dtype=torch.float64))
