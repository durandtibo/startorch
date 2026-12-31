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
from startorch.compose import Periodic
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
                [-3.6191752, -3.77173162, -4.03701019, -5.0],
                [-0.554904759, -0.836912751, -0.118088543, 0.304663807],
            ],
        ),
        (s.Markov(torch.ones(3, 3)), [[1, 0, 2, 2], [0, 2, 0, 1]]),
        (
            s.Wiener(),
            [
                [0.0, 0.128809407, 0.363271773, 0.593604803],
                [0.0, -0.186328292, 2.021873, 1.38387609],
            ],
        ),
        (
            s.Cat([t.Uniform(), t.Normal()], changepoints=[t.Integer(1, 3)]),
            [
                [0.445274055, -1.61893046, 0.756613374, 0.66560477],
                [0.174166441, 1.61498475, 0.864085376, -0.396522731],
            ],
        ),
        (
            Periodic(t.Uniform(), period=t.Integer(2, 4)),
            [
                [0.921834826, 0.919552922, 0.921834826, 0.919552922],
                [0.686138213, 0.356920898, 0.686138213, 0.356920898],
            ],
        ),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, list) else "",
)
def test_golden_values(generator: Generator, expected: list) -> None:
    values = generator.generate((2, 4), rng=make_torch_generator(42))
    assert torch.allclose(values.double(), torch.tensor(expected, dtype=torch.float64))
