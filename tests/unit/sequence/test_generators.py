r"""Contain the tests shared by the sequence generators."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch.compose import Periodic
from startorch.core import Generator
from startorch.sequence import (
    Arange,
    AutoRegressive,
    Cat,
    Constant,
    Cumsum,
    Markov,
    Sort,
    Wiener,
)
from startorch.tensor import Normal, Uniform

if TYPE_CHECKING:
    from startorch.core import Generator

AR = AutoRegressive(
    value=Normal(), coefficient=Uniform(-1.0, 1.0), noise=Normal(), order=2, max_abs_value=5.0
)
GENERATORS = [
    AR,
    Cat([Uniform(), Normal()], changepoints=[0]),
    Constant(Uniform()),
    Cumsum(Uniform()),
    Markov(torch.ones(3, 3)),
    Periodic(Uniform(), period=3),
    Sort(Uniform()),
    Wiener(),
]


@pytest.mark.parametrize("generator", [Arange(), *GENERATORS], ids=lambda g: type(g).__name__)
@pytest.mark.parametrize("size", [(4, 12), (2, 7, 3), (2, 5, 3, 2), (0, 4), (2, 0)])
def test_sequence_generate_shape(generator: Generator, size: tuple[int, ...]) -> None:
    assert generator.generate(size).shape == size


@pytest.mark.parametrize("generator", GENERATORS, ids=lambda g: type(g).__name__)
def test_sequence_generate_same_random_seed(generator: Generator) -> None:
    assert torch.equal(
        generator.generate((4, 12), rng=make_torch_generator(1)),
        generator.generate((4, 12), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("generator", GENERATORS, ids=lambda g: type(g).__name__)
def test_sequence_generate_different_random_seeds(generator: Generator) -> None:
    assert not torch.equal(
        generator.generate((4, 12), rng=make_torch_generator(1)),
        generator.generate((4, 12), rng=make_torch_generator(2)),
    )


@pytest.mark.parametrize("generator", [Arange(), *GENERATORS], ids=lambda g: type(g).__name__)
def test_sequence_generate_one_dimension(generator: Generator) -> None:
    with pytest.raises(ValueError, match=r"at least 2 dimension"):
        generator.generate((4,))
