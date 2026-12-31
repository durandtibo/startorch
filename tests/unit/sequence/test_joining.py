from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from startorch.sequence import Cat
from startorch.tensor import Integer, Uniform

if TYPE_CHECKING:
    from startorch.core import Generator

#########################
#     Tests for Cat     #
#########################


@pytest.mark.parametrize(
    ("changepoints", "values"),
    [
        ([1, 3], [0.0, 1.0, 1.0, 2.0]),
        ([0, 4], [1.0, 1.0, 1.0, 1.0]),
        ([2, 2], [0.0, 0.0, 2.0, 2.0]),
    ],
)
def test_cat_generate(changepoints: list[int], values: list[float]) -> None:
    generator = Cat([0.0, 1.0, 2.0], changepoints=changepoints)
    assert torch.equal(generator.generate((1, 4)), torch.tensor([values]))


def test_cat_generate_one_generator() -> None:
    assert torch.equal(Cat([1.0], changepoints=[]).generate((1, 2)), torch.tensor([[1.0, 1.0]]))


def test_cat_generate_sampled_changepoint() -> None:
    generator = Cat([0.0, 1.0], changepoints=[Integer(2, 3)])
    assert torch.equal(generator.generate((1, 4)), torch.tensor([[0.0, 0.0, 1.0, 1.0]]))


@pytest.mark.parametrize("changepoints", [[0, 10], [5, 5]])
def test_cat_changepoint_outside_range(changepoints: list[int]) -> None:
    generator = Cat([0.0, 1.0, 2.0], changepoints=changepoints)
    with pytest.raises(ValueError, match=r"A change point has to be in"):
        generator.generate((1, 4))


@pytest.mark.parametrize("changepoints", [[5, 2], [5, Integer(0, 3), 2]])
def test_cat_decreasing_constant_changepoints(changepoints: list) -> None:
    generators = [float(i) for i in range(len(changepoints) + 1)]
    with pytest.raises(ValueError, match=r"The change points cannot decrease"):
        Cat(generators, changepoints=changepoints)


def test_cat_decreasing_sampled_changepoints() -> None:
    generator = Cat([0.0, 1.0, 2.0], changepoints=[3, Integer(1, 2)])
    with pytest.raises(ValueError, match=r"A change point has to be in"):
        generator.generate((1, 4))


def test_cat_incorrect_number_of_changepoints() -> None:
    with pytest.raises(ValueError, match=r"The number of change points has to be"):
        Cat([0.0, 1.0], changepoints=[])


def test_cat_negative_constant_changepoint() -> None:
    with pytest.raises(ValueError, match=r"`changepoints` values have to be greater or equal to 0"):
        Cat([1.0, 2.0], [-5])


@pytest.mark.parametrize("point", [Integer(-5, -4), Uniform(1.2, 1.8)])
def test_cat_incorrect_sampled_changepoint(point: Generator) -> None:
    generator = Cat([1.0, 2.0], [point])
    with pytest.raises(ValueError, match=r"All the `changepoints` values have to be"):
        generator.generate((2, 4))
