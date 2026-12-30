from __future__ import annotations

import pytest
import torch

from startorch.sequence import Cat
from startorch.tensor import Integer

#########################
#     Tests for Cat     #
#########################


@pytest.mark.parametrize(
    ("changepoints", "values"),
    [
        ([1, 3], [0.0, 1.0, 1.0, 2.0]),
        ([-1, 10], [1.0, 1.0, 1.0, 1.0]),
        ([3, 1], [0.0, 0.0, 0.0, 2.0]),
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


def test_cat_incorrect_number_of_changepoints() -> None:
    with pytest.raises(ValueError, match=r"The number of change points has to be"):
        Cat([0.0, 1.0], changepoints=[])
