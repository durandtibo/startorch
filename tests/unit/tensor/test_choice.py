from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.core import Full
from startorch.tensor import Choice, Normal, Shaped, Uniform

############################
#     Tests for Choice     #
############################


@pytest.mark.parametrize("size", [(8,), (8, 3), (8, 3, 2), (0, 3)])
def test_choice_generate_shape(size: tuple[int, ...]) -> None:
    assert Choice([Uniform(), Normal()]).generate(size).shape == size


def test_choice_generate_per_example() -> None:
    values = Choice([Full(0.0), Full(1.0)]).generate((100, 3), rng=make_torch_generator(1))
    assert torch.equal(values.sum(dim=1).unique(), torch.tensor([0.0, 3.0]))


def test_choice_generate_single_generator() -> None:
    assert torch.equal(Choice([Full(2.0)]).generate((3,)), torch.tensor([2.0, 2.0, 2.0]))


def test_choice_generate_generator_without_row() -> None:
    generator = Choice([Full(0.0), Full(1.0)], weights=[1.0, 0.0])
    assert torch.equal(generator.generate((3,)), torch.tensor([0.0, 0.0, 0.0]))


def test_choice_generate_promotes_dtype() -> None:
    generator = Choice([Full(1), Full(0.5)])
    values = generator.generate((100,), rng=make_torch_generator(1))
    assert torch.equal(values.unique(), torch.tensor([0.5, 1.0]))


def test_choice_generate_dtype_of_generator_without_row() -> None:
    generator = Choice([Full(1), Full(0.5)], weights=[1.0, 0.0])
    assert generator.generate((2,)).dtype == torch.float32


def test_choice_generate_empty_batch_dtype() -> None:
    assert Choice([Full(1)]).generate((0, 2)).dtype == torch.long


def test_choice_generate_different_trailing_shapes() -> None:
    generator = Choice([Full(1.0), Shaped(Full(1.0), feature_size=3)], weights=[1.0, 0.0])
    with pytest.raises(ValueError, match=r"different trailing shapes"):
        generator.generate((2,))


def test_choice_generate_same_random_seed() -> None:
    generator = Choice([Uniform(), Normal()])
    assert torch.equal(
        generator.generate((8, 3), rng=make_torch_generator(1)),
        generator.generate((8, 3), rng=make_torch_generator(1)),
    )


def test_choice_generate_empty_size() -> None:
    with pytest.raises(ValueError, match=r"`size` has to have at least 1 dimension"):
        Choice([Uniform()]).generate(())


def test_choice_empty() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Choice([])


def test_choice_incorrect_weights() -> None:
    with pytest.raises(ValueError, match=r"Expected 1 weights"):
        Choice([Uniform()], weights=[1.0, 1.0])


def test_choice_does_not_share_weights() -> None:
    weights = torch.tensor([1.0, 0.0])
    generator = Choice([0.0, 1.0], weights=weights)
    weights[0] = 0.0
    weights[1] = 1.0
    assert "1., 0." in repr(generator)
