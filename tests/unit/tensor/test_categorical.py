from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.tensor import Multinomial

#################################
#     Tests for Multinomial     #
#################################


@pytest.mark.parametrize("size", [(4,), (2, 3), (0, 3)])
def test_multinomial_generate_shape(size: tuple[int, ...]) -> None:
    assert Multinomial(torch.ones(5)).generate(size).shape == size


def test_multinomial_generate_values() -> None:
    values = Multinomial([0.0, 1.0, 0.0]).generate((5,))
    assert torch.equal(values, torch.tensor([1, 1, 1, 1, 1]))


def test_multinomial_generate_same_random_seed() -> None:
    generator = Multinomial(torch.ones(5))
    assert torch.equal(
        generator.generate((12,), rng=make_torch_generator(1)),
        generator.generate((12,), rng=make_torch_generator(1)),
    )


def test_multinomial_generate_different_random_seeds() -> None:
    generator = Multinomial(torch.ones(5))
    assert not torch.equal(
        generator.generate((12,), rng=make_torch_generator(1)),
        generator.generate((12,), rng=make_torch_generator(2)),
    )


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_multinomial_not_finite_weights(value: float) -> None:
    with pytest.raises(ValueError, match=r"The weights have to be finite"):
        Multinomial(torch.tensor([1.0, value]))


def test_multinomial_does_not_share_data() -> None:
    weights = torch.tensor([1.0, 0.0])
    generator = Multinomial(weights)
    weights[0] = 0.0
    weights[1] = 1.0
    assert objects_are_equal(generator.generate((3,)), torch.tensor([0, 0, 0]))


@pytest.mark.parametrize("weights", [torch.ones(4, 5), 1.0])
def test_multinomial_incorrect_weights_dimensions(weights: object) -> None:
    with pytest.raises(ValueError, match=r"`weights` has to be a 1D tensor"):
        Multinomial(weights)


@pytest.mark.parametrize("weights", [[], [-1.0, 2.0], [0.0, 0.0]])
def test_multinomial_incorrect_weights(weights: list[float]) -> None:
    with pytest.raises(ValueError, match=r"The weights have to be finite, non-negative"):
        Multinomial(weights)


def test_multinomial_generate_never_samples_zero_weight() -> None:
    values = Multinomial([1.0, 0.0, 1.0]).generate((1000,), rng=make_torch_generator(1))
    assert values.unique().tolist() == [0, 2]
