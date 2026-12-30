from __future__ import annotations

import pytest
import torch

from startorch.tensor import Multinomial
from startorch.utils.seed import get_torch_generator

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
        generator.generate((12,), rng=get_torch_generator(1)),
        generator.generate((12,), rng=get_torch_generator(1)),
    )


def test_multinomial_generate_different_random_seeds() -> None:
    generator = Multinomial(torch.ones(5))
    assert not torch.equal(
        generator.generate((12,), rng=get_torch_generator(1)),
        generator.generate((12,), rng=get_torch_generator(2)),
    )


def test_multinomial_create_uniform_weights() -> None:
    assert repr(Multinomial.create_uniform_weights(3)) == (
        "Multinomial(\n  (weights): tensor([1., 1., 1.])\n)"
    )


def test_multinomial_create_linear_weights() -> None:
    assert repr(Multinomial.create_linear_weights(3)) == (
        "Multinomial(\n  (weights): tensor([3., 2., 1.])\n)"
    )


def test_multinomial_create_exp_weights() -> None:
    assert repr(Multinomial.create_exp_weights(3, scale=1.0)) == (
        "Multinomial(\n  (weights): tensor([1.0000, 0.3679, 0.1353])\n)"
    )
