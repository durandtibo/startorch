from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory import OBJECT_TARGET
from coola.random import make_torch_generator

from startorch.tensor import Multinomial, TensorGenerator

if TYPE_CHECKING:
    from collections.abc import Callable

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


def test_multinomial_make_uniform_weights() -> None:
    assert repr(Multinomial.make_uniform_weights(3)) == (
        "Multinomial(weights=tensor([1., 1., 1.]))"
    )


def test_multinomial_make_linear_weights() -> None:
    assert repr(Multinomial.make_linear_weights(3)) == ("Multinomial(weights=tensor([3., 2., 1.]))")


def test_multinomial_make_exp_weights() -> None:
    assert repr(Multinomial.make_exp_weights(3, scale=1.0)) == (
        "Multinomial(weights=tensor([1.0000, 0.3679, 0.1353]))"
    )


@pytest.mark.parametrize(
    "factory",
    [
        Multinomial.make_uniform_weights,
        Multinomial.make_linear_weights,
        Multinomial.make_exp_weights,
    ],
)
def test_multinomial_factory_incorrect_num_categories(factory: Callable) -> None:
    with pytest.raises(ValueError, match=r"num_categories must be greater than or equal to 1"):
        factory(0)


def test_multinomial_make_exp_weights_not_finite_scale() -> None:
    with pytest.raises(ValueError, match=r"scale must be finite"):
        Multinomial.make_exp_weights(3, scale=math.nan)


@pytest.mark.parametrize(
    "name", ["make_uniform_weights", "make_linear_weights", "make_exp_weights"]
)
def test_multinomial_resolve_factory_config(name: str) -> None:
    generator = TensorGenerator.resolve(
        {OBJECT_TARGET: f"startorch.tensor.Multinomial.{name}", "num_categories": 3}
    )
    assert isinstance(generator, Multinomial)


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
