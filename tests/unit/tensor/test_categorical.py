from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory import OBJECT_TARGET
from coola.random import make_torch_generator

from startorch.tensor import Multinomial, TensorGenerator
from startorch.tensor.categorical import _prepare_probabilities

if TYPE_CHECKING:
    from collections.abc import Callable

if TYPE_CHECKING:
    from collections.abc import Sequence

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
        "Multinomial(\n  (weights): tensor([1., 1., 1.])\n)"
    )


def test_multinomial_make_linear_weights() -> None:
    assert repr(Multinomial.make_linear_weights(3)) == (
        "Multinomial(\n  (weights): tensor([3., 2., 1.])\n)"
    )


def test_multinomial_make_exp_weights() -> None:
    assert repr(Multinomial.make_exp_weights(3, scale=1.0)) == (
        "Multinomial(\n  (weights): tensor([1.0000, 0.3679, 0.1353])\n)"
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
    with pytest.raises(ValueError, match=r"All the `weights` values have to be finite"):
        Multinomial(torch.tensor([1.0, value]))


def test_multinomial_does_not_share_data() -> None:
    weights = torch.tensor([1.0, 0.0])
    generator = Multinomial(weights)
    weights[0] = 0.0
    weights[1] = 1.0
    assert objects_are_equal(generator.generate((3,)), torch.tensor([0, 0, 0]))


############################################
#     Tests for _prepare_probabilities     #
############################################


@pytest.mark.parametrize(
    ("weights", "probabilities"),
    [
        (torch.ones(1), torch.ones(1)),
        (torch.ones(2), 0.5 * torch.ones(2)),
        (torch.ones(4), 0.25 * torch.ones(4)),
        (torch.ones(8), 0.125 * torch.ones(8)),
        (0.1 * torch.ones(4), 0.25 * torch.ones(4)),
        (
            torch.tensor([1, 2, 4, 7], dtype=torch.float),
            torch.tensor(
                [0.07142857142857142, 0.14285714285714285, 0.2857142857142857, 0.5],
                dtype=torch.float,
            ),
        ),
        ((1, 1, 1, 1), 0.25 * torch.ones(4)),
        ([1, 1, 1, 1], 0.25 * torch.ones(4)),
        ([2.0, 2.0, 2.0, 2.0], 0.25 * torch.ones(4)),
    ],
)
def test_prepare_probabilities(
    weights: torch.Tensor | Sequence, probabilities: torch.Tensor
) -> None:
    assert torch.allclose(_prepare_probabilities(weights), probabilities)


def test_prepare_probabilities_incorrect_weights_dimensions() -> None:
    with pytest.raises(ValueError, match=r"weights has to be a 1D tensor"):
        _prepare_probabilities(torch.ones(4, 5))


def test_prepare_probabilities_incorrect_weights_not_positive() -> None:
    with pytest.raises(ValueError, match=r"The values in weights have to be positive"):
        _prepare_probabilities(torch.tensor([-1, 2, 4, 7], dtype=torch.float))


def test_prepare_probabilities_incorrect_weights_sum_zero() -> None:
    with pytest.raises(ValueError, match=r"The sum of the weights has to be greater than 0"):
        _prepare_probabilities(torch.zeros(5))
