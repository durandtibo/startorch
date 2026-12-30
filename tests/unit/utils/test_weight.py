from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from torch import Tensor

from startorch.tensor import Normal, Uniform
from startorch.utils.weight import (
    GENERATOR,
    WEIGHT,
    prepare_probabilities,
    prepare_weighted_generators,
    prepare_weights,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

###########################################
#     Tests for prepare_probabilities     #
###########################################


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
def test_prepare_probabilities(weights: Tensor | Sequence, probabilities: Tensor) -> None:
    assert torch.allclose(prepare_probabilities(weights), probabilities)


def test_prepare_probabilities_incorrect_weights_dimensions() -> None:
    with pytest.raises(ValueError, match=r"weights has to be a 1D tensor"):
        prepare_probabilities(torch.ones(4, 5))


def test_prepare_probabilities_incorrect_weights_not_positive() -> None:
    with pytest.raises(ValueError, match=r"The values in weights have to be positive"):
        prepare_probabilities(torch.tensor([-1, 2, 4, 7], dtype=torch.float))


def test_prepare_probabilities_incorrect_weights_sum_zero() -> None:
    with pytest.raises(ValueError, match=r"The sum of the weights has to be greater than 0"):
        prepare_probabilities(torch.zeros(5))


#################################################
#     Tests for prepare_weighted_generators     #
#################################################


@pytest.mark.parametrize(
    "generators",
    [
        (
            {WEIGHT: 2.0, GENERATOR: Uniform()},
            {WEIGHT: 1.0, GENERATOR: Normal()},
        ),
        [
            {WEIGHT: 2.0, GENERATOR: Uniform()},
            {WEIGHT: 1.0, GENERATOR: Normal()},
        ],
        (
            {WEIGHT: 2.0, GENERATOR: Uniform()},
            {GENERATOR: Normal()},
        ),
    ],
)
def test_prepare_weighted_generators_2_generators(generators: Sequence[dict]) -> None:
    generators, weights = prepare_weighted_generators(generators)
    assert len(generators) == 2
    assert isinstance(generators[0], Uniform)
    assert isinstance(generators[1], Normal)
    assert weights == (2.0, 1.0)


def test_prepare_weighted_generators_missing_weight() -> None:
    _generators, weights = prepare_weighted_generators(
        ({GENERATOR: Uniform()}, {GENERATOR: Normal()})
    )
    assert weights == (1.0, 1.0)


def test_prepare_weighted_generators_empty() -> None:
    generators, weights = prepare_weighted_generators([])
    assert generators == ()
    assert weights == ()


#####################################
#     Tests for prepare_weights     #
#####################################


def test_prepare_weights_none() -> None:
    assert torch.equal(prepare_weights(None, 3), torch.tensor([1.0, 1.0, 1.0]))


def test_prepare_weights_values() -> None:
    assert torch.equal(prepare_weights([1, 0, 2], 3), torch.tensor([1.0, 0.0, 2.0]))


def test_prepare_weights_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected 2 weights"):
        prepare_weights([1.0], 2)


@pytest.mark.parametrize(
    "weights", [[-1.0, 2.0], [float("nan"), 1.0], [float("inf"), 1.0], [0.0, 0.0]]
)
def test_prepare_weights_incorrect_values(weights: list[float]) -> None:
    with pytest.raises(ValueError, match=r"The weights have to be finite"):
        prepare_weights(weights, 2)
