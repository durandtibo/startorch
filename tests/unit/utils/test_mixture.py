from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.utils.mixture import combine_rows, rescale_weights, sample_rows, to_probabilities

#####################################
#     Tests for rescale_weights     #
#####################################


def test_rescale_weights_finite_sum() -> None:
    weights = torch.tensor([1.0, 3.0])
    assert rescale_weights(weights) is weights


def test_rescale_weights_overflowing_sum() -> None:
    assert rescale_weights(torch.tensor([3e38, 1.5e38])).equal(torch.tensor([1.0, 0.5]))


def test_rescale_weights_overflowing_sum_of_one_row() -> None:
    weights = torch.tensor([[3e38, 3e38], [1.0, 3.0]])
    assert rescale_weights(weights).allclose(torch.tensor([[1.0, 1.0], [1 / 3, 1.0]]))


def test_to_probabilities_large_weights() -> None:
    assert to_probabilities([3e38, 3e38]).equal(torch.tensor([0.5, 0.5]))


######################################
#     Tests for to_probabilities     #
######################################


def test_to_probabilities() -> None:
    assert objects_are_equal(to_probabilities([1, 3], 2), torch.tensor([0.25, 0.75]))


def test_to_probabilities_none() -> None:
    assert objects_are_equal(to_probabilities(None, 4), torch.full((4,), 0.25))


def test_to_probabilities_does_not_share_data() -> None:
    weights = torch.tensor([1.0])
    probabilities = to_probabilities(weights, 1)
    weights[0] = 2.0
    assert objects_are_equal(probabilities, torch.tensor([1.0]))


@pytest.mark.parametrize("weights", [[1.0], [1.0, 1.0, 1.0], [[1.0, 1.0]]])
def test_to_probabilities_incorrect_shape(weights: list) -> None:
    with pytest.raises(ValueError, match=r"Expected 2 weights"):
        to_probabilities(weights, 2)


def test_to_probabilities_2d() -> None:
    assert objects_are_equal(
        to_probabilities(torch.tensor([[1.0, 3.0], [2.0, 2.0]])),
        torch.tensor([[0.25, 0.75], [0.5, 0.5]]),
    )


def test_to_probabilities_no_rows() -> None:
    assert to_probabilities(torch.ones(0, 3)).shape == (0, 3)


def test_to_probabilities_missing_num() -> None:
    with pytest.raises(ValueError, match=r"`num` is required"):
        to_probabilities(None)


@pytest.mark.parametrize("weights", [1.0, [], [[1.0, 1.0], [0.0, 0.0]], [float("inf"), 1.0]])
def test_to_probabilities_incorrect_weights_any_shape(weights: object) -> None:
    with pytest.raises(ValueError, match=r"The weights have to be finite"):
        to_probabilities(weights)


def test_to_probabilities_name() -> None:
    with pytest.raises(ValueError, match=r"The init have to be finite"):
        to_probabilities([-1.0], name="init")


@pytest.mark.parametrize("weights", [[-1.0, 2.0], [0.0, 0.0], [float("nan"), 1.0]])
def test_to_probabilities_incorrect_values(weights: list) -> None:
    with pytest.raises(ValueError, match=r"The weights have to be finite"):
        to_probabilities(weights, 2)


#################################
#     Tests for sample_rows     #
#################################


def test_sample_rows() -> None:
    assert objects_are_equal(
        sample_rows(torch.tensor([0.0, 1.0]), 3),
        [torch.empty(0, dtype=torch.long), torch.tensor([0, 1, 2])],
    )


def test_sample_rows_zero_rows() -> None:
    assert objects_are_equal(
        sample_rows(torch.tensor([0.5, 0.5]), 0),
        [torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)],
    )


def test_sample_rows_partition() -> None:
    rows = sample_rows(torch.tensor([0.5, 0.5]), 20, rng=make_torch_generator(1))
    assert objects_are_equal(torch.cat(rows).sort().values, torch.arange(20))


def test_sample_rows_same_seed() -> None:
    probabilities = torch.tensor([0.5, 0.5])
    assert objects_are_equal(
        sample_rows(probabilities, 20, rng=make_torch_generator(1)),
        sample_rows(probabilities, 20, rng=make_torch_generator(1)),
    )


##################################
#     Tests for combine_rows     #
##################################


def test_combine_rows() -> None:
    assert objects_are_equal(
        combine_rows(
            [torch.tensor([1]), torch.tensor([0, 2])],
            [torch.tensor([[5, 5]]), torch.tensor([[7, 7], [8, 8]])],
        ),
        torch.tensor([[7, 7], [5, 5], [8, 8]]),
    )


def test_combine_rows_promotes_dtype_of_empty_piece() -> None:
    assert objects_are_equal(
        combine_rows(
            [torch.tensor([0]), torch.empty(0, dtype=torch.long)],
            [torch.tensor([1]), torch.zeros(0)],
        ),
        torch.tensor([1.0]),
    )


def test_combine_rows_different_shapes() -> None:
    with pytest.raises(ValueError, match=r"different trailing shapes"):
        combine_rows(
            [torch.tensor([0]), torch.empty(0, dtype=torch.long)],
            [torch.zeros(1, 2), torch.zeros(0, 3)],
        )
