from __future__ import annotations

from unittest.mock import Mock, patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.utils.mask import circulant, mask_square_matrix

########################################
#     Tests for mask_square_matrix     #
########################################


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_mask_square_matrix_long(n: int) -> None:
    matrix = mask_square_matrix(matrix=torch.arange(25).view(5, 5).add(1), n=n)
    assert matrix.dtype == torch.long
    assert matrix.shape == (5, 5)
    assert objects_are_equal(matrix.eq(0).sum(dim=0), torch.full((5,), fill_value=n))
    assert objects_are_equal(matrix.eq(0).sum(dim=1), torch.full((5,), fill_value=n))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_mask_square_matrix_float(n: int) -> None:
    matrix = mask_square_matrix(matrix=torch.arange(25, dtype=torch.float).view(5, 5).add(1), n=n)
    assert matrix.dtype == torch.float
    assert matrix.shape == (5, 5)
    assert objects_are_equal(matrix.eq(0).sum(dim=0), torch.full((5,), fill_value=n))
    assert objects_are_equal(matrix.eq(0).sum(dim=1), torch.full((5,), fill_value=n))


def test_mask_square_matrix_mask_value() -> None:
    mock = Mock(return_value=torch.tensor([3, 0, 1, 4, 2]))
    with patch("startorch.utils.mask.torch.randperm", mock):
        tensor = mask_square_matrix(matrix=torch.arange(25).view(5, 5).add(1), n=2, mask_value=-1)
        assert objects_are_equal(
            tensor,
            torch.tensor(
                [
                    [-1, 2, 3, -1, 5],
                    [6, -1, -1, 9, 10],
                    [11, 12, -1, 14, -1],
                    [16, -1, 18, -1, 20],
                    [-1, 22, 23, 24, -1],
                ]
            ),
        )


def test_mask_square_matrix_incorrect_dims() -> None:
    with pytest.raises(
        ValueError, match=r"Expected a 2D tensor but received a tensor with 1 dimensions"
    ):
        mask_square_matrix(torch.ones(5), n=1)


def test_mask_square_matrix_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a square matrix but received"):
        mask_square_matrix(torch.ones(5, 4), n=1)


@pytest.mark.parametrize("n", [-1, 6])
def test_mask_square_matrix_incorrect_n(n: int) -> None:
    with pytest.raises(ValueError, match=r"Incorrect number of values to mask:"):
        mask_square_matrix(torch.ones(5, 5), n=n)


def test_mask_square_matrix_same_random_seed() -> None:
    matrix = torch.arange(25).view(5, 5).add(1)
    assert objects_are_equal(
        mask_square_matrix(matrix, n=2, rng=make_torch_generator(1)),
        mask_square_matrix(matrix, n=2, rng=make_torch_generator(1)),
    )


def test_mask_square_matrix_different_random_seeds() -> None:
    matrix = torch.arange(25).view(5, 5).add(1)
    assert not objects_are_equal(
        mask_square_matrix(matrix, n=2, rng=make_torch_generator(1)),
        mask_square_matrix(matrix, n=2, rng=make_torch_generator(2)),
    )


###############################
#     Tests for circulant     #
###############################


def test_circulant_dim_1() -> None:
    assert objects_are_equal(circulant(torch.tensor([1])), torch.tensor([[1]]))


def test_circulant_dim_2() -> None:
    assert objects_are_equal(circulant(torch.tensor([1, 2])), torch.tensor([[1, 2], [2, 1]]))


def test_circulant_dim_4() -> None:
    assert objects_are_equal(
        circulant(torch.tensor([1, 2, 3, 0])),
        torch.tensor([[1, 2, 3, 0], [0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1]]),
    )


def test_circulant_long() -> None:
    assert objects_are_equal(
        circulant(torch.tensor([1, 2, 3, 0])),
        torch.tensor([[1, 2, 3, 0], [0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1]]),
    )


def test_circulant_float() -> None:
    assert objects_are_equal(
        circulant(torch.tensor([1.0, 2.0, 3.0, 0.0])),
        torch.tensor(
            [[1.0, 2.0, 3.0, 0.0], [0.0, 1.0, 2.0, 3.0], [3.0, 0.0, 1.0, 2.0], [2.0, 3.0, 0.0, 1.0]]
        ),
    )


def test_circulant_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a vector but received a 2-d tensor"):
        circulant(torch.tensor([[1, 2]]))


def test_circulant_empty() -> None:
    assert torch.equal(circulant(torch.arange(0)), torch.empty(0, 0, dtype=torch.long))
