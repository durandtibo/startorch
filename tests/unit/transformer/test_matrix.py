from __future__ import annotations

import math
from unittest.mock import Mock, patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.transformer import MaskSquare, Normalize
from startorch.transformer.matrix import _circulant, _mask_square_matrix

###############################
#     Tests for Normalize     #
###############################


def test_normalize_transform() -> None:
    values = Normalize().transform(torch.tensor([[1.0, 3.0]]))
    assert torch.equal(values, torch.tensor([[0.25, 0.75]]))


def test_normalize_transform_p2() -> None:
    values = Normalize(p=2.0, dim=0).transform(torch.tensor([[3.0], [4.0]]))
    assert torch.allclose(values, torch.tensor([[0.6], [0.8]]))


################################
#     Tests for MaskSquare     #
################################


def test_mask_square_transform() -> None:
    values = MaskSquare(num_mask=2).transform(torch.ones(5, 5), rng=make_torch_generator(1))
    assert torch.equal(values.sum(dim=1), torch.full((5,), 3.0))


@pytest.mark.parametrize("p", [0.0, -1.0, math.nan])
def test_normalize_incorrect_p(p: float) -> None:
    with pytest.raises(ValueError, match=r"p must be greater than 0"):
        Normalize(p=p)


def test_normalize_incorrect_dim() -> None:
    with pytest.raises(TypeError, match=r"dim must be an int"):
        Normalize(dim=1.5)


def test_mask_square_negative_num_mask() -> None:
    with pytest.raises(ValueError, match=r"num_mask must be greater than or equal to 0"):
        MaskSquare(-1)


#########################################
#     Tests for _mask_square_matrix     #
#########################################


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_mask_square_matrix_long(n: int) -> None:
    matrix = _mask_square_matrix(matrix=torch.arange(25).view(5, 5).add(1), n=n)
    assert matrix.dtype == torch.long
    assert matrix.shape == (5, 5)
    assert objects_are_equal(matrix.eq(0).sum(dim=0), torch.full((5,), fill_value=n))
    assert objects_are_equal(matrix.eq(0).sum(dim=1), torch.full((5,), fill_value=n))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_mask_square_matrix_float(n: int) -> None:
    matrix = _mask_square_matrix(matrix=torch.arange(25, dtype=torch.float).view(5, 5).add(1), n=n)
    assert matrix.dtype == torch.float
    assert matrix.shape == (5, 5)
    assert objects_are_equal(matrix.eq(0).sum(dim=0), torch.full((5,), fill_value=n))
    assert objects_are_equal(matrix.eq(0).sum(dim=1), torch.full((5,), fill_value=n))


def test_mask_square_matrix_mask_value() -> None:
    mock = Mock(return_value=torch.tensor([3, 0, 1, 4, 2]))
    with patch("startorch.transformer.matrix.torch.randperm", mock):
        tensor = _mask_square_matrix(matrix=torch.arange(25).view(5, 5).add(1), n=2, mask_value=-1)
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
        _mask_square_matrix(torch.ones(5), n=1)


def test_mask_square_matrix_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a square matrix but received"):
        _mask_square_matrix(torch.ones(5, 4), n=1)


@pytest.mark.parametrize("n", [-1, 6])
def test_mask_square_matrix_incorrect_n(n: int) -> None:
    with pytest.raises(ValueError, match=r"Incorrect number of values to mask:"):
        _mask_square_matrix(torch.ones(5, 5), n=n)


def test_mask_square_matrix_same_random_seed() -> None:
    matrix = torch.arange(25).view(5, 5).add(1)
    assert objects_are_equal(
        _mask_square_matrix(matrix, n=2, rng=make_torch_generator(1)),
        _mask_square_matrix(matrix, n=2, rng=make_torch_generator(1)),
    )


def test_mask_square_matrix_different_random_seeds() -> None:
    matrix = torch.arange(25).view(5, 5).add(1)
    assert not objects_are_equal(
        _mask_square_matrix(matrix, n=2, rng=make_torch_generator(1)),
        _mask_square_matrix(matrix, n=2, rng=make_torch_generator(2)),
    )


################################
#     Tests for _circulant     #
################################


def test_circulant_dim_1() -> None:
    assert objects_are_equal(_circulant(torch.tensor([1])), torch.tensor([[1]]))


def test_circulant_dim_2() -> None:
    assert objects_are_equal(_circulant(torch.tensor([1, 2])), torch.tensor([[1, 2], [2, 1]]))


def test_circulant_dim_4() -> None:
    assert objects_are_equal(
        _circulant(torch.tensor([1, 2, 3, 0])),
        torch.tensor([[1, 2, 3, 0], [0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1]]),
    )


def test_circulant_long() -> None:
    assert objects_are_equal(
        _circulant(torch.tensor([1, 2, 3, 0])),
        torch.tensor([[1, 2, 3, 0], [0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1]]),
    )


def test_circulant_float() -> None:
    assert objects_are_equal(
        _circulant(torch.tensor([1.0, 2.0, 3.0, 0.0])),
        torch.tensor(
            [[1.0, 2.0, 3.0, 0.0], [0.0, 1.0, 2.0, 3.0], [3.0, 0.0, 1.0, 2.0], [2.0, 3.0, 0.0, 1.0]]
        ),
    )


def test_circulant_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a vector but received a 2-d tensor"):
        _circulant(torch.tensor([[1, 2]]))


def test_circulant_empty() -> None:
    assert torch.equal(_circulant(torch.arange(0)), torch.empty(0, 0, dtype=torch.long))
