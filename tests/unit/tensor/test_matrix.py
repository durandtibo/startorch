from __future__ import annotations

import pytest
import torch

from startorch.tensor import Eye, Permutation
from startorch.tensor.matrix import _validate_square_size
from startorch.utils.seed import get_torch_generator

#########################
#     Tests for Eye     #
#########################


@pytest.mark.parametrize("size", [(3, 3), (2, 3, 3), (0, 0)])
def test_eye_generate_shape(size: tuple[int, ...]) -> None:
    assert Eye().generate(size).shape == size


def test_eye_generate() -> None:
    assert torch.equal(Eye().generate((2, 2)), torch.tensor([[1.0, 0.0], [0.0, 1.0]]))


#################################
#     Tests for Permutation     #
#################################


@pytest.mark.parametrize("size", [(5, 5), (2, 5, 5)])
def test_permutation_generate_is_a_permutation(size: tuple[int, ...]) -> None:
    values = Permutation().generate(size, rng=get_torch_generator(1))
    assert torch.equal(values.sum(dim=-1) * values.sum(dim=-2), torch.ones(size[:-1]))


###########################################
#     Tests for _validate_square_size     #
###########################################


def test_check_square_size_valid() -> None:
    _validate_square_size((2, 3, 3))


@pytest.mark.parametrize("size", [(3,), (2, 3)])
def test_check_square_size_invalid(size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"size has to be \(\*, n, n\)"):
        _validate_square_size(size)
