from __future__ import annotations

import math

import pytest
import torch

from startorch.transformer import MaskSquare, Normalize
from startorch.utils.seed import get_torch_generator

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
    values = MaskSquare(num_mask=2).transform(torch.ones(5, 5), rng=get_torch_generator(1))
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
