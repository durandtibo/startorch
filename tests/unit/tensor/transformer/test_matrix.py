from __future__ import annotations

import torch

from startorch.tensor.transformer import MaskSquare, Normalize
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
