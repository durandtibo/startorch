from __future__ import annotations

import torch

from startorch.sequence import Constant
from startorch.tensor import Uniform

##############################
#     Tests for Constant     #
##############################


def test_constant_generate() -> None:
    values = Constant(Uniform()).generate((4, 6, 2))
    assert torch.equal(values, values[:, :1].expand(4, 6, 2))


def test_constant_generate_number() -> None:
    assert torch.equal(Constant(2.0).generate((1, 3)), torch.tensor([[2.0, 2.0, 2.0]]))
