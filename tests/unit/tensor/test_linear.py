from __future__ import annotations

import torch

from startorch.sequence import Arange
from startorch.tensor import Linear

############################
#     Tests for Linear     #
############################


def test_linear_generate() -> None:
    generator = Linear(value=Arange(), slope=2.0, intercept=1.0)
    assert torch.equal(generator.generate((1, 3)), torch.tensor([[1.0, 3.0, 5.0]]))
