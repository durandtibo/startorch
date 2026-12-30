from __future__ import annotations

import torch

from startorch.sequence import Cumsum

############################
#     Tests for Cumsum     #
############################


def test_cumsum_generate() -> None:
    assert torch.equal(Cumsum(2.0).generate((1, 3)), torch.tensor([[2.0, 4.0, 6.0]]))
