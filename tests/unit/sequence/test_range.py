from __future__ import annotations

import torch

from startorch.sequence import Arange

############################
#     Tests for Arange     #
############################


def test_arange_generate() -> None:
    assert torch.equal(Arange().generate((2, 3)), torch.tensor([[0, 1, 2], [0, 1, 2]]))


def test_arange_generate_feature() -> None:
    assert torch.equal(Arange().generate((1, 2, 2)), torch.tensor([[[0, 0], [1, 1]]]))


def test_arange_generate_output_can_be_modified() -> None:
    values = Arange().generate((2, 3))
    values[0, 0] = 5
    assert values[1, 0] == 0
