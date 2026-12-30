from __future__ import annotations

import torch

from startorch.transformer import Identity

##############################
#     Tests for Identity     #
##############################


def test_identity_transform() -> None:
    assert torch.equal(Identity().transform(torch.ones(2)), torch.ones(2))


def test_identity_transform_copy() -> None:
    tensor = torch.ones(2)
    Identity().transform(tensor).fill_(2.0)
    assert torch.equal(tensor, torch.ones(2))
