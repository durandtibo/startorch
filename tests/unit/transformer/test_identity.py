from __future__ import annotations

import torch

from startorch.transformer import Identity

##############################
#     Tests for Identity     #
##############################


def test_identity_transform_copy() -> None:
    tensor = torch.ones(2)
    assert Identity().transform(tensor) is not tensor


def test_identity_transform_no_copy() -> None:
    tensor = torch.ones(2)
    assert Identity(copy=False).transform(tensor) is tensor
