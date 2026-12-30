from __future__ import annotations

import torch

from startorch.transformer.example import Identity

##############################
#     Tests for Identity     #
##############################


def test_identity_transform_copy() -> None:
    data = {"a": torch.ones(1)}
    assert Identity().transform(data)["a"] is not data["a"]


def test_identity_transform_no_copy() -> None:
    data = {"a": torch.ones(1)}
    assert Identity(copy=False).transform(data) is data
