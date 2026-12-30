from __future__ import annotations

import torch

from startorch.transformer.example import Identity

##############################
#     Tests for Identity     #
##############################


def test_identity_transform() -> None:
    data = {"a": torch.ones(1)}
    assert Identity().transform(data)["a"] is data["a"]


def test_identity_transform_new_dict() -> None:
    data = {"a": torch.ones(1)}
    Identity().transform(data)["b"] = torch.ones(1)
    assert list(data) == ["a"]
