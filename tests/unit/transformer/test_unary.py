from __future__ import annotations

import pytest
import torch

from startorch.transformer import UNARY_OPS, Unary

###########################
#     Tests for Unary     #
###########################


@pytest.mark.parametrize("op", sorted(UNARY_OPS))
def test_unary_transform(op: str) -> None:
    tensor = torch.tensor([0.5, 1.5])
    assert torch.equal(Unary(op).transform(tensor).nan_to_num(), UNARY_OPS[op](tensor).nan_to_num())


@pytest.mark.parametrize("op", sorted(UNARY_OPS))
def test_unary_transform_does_not_change_input(op: str) -> None:
    tensor = torch.tensor([0.5, 1.5])
    Unary(op).transform(tensor)
    assert torch.equal(tensor, torch.tensor([0.5, 1.5]))


def test_unary_repr() -> None:
    assert repr(Unary("abs")) == "Unary(\n  (op): abs\n)"


def test_unary_incorrect_op() -> None:
    with pytest.raises(ValueError, match=r"op must be one of .* got 'nope'"):
        Unary("nope")
