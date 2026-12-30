from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.transformer import Lut

#########################
#     Tests for Lut     #
#########################


def test_lut_transform() -> None:
    assert objects_are_equal(
        Lut(torch.tensor([5.0, 4.0, 3.0])).transform(torch.tensor([[2, 0]])),
        torch.tensor([[3.0, 5.0]]),
    )


def test_lut_list() -> None:
    assert objects_are_equal(Lut([5, 4]).transform(torch.tensor([1])), torch.tensor([4]))


def test_lut_does_not_share_data() -> None:
    weights = torch.ones(2)
    transformer = Lut(weights)
    weights.fill_(3.0)
    assert objects_are_equal(transformer.transform(torch.tensor([0])), torch.ones(1))


def test_lut_output_does_not_share_table() -> None:
    transformer = Lut([1.0, 2.0])
    transformer.transform(torch.tensor(0)).fill_(3.0)
    assert objects_are_equal(transformer.transform(torch.tensor(0)), torch.tensor(1.0))


def test_lut_scalar_weights() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        Lut(1.0)
