from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.transformer.example import Lut

#########################
#     Tests for Lut     #
#########################


def test_lut_transform() -> None:
    transformer = Lut(torch.tensor([5.0, 4.0, 3.0]), index="index", output="value")
    out = transformer.transform({"index": torch.tensor([2, 0])})
    assert torch.equal(out["value"], torch.tensor([3.0, 5.0]))


def test_lut_incorrect_exist_ok() -> None:
    with pytest.raises(TypeError, match=r"exist_ok must be"):
        Lut(weights=torch.ones(2), index="a", output="b", exist_ok="no")


def test_lut_list() -> None:
    transformer = Lut([5.0, 4.0], index="index", output="value")
    assert objects_are_equal(
        transformer.transform({"index": torch.tensor([1, 0])}),
        {"index": torch.tensor([1, 0]), "value": torch.tensor([4.0, 5.0])},
    )


def test_lut_does_not_share_data() -> None:
    weights = torch.ones(2)
    transformer = Lut(weights, index="index", output="value")
    weights.fill_(3.0)
    assert objects_are_equal(
        transformer.transform({"index": torch.tensor([0])})["value"], torch.ones(1)
    )
