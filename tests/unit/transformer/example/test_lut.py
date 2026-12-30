from __future__ import annotations

import pytest
import torch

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
