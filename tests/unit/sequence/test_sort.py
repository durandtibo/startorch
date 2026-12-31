from __future__ import annotations

import pytest
import torch

from startorch.compose import Vanilla
from startorch.sequence import Sort

##########################
#     Tests for Sort     #
##########################


@pytest.mark.parametrize(("descending", "values"), [(False, [1, 2, 3]), (True, [3, 2, 1])])
def test_sort_generate(descending: bool, values: list[int]) -> None:
    generator = Sort(Vanilla(torch.tensor([[2, 3, 1]])), descending=descending)
    assert torch.equal(generator.generate((1, 3)), torch.tensor([values]))


def test_sort_incorrect_descending() -> None:
    with pytest.raises(TypeError, match=r"descending must be"):
        Sort(1.0, descending="no")
