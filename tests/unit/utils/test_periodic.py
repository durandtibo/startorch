from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.utils.periodic import repeat_to_length

######################################
#     Tests for repeat_to_length     #
######################################


@pytest.mark.parametrize(
    ("length", "expected"), [(0, []), (1, [1]), (2, [1, 2]), (5, [1, 2, 1, 2, 1])]
)
def test_repeat_to_length(length: int, expected: list) -> None:
    assert objects_are_equal(
        repeat_to_length(torch.tensor([[1, 2]]), length), torch.tensor([expected], dtype=torch.long)
    )


def test_repeat_to_length_features() -> None:
    assert objects_are_equal(
        repeat_to_length(torch.tensor([[[1, 2]]]), 2), torch.tensor([[[1, 2], [1, 2]]])
    )


def test_repeat_to_length_does_not_share_data() -> None:
    period = torch.tensor([[1, 2]])
    repeat_to_length(period, 2)[0, 0] = 3
    assert objects_are_equal(period, torch.tensor([[1, 2]]))
