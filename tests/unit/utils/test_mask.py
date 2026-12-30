from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.utils.mask import make_mask

###############################
#     Tests for make_mask     #
###############################


def test_make_mask() -> None:
    assert objects_are_equal(
        make_mask(torch.tensor([0, 2]), 2), torch.tensor([[False, False], [True, True]])
    )


@pytest.mark.parametrize(("shape", "seq_len"), [((0,), 3), ((2,), 0), ((2, 3), 4)])
def test_make_mask_shape(shape: tuple[int, ...], seq_len: int) -> None:
    assert make_mask(torch.zeros(shape, dtype=torch.long), seq_len).shape == (*shape, seq_len)


@pytest.mark.parametrize(
    ("length", "match"),
    [(-1, "greater or equal to 0"), (4, "lower or equal to 3"), (1.5, "integers")],
)
def test_make_mask_incorrect_length(length: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_mask(torch.tensor([length]), 3)
