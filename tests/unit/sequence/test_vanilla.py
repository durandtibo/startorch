from __future__ import annotations

import pytest
import torch

from startorch.sequence import Vanilla

#############################
#     Tests for Vanilla     #
#############################


def test_vanilla_generate() -> None:
    values = Vanilla(torch.arange(12).view(3, 4)).generate((2, 3))
    assert torch.equal(values, torch.tensor([[0, 1, 2], [4, 5, 6]]))


def test_vanilla_generate_returns_a_copy() -> None:
    data = torch.zeros(2, 3)
    Vanilla(data).generate((2, 3)).add_(1)
    assert torch.equal(data, torch.zeros(2, 3))


@pytest.mark.parametrize("size", [(4, 4), (3, 5), (3,), (3, 4, 1)])
def test_vanilla_generate_incorrect_size(size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Incorrect size"):
        Vanilla(torch.zeros(3, 4)).generate(size)
