from __future__ import annotations

import pytest
import torch

from startorch.sequence import Arange, Periodic
from startorch.tensor import Full

##############################
#     Tests for Periodic     #
##############################


def test_periodic_generate() -> None:
    values = Periodic(Arange(), period=3).generate((1, 7))
    assert torch.equal(values, torch.tensor([[0, 1, 2, 0, 1, 2, 0]]))


def test_periodic_generate_long_period() -> None:
    values = Periodic(Arange(), period=10).generate((1, 3))
    assert torch.equal(values, torch.tensor([[0, 1, 2]]))


@pytest.mark.parametrize("period", [0, -1])
def test_periodic_incorrect_constant_period(period: int) -> None:
    with pytest.raises(ValueError, match=r"All the `period` values have to be greater than 0"):
        Periodic(Arange(), period=period)


def test_periodic_incorrect_sampled_period() -> None:
    generator = Periodic(Arange(), period=Full(0.5))
    with pytest.raises(ValueError, match=r"All the `period` values have to be greater than 0"):
        generator.generate((2, 4))
