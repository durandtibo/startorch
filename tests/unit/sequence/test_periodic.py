from __future__ import annotations

import numpy as np
import pytest
import torch

from startorch.sequence import Arange, Periodic
from startorch.tensor import Uniform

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
    with pytest.raises(
        ValueError, match=r"All the `period` values have to be greater or equal to 1"
    ):
        Periodic(Arange(), period=period)


def test_periodic_incorrect_sampled_period() -> None:
    generator = Periodic(Arange(), period=Uniform(0.2, 0.8))
    with pytest.raises(ValueError, match=r"All the `period` values have to be integers"):
        generator.generate((2, 4))


def test_periodic_fractional_period() -> None:
    with pytest.raises(ValueError, match=r"`period` values have to be integers"):
        Periodic(Arange(), 2.7)


def test_periodic_numpy_period() -> None:
    assert torch.equal(
        Periodic(Arange(), np.int64(3)).generate((1, 5)), torch.tensor([[0, 1, 2, 0, 1]])
    )
