from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.example import Fields, Periodic
from startorch.sequence import Arange
from startorch.tensor import Full

##############################
#     Tests for Periodic     #
##############################


def test_periodic_generate() -> None:
    batch = Periodic(Fields({"a": Arange()}), period=2).generate((1, 5))
    assert objects_are_equal(batch, {"a": torch.tensor([[0, 1, 0, 1, 0]])})


def test_periodic_incorrect_constant_period() -> None:
    with pytest.raises(ValueError, match=r"All the `period` values have to be greater than 0"):
        Periodic(Fields({"a": 1.0}), period=0)


def test_periodic_incorrect_sampled_period() -> None:
    generator = Periodic(Fields({"a": 1.0}), period=Full(0.5))
    with pytest.raises(ValueError, match=r"All the `period` values have to be greater than 0"):
        generator.generate((2, 4))
