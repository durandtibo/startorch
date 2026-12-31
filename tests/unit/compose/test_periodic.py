from __future__ import annotations

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal

from startorch.compose import Periodic
from startorch.core import Field
from startorch.example import Graph
from startorch.example.tabular import SwissRoll
from startorch.example.task import Copy
from startorch.sequence import Arange
from startorch.tensor import Uniform

##############################
#     Tests for Periodic     #
##############################


def test_periodic_generate() -> None:
    batch = Periodic(Graph({"a": Arange()}), period=2).generate((1, 5))
    assert objects_are_equal(batch, {"a": torch.tensor([[0, 1, 0, 1, 0]])})


def test_periodic_incorrect_constant_period() -> None:
    with pytest.raises(
        ValueError, match=r"All the `period` values have to be greater or equal to 1"
    ):
        Periodic(Graph({"a": 1.0}), period=0)


def test_periodic_incorrect_sampled_period() -> None:
    generator = Periodic(Graph({"a": 1.0}), period=Uniform(0.2, 0.8))
    with pytest.raises(ValueError, match=r"All the `period` values have to be integers"):
        generator.generate((2, 4))


def test_periodic_batch_with_mask() -> None:
    with pytest.raises(ValueError, match=r"A batch with a padding mask cannot be repeated"):
        Periodic(Copy(min_length=1), period=5)


def test_periodic_generate_sequence() -> None:
    values = Periodic(Arange(), period=3).generate((1, 7))
    assert torch.equal(values, torch.tensor([[0, 1, 2, 0, 1, 2, 0]]))


def test_periodic_generate_long_period() -> None:
    values = Periodic(Arange(), period=10).generate((1, 3))
    assert torch.equal(values, torch.tensor([[0, 1, 2]]))


@pytest.mark.parametrize("period", [0, -1])
def test_periodic_incorrect_constant_period_sequence(period: int) -> None:
    with pytest.raises(
        ValueError, match=r"All the `period` values have to be greater or equal to 1"
    ):
        Periodic(Arange(), period=period)


def test_periodic_incorrect_sampled_period_sequence() -> None:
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


def test_periodic_keys_tensor() -> None:
    assert Periodic(1.0, period=2).keys is None


def test_periodic_tensor_has_no_mask_check() -> None:
    assert Periodic(1.0, period=2).generate((2, 3)).shape == (2, 3)


def test_periodic_spec() -> None:
    assert Periodic(1.0, period=2).spec == Field("float", (), time=True)


def test_periodic_data_without_time() -> None:
    with pytest.raises(ValueError, match=r"Periodic needs a time axis"):
        Periodic(SwissRoll(), period=2)
