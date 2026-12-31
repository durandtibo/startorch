from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.utils.data import map_data

##############################
#     Tests for map_data     #
##############################


def test_map_data_tensors() -> None:
    out = map_data(torch.add, torch.tensor([1.0]), torch.tensor([2.0]))
    assert objects_are_equal(out, torch.tensor([3.0]))


def test_map_data_batches() -> None:
    out = map_data(
        torch.add,
        {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])},
        {"b": torch.tensor([3.0]), "a": torch.tensor([4.0])},
    )
    assert objects_are_equal(out, {"a": torch.tensor([5.0]), "b": torch.tensor([5.0])})


def test_map_data_does_not_change_batch() -> None:
    data = {"a": torch.tensor([-1.0])}
    map_data(torch.abs, data)
    assert objects_are_equal(data, {"a": torch.tensor([-1.0])})


def test_map_data_batch_and_tensor() -> None:
    with pytest.raises(TypeError, match=r"cannot mix tensors and batches"):
        map_data(torch.add, {"a": torch.ones(1)}, torch.ones(1))
