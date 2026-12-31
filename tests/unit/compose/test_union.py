from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.compose import Union
from startorch.example import Fields

###########################
#     Tests for Union     #
###########################


def test_union_generate() -> None:
    batch = Union([Fields({"a": 1.0}), Fields({"b": 2.0})]).generate((2,))
    assert objects_are_equal(batch, {"a": torch.ones(2), "b": torch.full((2,), 2.0)})


def test_union_duplicated_key() -> None:
    with pytest.raises(KeyError, match=r"Duplicated keys: \['a'\]"):
        Union([Fields({"a": 1.0}), Fields({"a": 2.0})])


def test_union_no_generator() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Union([])
