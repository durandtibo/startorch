from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example import Fields
from startorch.tensor import Shaped, Uniform

############################
#     Tests for Fields     #
############################


def test_fields_generate() -> None:
    batch = Fields({"a": 1.0, "b": 2}).generate((2,))
    assert objects_are_equal(batch, {"a": torch.ones(2), "b": torch.full((2,), 2)})


def test_fields_generate_shaped() -> None:
    batch = Fields({"a": Shaped(1.0, 3), "b": 1.0}).generate((2, 4))
    assert {key: tuple(value.shape) for key, value in batch.items()} == {
        "a": (2, 4, 3),
        "b": (2, 4),
    }


@pytest.mark.parametrize("seed", [1, 2])
def test_fields_generate_same_random_seed(seed: int) -> None:
    generator = Fields({"a": Uniform()})
    assert objects_are_equal(
        generator.generate((4,), rng=make_torch_generator(seed)),
        generator.generate((4,), rng=make_torch_generator(seed)),
    )


def test_fields_no_generator() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Fields({})


def test_fields_not_a_mapping() -> None:
    with pytest.raises(TypeError, match=r"generators must be"):
        Fields([1, 2])
