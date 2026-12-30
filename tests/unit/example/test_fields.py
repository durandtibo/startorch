from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.example import Fields
from startorch.tensor import Uniform
from startorch.utils.seed import get_torch_generator

############################
#     Tests for Fields     #
############################


def test_fields_generate() -> None:
    batch = Fields({"a": 1.0, "b": 2}).generate((2,))
    assert objects_are_equal(batch, {"a": torch.ones(2), "b": torch.full((2,), 2)})


def test_fields_generate_shared_feature_size() -> None:
    batch = Fields({"a": 1.0}, feature_size=(3,)).generate((2, 4))
    assert batch["a"].shape == (2, 4, 3)


def test_fields_generate_mapping_feature_size() -> None:
    batch = Fields({"a": 1.0, "b": 1.0}, feature_size={"a": (3,)}).generate((2,))
    assert {key: tuple(value.shape) for key, value in batch.items()} == {"a": (2, 3), "b": (2,)}


@pytest.mark.parametrize("seed", [1, 2])
def test_fields_generate_same_random_seed(seed: int) -> None:
    generator = Fields({"a": Uniform()})
    assert objects_are_equal(
        generator.generate((4,), rng=get_torch_generator(seed)),
        generator.generate((4,), rng=get_torch_generator(seed)),
    )
