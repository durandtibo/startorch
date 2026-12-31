from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.task import KeyValueRecall

####################################
#     Tests for KeyValueRecall     #
####################################


def test_key_value_recall_repr() -> None:
    assert repr(KeyValueRecall()) == "KeyValueRecall(num_pairs=4, num_keys=16, num_values=16)"


@pytest.mark.parametrize("size", [(4, 5), (4, 8), (0, 6)])
def test_key_value_recall_generate_shape(size: tuple[int, int]) -> None:
    batch = KeyValueRecall(num_pairs=2).generate(size)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_key_value_recall_generate_distinct_keys() -> None:
    inputs = KeyValueRecall(num_pairs=3, num_keys=3).generate(
        (100, 7), rng=make_torch_generator(1)
    )["input"]
    assert objects_are_equal(
        inputs[:, :6:2].sort(dim=1).values, torch.tensor([1, 2, 3]).expand(100, 3).clone()
    )


def test_key_value_recall_generate_target_is_value_of_query() -> None:
    batch = KeyValueRecall(num_pairs=3).generate((100, 7), rng=make_torch_generator(1))
    matches = batch["input"][:, :6:2] == batch["input"][:, 6:7]
    assert objects_are_equal(batch["input"][:, 1:6:2][matches], batch["target"][:, 6])


@pytest.mark.parametrize(
    ("size", "match"), [((4,), "at least 2"), ((2, 4), "seq_len >= 5"), ((2, 5, 1), "at most 2")]
)
def test_key_value_recall_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        KeyValueRecall(num_pairs=2).generate(size)


@pytest.mark.parametrize(("name", "value"), [("num_pairs", 0), ("num_keys", 3), ("num_values", 0)])
def test_key_value_recall_incorrect_value(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        KeyValueRecall(**{name: value})


@pytest.mark.parametrize("name", ["num_pairs", "num_keys", "num_values"])
def test_key_value_recall_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        KeyValueRecall(**{name: 4.5})
