from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.relational import UserItemEvents

####################################
#     Tests for UserItemEvents     #
####################################


def test_user_item_events_batch() -> None:
    batch = UserItemEvents(num_users=5, num_items=3, feature_size=4, seed=1).sample(
        2, sizes={"event": 7}, rng=1
    )
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "user_feature": (torch.Size([2, 5, 4]), torch.float32),
        "item_feature": (torch.Size([2, 3, 4]), torch.float32),
        "user": (torch.Size([2, 7]), torch.int64),
        "item": (torch.Size([2, 7]), torch.int64),
        "target": (torch.Size([2, 7]), torch.float32),
        "user_factor": (torch.Size([2, 5, 2]), torch.float32),
        "item_factor": (torch.Size([2, 3, 2]), torch.float32),
    }


def test_user_item_events_rating_reads_the_foreign_keys() -> None:
    dataset = UserItemEvents(num_users=5, num_items=3, noise_std=0.0, seed=1)
    batch = dataset.sample(3, sizes={"event": 6}, rng=1)
    examples = torch.arange(3).unsqueeze(1)
    users = batch["user_factor"][examples, batch["user"]]
    items = batch["item_factor"][examples, batch["item"]]
    assert objects_are_allclose(batch["target"], (users * items).sum(dim=-1) / math.sqrt(2))


def test_user_item_events_keys_are_in_the_tables() -> None:
    batch = UserItemEvents(num_users=2, num_items=1, seed=1).sample(4, sizes={"event": 20}, rng=1)
    assert (set(batch["user"].unique().tolist()), batch["item"].unique().tolist()) == ({0, 1}, [0])


def test_user_item_events_databases_are_different() -> None:
    batch = UserItemEvents(seed=1).sample(2, sizes={"event": 3}, rng=1)
    assert not torch.equal(batch["user_factor"][0], batch["user_factor"][1])


def test_user_item_events_variable_number_of_events() -> None:
    batch = UserItemEvents(seed=1).sample(4, sizes={"event": (1, 5)}, rng=1)
    assert batch["event_mask"].shape == (4, 5)


@pytest.mark.parametrize(("num_examples", "num_events"), [(0, 3), (2, 0)])
def test_user_item_events_empty(num_examples: int, num_events: int) -> None:
    batch = UserItemEvents(seed=1).sample(num_examples, sizes={"event": num_events}, rng=1)
    assert batch["target"].shape == (num_examples, num_events)


def test_user_item_events_same_seed() -> None:
    first = UserItemEvents(seed=1).sample(2, sizes={"event": 3}, rng=1)
    assert objects_are_equal(first, UserItemEvents(seed=1).sample(2, sizes={"event": 3}, rng=1))


@pytest.mark.parametrize(
    "name", ["num_users", "num_items", "num_factors", "feature_size", "noise_std"]
)
def test_user_item_events_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        UserItemEvents(**{name: -1}, seed=1)


@pytest.mark.parametrize(
    "name", ["num_users", "num_items", "num_factors", "feature_size", "noise_std", "seed"]
)
def test_user_item_events_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        UserItemEvents(**{"seed": 1, name: "2"})
