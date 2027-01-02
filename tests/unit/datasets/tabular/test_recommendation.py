from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.tabular import recommender_logs

#####################################
#     Tests for recommender_logs     #
#####################################


def test_recommender_logs_batch() -> None:
    batch = recommender_logs().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "user": (torch.Size([4]), torch.int64),
        "item": (torch.Size([4]), torch.int64),
        "target": (torch.Size([4]), torch.int64),
        "propensity": (torch.Size([4]), torch.float32),
        "relevance": (torch.Size([4]), torch.float32),
    }


def test_recommender_logs_truth_of_the_pair() -> None:
    batch = recommender_logs(num_users=5, num_items=7).sample(50, rng=1, keep="all")
    pair = (batch["user"], batch["item"])
    assert objects_are_equal(
        [batch["relevance"], batch["propensity"]],
        [batch["relevance_table"][pair], batch["exposure_table"][pair]],
    )


def test_recommender_logs_without_bias_is_uniform() -> None:
    batch = recommender_logs(num_items=4, exposure_bias=0.0).sample(20, rng=1)
    assert objects_are_allclose(batch["propensity"], torch.full((20,), 0.25))


def test_recommender_logs_one_item() -> None:
    batch = recommender_logs(num_users=1, num_items=1, num_factors=1).sample(3, rng=1)
    assert objects_are_equal(batch["propensity"], torch.ones(3))


def test_recommender_logs_no_example() -> None:
    assert recommender_logs().sample(0, rng=1)["item"].shape == (0,)


def test_recommender_logs_exposure_sums_to_one() -> None:
    batch = recommender_logs(num_users=3, num_items=5).sample(1, rng=1, keep="all")
    assert objects_are_allclose(batch["exposure_table"].sum(dim=1), torch.ones(3))


def test_recommender_logs_popularity_does_not_change_the_relevance() -> None:
    first = recommender_logs(popularity_std=0.0).sample(1, rng=1, keep="all")
    second = recommender_logs(popularity_std=5.0).sample(1, rng=1, keep="all")
    assert objects_are_equal(first["relevance_table"], second["relevance_table"])


@pytest.mark.parametrize(
    "name", ["num_users", "num_items", "num_factors", "exposure_bias", "popularity_std"]
)
def test_recommender_logs_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        recommender_logs(**{name: -1})


@pytest.mark.parametrize(
    "name",
    ["num_users", "num_items", "num_factors", "exposure_bias", "popularity_std"],
)
def test_recommender_logs_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        recommender_logs(**{name: "2"})
