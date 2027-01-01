from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.tabular import RecommenderLogs

#####################################
#     Tests for RecommenderLogs     #
#####################################


def test_recommender_logs_batch() -> None:
    batch = RecommenderLogs(seed=1).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "user": (torch.Size([4]), torch.int64),
        "item": (torch.Size([4]), torch.int64),
        "target": (torch.Size([4]), torch.int64),
        "propensity": (torch.Size([4]), torch.float32),
        "relevance": (torch.Size([4]), torch.float32),
    }


def test_recommender_logs_truth_of_the_pair() -> None:
    dataset = RecommenderLogs(num_users=5, num_items=7, seed=1)
    relevance, exposure = dataset._make_tables()
    batch = dataset.sample(50, rng=1)
    assert objects_are_equal(
        [batch["relevance"], batch["propensity"]],
        [relevance[batch["user"], batch["item"]], exposure[batch["user"], batch["item"]]],
    )


def test_recommender_logs_without_bias_is_uniform() -> None:
    batch = RecommenderLogs(num_items=4, exposure_bias=0.0, seed=1).sample(20, rng=1)
    assert objects_are_allclose(batch["propensity"], torch.full((20,), 0.25))


def test_recommender_logs_one_item() -> None:
    batch = RecommenderLogs(num_users=1, num_items=1, num_factors=1, seed=1).sample(3, rng=1)
    assert objects_are_equal(batch["propensity"], torch.ones(3))


def test_recommender_logs_no_example() -> None:
    assert RecommenderLogs(seed=1).sample(0, rng=1)["item"].shape == (0,)


def test_make_tables_exposure_sums_to_one() -> None:
    _, exposure = RecommenderLogs(num_users=3, num_items=5, seed=1)._make_tables()
    assert objects_are_allclose(exposure.sum(dim=1), torch.ones(3))


def test_make_tables_popularity_does_not_change_the_relevance() -> None:
    first, _ = RecommenderLogs(popularity_std=0.0, seed=1)._make_tables()
    second, _ = RecommenderLogs(popularity_std=5.0, seed=1)._make_tables()
    assert objects_are_equal(first, second)


@pytest.mark.parametrize(
    "name", ["num_users", "num_items", "num_factors", "exposure_bias", "popularity_std"]
)
def test_recommender_logs_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        RecommenderLogs(**{name: -1}, seed=1)


@pytest.mark.parametrize(
    "name",
    ["num_users", "num_items", "num_factors", "exposure_bias", "popularity_std", "seed"],
)
def test_recommender_logs_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        RecommenderLogs(**{"seed": 1, name: "2"})
