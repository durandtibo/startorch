from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.tabular import Anomaly, Interactions, Ranking, Survival

####################################
#     Tests for other datasets     #
####################################


def test_anomaly_batch() -> None:
    batch = Anomaly(seed=1).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 10]), torch.float32),
    }


def test_anomaly_no_example() -> None:
    assert Anomaly(seed=1).sample(0, rng=1)["target"].shape[0] == 0


def test_anomaly_same_seed() -> None:
    model = Anomaly(seed=1)
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_anomaly_different_seeds() -> None:
    model = Anomaly(seed=1)
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_anomaly_config_round_trip() -> None:
    model = Anomaly(seed=1)
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_interactions_batch() -> None:
    batch = Interactions(seed=1).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "user": (torch.Size([4]), torch.int64),
        "item": (torch.Size([4]), torch.int64),
        "target": (torch.Size([4]), torch.float32),
    }


def test_interactions_no_example() -> None:
    assert Interactions(seed=1).sample(0, rng=1)["user"].shape[0] == 0


def test_interactions_same_seed() -> None:
    model = Interactions(seed=1)
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_interactions_different_seeds() -> None:
    model = Interactions(seed=1)
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_interactions_config_round_trip() -> None:
    model = Interactions(seed=1)
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_ranking_batch() -> None:
    batch = Ranking(seed=1).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4, 10]), torch.int64),
        "feature": (torch.Size([4, 10, 5]), torch.float32),
    }


def test_ranking_no_example() -> None:
    assert Ranking(seed=1).sample(0, rng=1)["target"].shape[0] == 0


def test_ranking_same_seed() -> None:
    model = Ranking(seed=1)
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_ranking_different_seeds() -> None:
    model = Ranking(seed=1)
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_ranking_config_round_trip() -> None:
    model = Ranking(seed=1)
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_survival_batch() -> None:
    batch = Survival(seed=1).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "feature": (torch.Size([4, 5]), torch.float32),
        "time": (torch.Size([4]), torch.float32),
        "event": (torch.Size([4]), torch.int64),
    }


def test_survival_no_example() -> None:
    assert Survival(seed=1).sample(0, rng=1)["feature"].shape[0] == 0


def test_survival_same_seed() -> None:
    model = Survival(seed=1)
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_survival_different_seeds() -> None:
    model = Survival(seed=1)
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_survival_config_round_trip() -> None:
    model = Survival(seed=1)
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_anomaly_rate_one_is_uniform() -> None:
    feature = Anomaly(rate=1.0, scale=2.0, seed=1).sample(100, rng=1)["feature"]
    assert bool((feature.abs() <= 2.0).all())


def test_anomaly_rate_zero() -> None:
    assert Anomaly(rate=0.0, seed=1).sample(100, rng=1)["target"].sum().item() == 0


def test_interactions_without_noise_is_deterministic_per_pair() -> None:
    model = Interactions(num_users=1, num_items=1, noise_std=0.0, seed=1)
    target = model.sample(5, rng=1)["target"]
    assert torch.equal(target, target[:1].expand(5))


def test_ranking_levels() -> None:
    target = Ranking(num_levels=3, seed=1).sample(100, rng=1)["target"]
    assert target.unique().tolist() == [0, 1, 2]


def test_survival_without_censoring() -> None:
    event = Survival(censoring_scale=None, seed=1).sample(20, rng=1)["event"]
    assert event.tolist() == [1] * 20


def test_survival_censored_fraction() -> None:
    model = Survival(feature_size=1, censoring_scale=1e-6, seed=1)
    assert model.sample(100, rng=1)["event"].float().mean().item() < 0.05


def test_anomaly_no_feature() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        Anomaly(feature_size=0, seed=1)


def test_anomaly_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        Anomaly(rate=2.0, seed=1)


def test_anomaly_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"scale"):
        Anomaly(scale=0.0, seed=1)


def test_interactions_no_user() -> None:
    with pytest.raises(ValueError, match=r"num_users"):
        Interactions(num_users=0, seed=1)


def test_interactions_negative_noise() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        Interactions(noise_std=-1.0, seed=1)


def test_ranking_one_level() -> None:
    with pytest.raises(ValueError, match=r"num_levels"):
        Ranking(num_levels=1, seed=1)


def test_ranking_negative_noise() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        Ranking(noise_std=-1.0, seed=1)


def test_survival_no_feature() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        Survival(feature_size=0, seed=1)


def test_survival_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"shape"):
        Survival(shape=0.0, seed=1)


def test_survival_incorrect_censoring() -> None:
    with pytest.raises(ValueError, match=r"censoring_scale"):
        Survival(censoring_scale=0.0, seed=1)
