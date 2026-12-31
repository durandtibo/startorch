from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.example.tabular import Anomaly

#############################
#     Tests for Anomaly     #
#############################


def test_anomaly_repr() -> None:
    assert str(Anomaly(seed=1)).startswith("Anomaly(")


@pytest.mark.parametrize("size", [(8,), (2, 3), (0,)])
def test_anomaly_generate_shape(size: tuple[int, ...]) -> None:
    batch = Anomaly(feature_size=3, seed=1).generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "target": size,
        "feature": (*size, 3),
    }


def test_anomaly_generate_rate() -> None:
    target = Anomaly(rate=0.2, seed=1).generate((10000,), rng=make_torch_generator(1))["target"]
    assert 0.18 < target.float().mean().item() < 0.22


def test_anomaly_generate_normal_data_close_to_subspace() -> None:
    features = Anomaly(rate=0.0, seed=1).generate((1000,), rng=make_torch_generator(1))["feature"]
    assert torch.linalg.svdvals(features)[2].item() < 5.0


def test_anomaly_generate_anomaly_range() -> None:
    batch = Anomaly(rate=1.0, scale=2.0, seed=1).generate((1000,), rng=make_torch_generator(1))
    assert 1.9 < batch["feature"].abs().max().item() <= 2.0


@pytest.mark.parametrize(
    ("name", "value"), [("feature_size", 0), ("latent_size", 0), ("rate", 1.5), ("scale", 0.0)]
)
def test_anomaly_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Anomaly(**{"seed": 1, name: value})


@pytest.mark.parametrize("name", ["feature_size", "seed"])
def test_anomaly_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Anomaly(**{"seed": 1, name: 1.5})
