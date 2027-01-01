from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.datasets.causal import BiasedClassification

##########################################
#     Tests for BiasedClassification     #
##########################################


def test_biased_classification_target_rate_of_groups() -> None:
    batch = BiasedClassification(bias=2.0, seed=1).sample(20000, rng=1)
    rates = [batch["target"][batch["sensitive"] == a].float().mean().item() for a in (0, 1)]
    assert rates[0] - rates[1] > 0.2


def test_biased_classification_merit_does_not_depend_on_group() -> None:
    batch = BiasedClassification(bias=2.0, seed=1).sample(20000, rng=1)
    means = [batch["merit_prob"][batch["sensitive"] == a].mean().item() for a in (0, 1)]
    assert means[0] == pytest.approx(means[1], abs=0.02)


def test_biased_classification_without_bias() -> None:
    batch = BiasedClassification(bias=0.0, seed=1).sample(20000, rng=1)
    rates = [batch["target"][batch["sensitive"] == a].float().mean().item() for a in (0, 1)]
    assert rates[0] == pytest.approx(rates[1], abs=0.02)


def test_biased_classification_proxy_changes_features() -> None:
    dataset = BiasedClassification(proxy=3.0, seed=1)
    one = dataset.do(sensitive=1).sample(100, rng=1)["feature"]
    zero = dataset.do(sensitive=0).sample(100, rng=1)["feature"]
    difference = one - zero
    assert objects_are_allclose(difference.norm(dim=1), torch.full((100,), 3.0), atol=1e-5)


def test_biased_classification_log_prob() -> None:
    dataset = BiasedClassification(seed=1)
    batch = dataset.sample(8, rng=1, keep="all")
    assert torch.isfinite(dataset.log_prob(batch)).all()


def test_biased_classification_group_prob() -> None:
    batch = BiasedClassification(group_prob=0.2, seed=1).sample(20000, rng=1)
    assert batch["sensitive"].float().mean().item() == pytest.approx(0.2, abs=0.01)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("feature_size", 0),
        ("group_prob", 1.5),
        ("bias", float("nan")),
        ("proxy", -1.0),
        ("sharpness", -1.0),
    ],
)
def test_biased_classification_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        BiasedClassification(seed=1, **{name: value})
