from __future__ import annotations

import pytest

from startorch.core import Ref
from startorch.datasets.bayes import bayes_accuracy
from startorch.datasets.tabular import (
    BlobsClassification,
    CheckerboardClassification,
    Classification,
    HypercubeClassification,
    MultiLabel,
)

####################################
#     Tests for bayes_accuracy     #
####################################


def accuracy(model: object, **kwargs: object) -> float:
    return bayes_accuracy(model, "target", observed=("feature",), **kwargs)


def test_bayes_accuracy_two_blobs() -> None:
    # the accuracy of two unit blobs at a distance of 2 is ndtr(1)
    value = accuracy(BlobsClassification([[0.0], [2.0]]), num_examples=50000, rng=1)
    assert value == pytest.approx(0.8413, abs=0.005)


def test_bayes_accuracy_shifted_model() -> None:
    model = BlobsClassification([[0.0], [2.0]]).update(feature=2.0 * Ref("feature") + 1.0)
    assert accuracy(model, num_examples=50000, rng=1) == pytest.approx(0.8413, abs=0.005)


@pytest.mark.parametrize(
    "dataset",
    [
        BlobsClassification([[0.0, 0.0], [1.0, 2.0]], cluster_std=[[1.0, 0.5], [2.0, 1.0]]),
        Classification(num_classes=3, weights=[1.0, 2.0, 3.0]),
        HypercubeClassification(num_classes=3, feature_size=4, noise_std=0.8),
    ],
)
def test_bayes_accuracy_matches_the_empirical_accuracy(dataset: object) -> None:
    batch = dataset.sample(20000, rng=2, keep="all")
    given = ["feature", *(n for n, var in dataset.graph.schema.items() if var.shared)]
    predicted = dataset.posterior("target", {name: batch[name] for name in given}).argmax(dim=1)
    empirical = (predicted == batch["target"]).float().mean().item()
    assert accuracy(dataset, num_examples=20000, rng=1) == pytest.approx(empirical, abs=0.02)


def test_bayes_accuracy_multi_label() -> None:
    dataset = MultiLabel(num_labels=3)
    batch = dataset.sample(20000, rng=2, keep="all")
    given = ["feature", *(n for n, var in dataset.graph.schema.items() if var.shared)]
    predicted = dataset.posterior("target", {name: batch[name] for name in given}).argmax(dim=-1)
    empirical = (predicted == batch["target"]).float().mean().item()
    assert accuracy(dataset, num_examples=20000, rng=1) == pytest.approx(empirical, abs=0.02)


def test_bayes_accuracy_deterministic_target() -> None:
    model = CheckerboardClassification()
    assert bayes_accuracy(model, "target", observed=("position",), num_examples=10, rng=1) == 1.0


def test_bayes_accuracy_hypercube_without_noise() -> None:
    dataset = HypercubeClassification(num_classes=3, feature_size=3)
    assert accuracy(dataset, num_examples=10, rng=1) == 1.0


def test_bayes_accuracy_same_seed() -> None:
    dataset = Classification()
    assert accuracy(dataset, num_examples=100, rng=3) == accuracy(dataset, num_examples=100, rng=3)


def test_bayes_accuracy_unknown_variable() -> None:
    with pytest.raises(ValueError, match=r"Unknown variables: \['x'\]"):
        bayes_accuracy(Classification(), "target", observed=("x",))


def test_bayes_accuracy_missing_latent_variable() -> None:
    model = CheckerboardClassification(noise_std=0.1)
    with pytest.raises(ValueError, match=r"give its value"):
        accuracy(model, num_examples=2)


def test_bayes_accuracy_incorrect_num_examples() -> None:
    with pytest.raises(ValueError, match=r"num_examples"):
        accuracy(Classification(), num_examples=0)
