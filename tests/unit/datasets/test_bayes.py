from __future__ import annotations

import pytest
import torch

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


def test_bayes_accuracy_two_blobs() -> None:
    # the accuracy of two unit blobs at a distance of 2 is ndtr(1)
    accuracy = bayes_accuracy(BlobsClassification([[0.0], [2.0]]), num_examples=50000, rng=1)
    assert accuracy == pytest.approx(0.8413, abs=0.005)


@pytest.mark.parametrize(
    "dataset",
    [
        BlobsClassification([[0.0, 0.0], [1.0, 2.0]], cluster_std=[[1.0, 0.5], [2.0, 1.0]]),
        Classification(num_classes=3, weights=[1.0, 2.0, 3.0], seed=1),
        HypercubeClassification(num_classes=3, feature_size=4, noise_std=0.8),
    ],
)
def test_bayes_accuracy_matches_the_empirical_accuracy(dataset: object) -> None:
    batch = dataset.sample(100000, rng=2)
    predicted = dataset.class_probabilities(batch["feature"]).argmax(dim=1)
    empirical = (predicted == batch["target"]).float().mean().item()
    assert bayes_accuracy(dataset, num_examples=100000, rng=1) == pytest.approx(empirical, abs=0.01)


def test_bayes_accuracy_multi_label() -> None:
    dataset = MultiLabel(seed=1)
    batch = dataset.sample(50000, rng=2)
    predicted = dataset.class_probabilities(batch["feature"]) > 0.5
    empirical = (predicted == batch["target"].bool()).float().mean().item()
    assert bayes_accuracy(dataset, num_examples=50000, rng=1) == pytest.approx(empirical, abs=0.01)


def test_bayes_accuracy_hypercube_without_noise() -> None:
    dataset = HypercubeClassification(num_classes=3, feature_size=3)
    assert bayes_accuracy(dataset, num_examples=10, rng=1) == 1.0


def test_bayes_accuracy_same_seed() -> None:
    dataset = Classification(seed=1)
    assert bayes_accuracy(dataset, num_examples=100, rng=3) == bayes_accuracy(
        dataset, num_examples=100, rng=3
    )


@pytest.mark.parametrize(
    "dataset", [CheckerboardClassification(), Classification(seed=1).do(target=torch.tensor(0))]
)
def test_bayes_accuracy_unsupported_dataset(dataset: object) -> None:
    with pytest.raises(TypeError, match=r"are not known"):
        bayes_accuracy(dataset)


def test_bayes_accuracy_incorrect_num_examples() -> None:
    with pytest.raises(ValueError, match=r"num_examples"):
        bayes_accuracy(Classification(seed=1), num_examples=0)
