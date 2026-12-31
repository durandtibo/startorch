r"""Compare the datasets of ``startorch.datasets.tabular`` with the ones of
``startorch.example.tabular`` that they replace."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from startorch import example
from startorch.datasets import sequence, tabular, timeseries

CASES: list[tuple[str, dict[str, Any]]] = [
    ("Anomaly", {"seed": 1}),
    ("BlobsClassification", {"centers": [[0.0, 0.0], [5.0, 5.0]]}),
    ("CheckerboardClassification", {}),
    ("CirclesClassification", {}),
    ("Classification", {"seed": 1}),
    ("Friedman1Regression", {}),
    ("Friedman2Regression", {}),
    ("Friedman3Regression", {}),
    ("HypercubeClassification", {"num_classes": 3, "feature_size": 4, "noise_std": 0.1}),
    ("Interactions", {"seed": 1}),
    ("LinearRegression", {"weights": [1.0, 2.0]}),
    ("MoonsClassification", {}),
    ("MultiLabel", {"seed": 1}),
    ("Ranking", {"seed": 1}),
    ("SCurve", {}),
    ("SparseUncorrelated", {}),
    ("SpiralsClassification", {}),
    ("Survival", {"seed": 1}),
    ("SwissRoll", {}),
    ("SwissRoll", {"hole": True, "noise_std": 0.1}),
]


@pytest.mark.parametrize(("name", "kwargs"), CASES)
def test_dataset_has_the_same_moments(name: str, kwargs: dict[str, Any]) -> None:
    batch = getattr(tabular, name)(**kwargs).sample(20000, rng=1)
    old = getattr(example.tabular, name)(**kwargs)
    expected = old.generate((20000,), rng=torch.Generator().manual_seed(2))
    errors = {
        key: (
            max(
                abs(batch[key].double().mean().item() - value.double().mean().item()),
                abs(batch[key].double().std().item() - value.double().std().item()),
            )
            / value.double().std().item()
        )
        for key, value in expected.items()
    }
    assert max(errors.values()) < 0.05


@pytest.mark.parametrize(("name", "kwargs"), CASES)
def test_dataset_has_the_same_description(name: str, kwargs: dict[str, Any]) -> None:
    batch = getattr(tabular, name)(**kwargs).sample(3, rng=1)
    expected = getattr(example.tabular, name)(**kwargs).generate(
        (3,), rng=torch.Generator().manual_seed(2)
    )
    assert {key: (value.shape, value.dtype) for key, value in batch.items()} == {
        key: (value.shape, value.dtype) for key, value in expected.items()
    }


SEQUENCE_CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("sequence", "Adding", {}),
    ("sequence", "Arithmetic", {"min_digits": 1}),
    ("sequence", "Copy", {"min_length": 2}),
    ("sequence", "KeyValueRecall", {}),
    ("sequence", "NGram", {"num_tokens": 4, "seed": 1}),
    ("sequence", "Parentheses", {"min_pairs": 1}),
    ("sequence", "Reverse", {}),
    ("sequence", "SortTask", {}),
    ("timeseries", "ChangePoints", {}),
    ("timeseries", "Lorenz", {"warmup": 100}),
    ("timeseries", "VectorAutoRegressive", {"coefficients": [[0.5, 0.4], [0.0, 0.5]]}),
]


@pytest.mark.parametrize(("family", "name", "kwargs"), SEQUENCE_CASES)
def test_temporal_dataset_has_the_same_moments(
    family: str, name: str, kwargs: dict[str, Any]
) -> None:
    old_family = {"sequence": example.task, "timeseries": example.timeseries}[family]
    new_family = {"sequence": sequence, "timeseries": timeseries}[family]
    batch = getattr(new_family, name)(**kwargs).sample(4000, length=20, rng=1)
    expected = getattr(old_family, name)(**kwargs).generate(
        (4000, 20), rng=torch.Generator().manual_seed(2)
    )
    errors = {
        key: (
            max(
                abs(batch[key].double().mean().item() - value.double().mean().item()),
                abs(batch[key].double().std().item() - value.double().std().item()),
            )
            / value.double().std().item()
        )
        for key, value in expected.items()
    }
    assert max(errors.values()) < 0.1
