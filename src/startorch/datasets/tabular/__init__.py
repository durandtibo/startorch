r"""Contain the tabular datasets."""

from __future__ import annotations

__all__ = [
    "Anomaly",
    "BlobsClassification",
    "CheckerboardClassification",
    "CirclesClassification",
    "Classification",
    "Friedman1Regression",
    "Friedman2Regression",
    "Friedman3Regression",
    "Hierarchical",
    "HypercubeClassification",
    "Interactions",
    "LinearRegression",
    "MixedTable",
    "MoonsClassification",
    "MultiLabel",
    "Ranking",
    "RecommenderLogs",
    "SCurve",
    "SparseParity",
    "SparseUncorrelated",
    "SpiralsClassification",
    "Survival",
    "SwissRoll",
    "make_uniform_blobs",
    "make_uniform_linear_regression",
]

from startorch.datasets.tabular.classification import (
    BlobsClassification,
    CheckerboardClassification,
    Classification,
    HypercubeClassification,
    MultiLabel,
    SparseParity,
    make_uniform_blobs,
)
from startorch.datasets.tabular.geometry import (
    CirclesClassification,
    MoonsClassification,
    SCurve,
    SpiralsClassification,
    SwissRoll,
)
from startorch.datasets.tabular.hierarchical import Hierarchical
from startorch.datasets.tabular.mixed import MixedTable
from startorch.datasets.tabular.other import Anomaly, Interactions, Ranking, Survival
from startorch.datasets.tabular.recommendation import RecommenderLogs
from startorch.datasets.tabular.regression import (
    Friedman1Regression,
    Friedman2Regression,
    Friedman3Regression,
    LinearRegression,
    SparseUncorrelated,
    make_uniform_linear_regression,
)
