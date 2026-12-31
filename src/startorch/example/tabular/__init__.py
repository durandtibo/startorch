r"""Contain the generators of tabular datasets: each example of the batch is
independent of the others and has no time axis."""

from __future__ import annotations

__all__ = [
    "Anomaly",
    "BlobsClassification",
    "CheckerboardClassification",
    "CirclesClassification",
    "Classification",
    "FlatExampleGenerator",
    "Friedman1Regression",
    "Friedman2Regression",
    "Friedman3Regression",
    "HypercubeClassification",
    "Interactions",
    "LinearRegression",
    "MoonsClassification",
    "MultiLabel",
    "Ranking",
    "SCurve",
    "SparseUncorrelated",
    "SpiralsClassification",
    "Survival",
    "SwissRoll",
    "make_uniform_blobs",
    "make_uniform_linear_regression",
]

from startorch.example.tabular.anomaly import Anomaly
from startorch.example.tabular.base import FlatExampleGenerator
from startorch.example.tabular.blobs import BlobsClassification, make_uniform_blobs
from startorch.example.tabular.checkerboard import CheckerboardClassification
from startorch.example.tabular.classification import Classification
from startorch.example.tabular.friedman import (
    Friedman1Regression,
    Friedman2Regression,
    Friedman3Regression,
)
from startorch.example.tabular.hypercube import HypercubeClassification
from startorch.example.tabular.interactions import Interactions
from startorch.example.tabular.multilabel import MultiLabel
from startorch.example.tabular.ranking import Ranking
from startorch.example.tabular.regression import LinearRegression, make_uniform_linear_regression
from startorch.example.tabular.scurve import SCurve
from startorch.example.tabular.sparse_uncorrelated import SparseUncorrelated
from startorch.example.tabular.survival import Survival
from startorch.example.tabular.swissroll import SwissRoll
from startorch.example.tabular.two_classes import (
    CirclesClassification,
    MoonsClassification,
    SpiralsClassification,
)
