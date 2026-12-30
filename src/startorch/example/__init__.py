r"""Contain the example generators: they create batches of examples as
dictionaries of tensors."""

from __future__ import annotations

__all__ = [
    "BlobsClassification",
    "Cache",
    "Choice",
    "CirclesClassification",
    "ExampleGenerator",
    "Fields",
    "Friedman1Regression",
    "Friedman2Regression",
    "Friedman3Regression",
    "HypercubeClassification",
    "LinearRegression",
    "Merge",
    "MoonsClassification",
    "Periodic",
    "SparseUncorrelated",
    "SwissRoll",
    "Transform",
    "Union",
    "Vanilla",
    "VariableLength",
    "make_blobs_classification",
    "make_circles_classification",
    "make_friedman1_regression",
    "make_friedman2_regression",
    "make_friedman3_regression",
    "make_hypercube_classification",
    "make_linear_regression",
    "make_moons_classification",
    "make_sparse_uncorrelated_regression",
    "make_swiss_roll",
    "merge_by_time",
]

from startorch.example.base import ExampleGenerator
from startorch.example.blobs import BlobsClassification, make_blobs_classification
from startorch.example.cache import Cache
from startorch.example.choice import Choice
from startorch.example.circles import CirclesClassification, make_circles_classification
from startorch.example.fields import Fields
from startorch.example.friedman import (
    Friedman1Regression,
    Friedman2Regression,
    Friedman3Regression,
    make_friedman1_regression,
    make_friedman2_regression,
    make_friedman3_regression,
)
from startorch.example.hypercube import HypercubeClassification, make_hypercube_classification
from startorch.example.merge import Merge, merge_by_time
from startorch.example.moons import MoonsClassification, make_moons_classification
from startorch.example.periodic import Periodic
from startorch.example.regression import LinearRegression, make_linear_regression
from startorch.example.sparse_uncorrelated import (
    SparseUncorrelated,
    make_sparse_uncorrelated_regression,
)
from startorch.example.swissroll import SwissRoll, make_swiss_roll
from startorch.example.transform import Transform
from startorch.example.union import Union
from startorch.example.vanilla import Vanilla
from startorch.example.variable import VariableLength
