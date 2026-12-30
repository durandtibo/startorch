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
    "FlatExampleGenerator",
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
    "merge_by_time",
]

from startorch.example.base import ExampleGenerator, FlatExampleGenerator
from startorch.example.blobs import BlobsClassification
from startorch.example.cache import Cache
from startorch.example.choice import Choice
from startorch.example.circles import CirclesClassification
from startorch.example.fields import Fields
from startorch.example.friedman import Friedman1Regression, Friedman2Regression, Friedman3Regression
from startorch.example.hypercube import HypercubeClassification
from startorch.example.merge import Merge, merge_by_time
from startorch.example.moons import MoonsClassification
from startorch.example.periodic import Periodic
from startorch.example.regression import LinearRegression
from startorch.example.sparse_uncorrelated import SparseUncorrelated
from startorch.example.swissroll import SwissRoll
from startorch.example.transform import Transform
from startorch.example.union import Union
from startorch.example.vanilla import Vanilla
from startorch.example.variable import VariableLength
