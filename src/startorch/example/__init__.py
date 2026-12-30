r"""Contain the example generators: they create batches of examples as
dictionaries of tensors."""

from __future__ import annotations

__all__ = [
    "DAG",
    "Adding",
    "Anomaly",
    "Arithmetic",
    "BlobsClassification",
    "ChangePoints",
    "CheckerboardClassification",
    "Choice",
    "CirclesClassification",
    "Classification",
    "Copy",
    "ExampleGenerator",
    "Fields",
    "FlatExampleGenerator",
    "Friedman1Regression",
    "Friedman2Regression",
    "Friedman3Regression",
    "HypercubeClassification",
    "Interactions",
    "KeyValueRecall",
    "LinearRegression",
    "Lorenz",
    "Merge",
    "MoonsClassification",
    "MultiLabel",
    "NGram",
    "Node",
    "Parentheses",
    "Periodic",
    "Ranking",
    "Reverse",
    "SCurve",
    "SortTask",
    "SparseUncorrelated",
    "SpiralsClassification",
    "Survival",
    "SwissRoll",
    "Transform",
    "Union",
    "Vanilla",
    "VariableLength",
    "VectorAutoRegressive",
    "make_uniform_blobs",
    "make_uniform_linear_regression",
]

from startorch.example.adding import Adding
from startorch.example.anomaly import Anomaly
from startorch.example.arithmetic import Arithmetic
from startorch.example.base import ExampleGenerator, FlatExampleGenerator
from startorch.example.blobs import BlobsClassification, make_uniform_blobs
from startorch.example.change_points import ChangePoints
from startorch.example.checkerboard import CheckerboardClassification
from startorch.example.choice import Choice
from startorch.example.classification import Classification
from startorch.example.copy import Copy, Reverse, SortTask
from startorch.example.dag import DAG, Node
from startorch.example.fields import Fields
from startorch.example.friedman import Friedman1Regression, Friedman2Regression, Friedman3Regression
from startorch.example.hypercube import HypercubeClassification
from startorch.example.interactions import Interactions
from startorch.example.key_value import KeyValueRecall
from startorch.example.lorenz import Lorenz
from startorch.example.merge import Merge
from startorch.example.multilabel import MultiLabel
from startorch.example.ngram import NGram
from startorch.example.parentheses import Parentheses
from startorch.example.periodic import Periodic
from startorch.example.ranking import Ranking
from startorch.example.regression import LinearRegression, make_uniform_linear_regression
from startorch.example.scurve import SCurve
from startorch.example.sparse_uncorrelated import SparseUncorrelated
from startorch.example.survival import Survival
from startorch.example.swissroll import SwissRoll
from startorch.example.transform import Transform
from startorch.example.two_classes import (
    CirclesClassification,
    MoonsClassification,
    SpiralsClassification,
)
from startorch.example.union import Union
from startorch.example.vanilla import Vanilla
from startorch.example.var import VectorAutoRegressive
from startorch.example.variable import VariableLength
