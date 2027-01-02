r"""Contain the tabular datasets."""

from __future__ import annotations

__all__ = [
    "anomaly",
    "blobs_classification",
    "checkerboard_classification",
    "circles_classification",
    "classification",
    "dirichlet_process_mixture",
    "friedman1_regression",
    "friedman2_regression",
    "friedman3_regression",
    "hierarchical",
    "hypercube_classification",
    "interactions",
    "linear_regression",
    "make_uniform_blobs",
    "make_uniform_linear_regression",
    "mixed_table",
    "moons_classification",
    "multi_label",
    "ranking",
    "recommender_logs",
    "s_curve",
    "sparse_parity",
    "sparse_uncorrelated",
    "spirals_classification",
    "survival",
    "swiss_roll",
]

from startorch.datasets.tabular.classification import (
    blobs_classification,
    checkerboard_classification,
    classification,
    hypercube_classification,
    make_uniform_blobs,
    multi_label,
    sparse_parity,
)
from startorch.datasets.tabular.clusters import dirichlet_process_mixture
from startorch.datasets.tabular.geometry import (
    circles_classification,
    moons_classification,
    s_curve,
    spirals_classification,
    swiss_roll,
)
from startorch.datasets.tabular.hierarchical import hierarchical
from startorch.datasets.tabular.mixed import mixed_table
from startorch.datasets.tabular.other import anomaly, interactions, ranking, survival
from startorch.datasets.tabular.recommendation import recommender_logs
from startorch.datasets.tabular.regression import (
    friedman1_regression,
    friedman2_regression,
    friedman3_regression,
    linear_regression,
    make_uniform_linear_regression,
    sparse_uncorrelated,
)
