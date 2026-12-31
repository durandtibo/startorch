r"""Golden values of the example generators: ``seed -> output``.

A change of these values is a change of the random draws. It has to be
reviewed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose
from coola.random import make_torch_generator

from startorch import compose, example as e, tensor as t
from startorch.compose import Choice, Periodic
from startorch.core import Generator

if TYPE_CHECKING:
    from startorch.core import Generator

GENERATORS = {
    "blobs": e.tabular.BlobsClassification([[0.0, 0.0], [5.0, 5.0]]),
    "choice": Choice([compose.Graph({"a": t.Uniform()}), compose.Graph({"a": t.Normal()})]),
    "circles": e.tabular.CirclesClassification(noise_std=0.1),
    "friedman1": e.tabular.Friedman1Regression(noise_std=0.1, feature_size=5),
    "friedman2": e.tabular.Friedman2Regression(noise_std=0.1),
    "friedman3": e.tabular.Friedman3Regression(noise_std=0.1),
    "hypercube": e.tabular.HypercubeClassification(num_classes=2, feature_size=3),
    "linear": e.tabular.LinearRegression(weights=[1.0, 2.0], noise_std=0.1),
    "moons": e.tabular.MoonsClassification(noise_std=0.1),
    "periodic": Periodic(compose.Graph({"a": t.Uniform()}), period=2),
    "sparse": e.tabular.SparseUncorrelated(noise_std=0.1),
    "swissroll": e.tabular.SwissRoll(noise_std=0.1),
}
EXPECTED: dict[str, dict] = {
    "blobs": {
        "target": [[1, 0], [0, 1]],
        "feature": [
            [[4.70247078, 4.44526243], [-0.39931953, 0.476536125]],
            [[-0.000755510526, 1.61566877], [5.07301235, 3.6960609]],
        ],
    },
    "choice": {
        "a": [[0.437218249, 0.236022949], [0.905864418, 0.407474041]],
    },
    "circles": {
        "target": [[0, 0], [1, 1]],
        "feature": [
            [[0.97024709, -0.055473756], [-1.03993201, 0.0476535261]],
            [[0.799924433, 0.161566883], [-0.792698801, -0.130393982]],
        ],
    },
    "friedman1": {
        "target": [[18.102951, 5.72671795], [16.8936481, 9.74402618]],
        "feature": [
            [
                [0.67443949, 0.305749118, 0.16861397, 0.750680208, 0.479005575],
                [0.465079844, 0.0888756514, 0.214910269, 0.0507198572, 0.470912397],
            ],
            [
                [0.00805950165, 0.760893583, 0.911887288, 0.856837869, 0.955906928],
                [0.244262576, 0.845647991, 0.797048271, 0.116302788, 0.145053148],
            ],
        ],
    },
    "friedman2": {
        "target": [[125.108162, 92.0696564], [8.77763462, 1461.05371]],
        "feature": [
            [
                [67.4439468, 625.144104, 0.16861397, 8.50680161],
                [47.9005585, 885.431213, 0.0888756514, 3.14910269],
            ],
            [
                [5.07198572, 894.959473, 0.00805950165, 8.60893631],
                [91.1887283, 1525.41821, 0.955906928, 3.44262576],
            ],
        ],
    },
    "friedman3": {
        "target": [[0.97184509, 0.968528926], [0.91799897, 1.55599427]],
        "feature": [
            [
                [67.4439468, 625.144104, 0.16861397, 8.50680161],
                [47.9005585, 885.431213, 0.0888756514, 3.14910269],
            ],
            [
                [5.07198572, 894.959473, 0.00805950165, 8.60893631],
                [91.1887283, 1525.41821, 0.955906928, 3.44262576],
            ],
        ],
    },
    "hypercube": {
        "target": [[1, 1], [1, 1]],
        "feature": [[[-0.0, 1.0, -0.0], [0.0, 1.0, 0.0]], [[0.0, 1.0, 0.0], [-0.0, 1.0, -0.0]]],
    },
    "linear": {
        "target": [[0.367251217, -2.02050018], [0.0646727681, 2.4161315]],
        "feature": [
            [[-0.733839035, 0.565421581], [0.776756465, -1.37089145]],
            [[-0.30294168, 0.203773201], [-0.403612614, 1.38604522]],
        ],
    },
    "moons": {
        "target": [[0, 0], [1, 1]],
        "feature": [
            [[0.97024709, -0.055473756], [-1.03993201, 0.0476535261]],
            [[-7.55510555e-05, 0.661566854], [2.00730133, 0.369606137]],
        ],
    },
    "periodic": {
        "a": [[0.582781255, 0.938993216], [0.784948528, 0.0723558068]],
    },
    "sparse": {
        "target": [[-1.67207944, 1.43980074], [3.17273402, -3.11130714]],
        "feature": [
            [
                [1.42270422, -0.840080738, 0.606939733, 0.113993235],
                [0.971361637, 0.695761323, 0.415000886, 0.0250719059],
            ],
            [
                [0.469389349, 0.155268103, 0.0307613276, -1.66284204],
                [-0.600406885, -0.875894845, -0.118008725, 0.695187747],
            ],
        ],
    },
    "swissroll": {
        "target": [[12.7310352, 8.18481064], [13.9552994, 5.63248777]],
        "feature": [
            [[12.5290756, 17.6391621, 2.04695821], [-2.61099553, 12.44065, 7.90254307]],
            [[2.53134966, 9.14335918, 13.7445192], [4.43717718, 9.77556229, -3.51804757]],
        ],
    },
}


@pytest.mark.parametrize("name", GENERATORS)
def test_golden_values(name: str) -> None:
    generator: Generator = GENERATORS[name]
    data = generator.generate((2, 2), rng=make_torch_generator(42))
    assert objects_are_allclose(
        data, {key: torch.tensor(value) for key, value in EXPECTED[name].items()}, atol=1e-6
    )
