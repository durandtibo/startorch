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

from startorch import example as e, tensor as t
from startorch.compose import Choice, Periodic
from startorch.core import Generator

if TYPE_CHECKING:
    from startorch.core import Generator

GENERATORS = {
    "blobs": e.tabular.BlobsClassification([[0.0, 0.0], [5.0, 5.0]]),
    "choice": Choice([e.Graph({"a": t.Uniform()}), e.Graph({"a": t.Normal()})]),
    "circles": e.tabular.CirclesClassification(noise_std=0.1),
    "friedman1": e.tabular.Friedman1Regression(noise_std=0.1, feature_size=5),
    "friedman2": e.tabular.Friedman2Regression(noise_std=0.1),
    "friedman3": e.tabular.Friedman3Regression(noise_std=0.1),
    "hypercube": e.tabular.HypercubeClassification(num_classes=2, feature_size=3),
    "linear": e.tabular.LinearRegression(weights=[1.0, 2.0], noise_std=0.1),
    "moons": e.tabular.MoonsClassification(noise_std=0.1),
    "periodic": Periodic(e.Graph({"a": t.Uniform()}), period=2),
    "sparse": e.tabular.SparseUncorrelated(noise_std=0.1),
    "swissroll": e.tabular.SwissRoll(noise_std=0.1),
}
EXPECTED: dict[str, dict] = {
    "blobs": {
        "target": [[0, 1], [0, 1]],
        "feature": [
            [[-0.249354824, -0.520120978], [5.15035391, 4.06928349]],
            [[-0.85469836, -0.165688902], [2.44480515, 5.62202597]],
        ],
    },
    "choice": {
        "a": [[-0.281514674, -0.32981354], [0.70816493, 0.286857784]],
    },
    "circles": {
        "target": [[0, 1], [1, 0]],
        "feature": [
            [[-0.984964609, -0.0930717587], [-1.05551946, 0.0622025132]],
            [[0.71453017, -0.0165688898], [0.975064516, -0.0520120971]],
        ],
    },
    "friedman1": {
        "target": [[18.417738, 22.1882496], [16.0961838, 14.9048719]],
        "feature": [
            [
                [0.9240821, 0.932745755, 0.0400683284, 0.698455572, 0.604925036],
                [0.796862185, 0.687840641, 0.122449994, 0.894316912, 0.112046778],
            ],
            [
                [0.851424456, 0.785758138, 0.176208615, 0.491456449, 0.089323163],
                [0.125223875, 0.50578624, 0.134315014, 0.74479562, 0.579761088],
            ],
        ],
    },
    "friedman2": {
        "target": [[113.584518, 983.660828], [277.652985, 84.6960526]],
        "feature": [
            [
                [92.4082108, 1649.42346, 0.0400683284, 7.98455572],
                [60.4925041, 1427.44019, 0.687840641, 2.22449994],
            ],
            [
                [89.431694, 308.706482, 0.851424456, 8.85758114],
                [17.6208611, 928.520813, 0.089323163, 2.25223875],
            ],
        ],
    },
    "friedman3": {
        "target": [[0.59591347, 1.45725131], [1.25786769, 1.26837909]],
        "feature": [
            [
                [92.4082108, 1649.42346, 0.0400683284, 7.98455572],
                [60.4925041, 1427.44019, 0.687840641, 2.22449994],
            ],
            [
                [89.431694, 308.706482, 0.851424456, 8.85758114],
                [17.6208611, 928.520813, 0.089323163, 2.25223875],
            ],
        ],
    },
    "hypercube": {
        "target": [[0, 1], [0, 1]],
        "feature": [[[1.0, -0.0, 0.0], [-0.0, 1.0, -0.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, -0.0]]],
    },
    "linear": {
        "target": [[0.386426091, -1.42322576], [4.06146908, 0.274229079]],
        "feature": [
            [[-0.686669707, 0.549015641], [0.62960726, -1.00041044]],
            [[1.03106821, 1.5076828], [-1.33526766, 0.851284206]],
        ],
    },
    "moons": {
        "target": [[0, 1], [1, 0]],
        "feature": [
            [[-0.984964609, -0.0930717587], [1.74448049, 0.562202632]],
            [[-0.0854698345, 0.483431101], [0.975064516, -0.0520120971]],
        ],
    },
    "periodic": {
        "a": [[0.593409121, 0.00849056244], [0.826838017, 0.0814940333]],
    },
    "sparse": {
        "target": [[4.4476676, -6.13330936], [4.34747458, -0.849694371]],
        "feature": [
            [
                [1.78823709, 1.77107656, 0.170160621, 0.3449772],
                [0.609481692, -1.78285289, 1.29185653, 0.360907018],
            ],
            [
                [-1.39943349, 1.50394094, -0.229851484, -1.50952518],
                [1.21897161, 0.0957970172, 0.812151313, 0.361923784],
            ],
        ],
    },
    "swissroll": {
        "target": [[10.6143999, 11.2028875], [6.75508356, 12.4347782]],
        "feature": [
            [[-3.97360706, 11.4504032, -9.83755112], [2.21283484, 6.95556784, -10.9795752]],
            [[5.76128054, 2.26515913, 3.11675692], [12.3896446, 1.46180749, -1.66066325]],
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
