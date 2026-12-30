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

if TYPE_CHECKING:
    from startorch.example import ExampleGenerator

GENERATORS = {
    "blobs": e.BlobsClassification([[0.0, 0.0], [5.0, 5.0]]),
    "choice": e.Choice([e.Fields({"a": t.Uniform()}), e.Fields({"a": t.Normal()})]),
    "circles": e.CirclesClassification(noise_std=0.1),
    "friedman1": e.Friedman1Regression(noise_std=0.1, feature_size=5),
    "friedman2": e.Friedman2Regression(noise_std=0.1),
    "friedman3": e.Friedman3Regression(noise_std=0.1),
    "hypercube": e.HypercubeClassification(num_classes=2, feature_size=3),
    "linear": e.LinearRegression(weights=[1.0, 2.0], noise_std=0.1),
    "moons": e.MoonsClassification(noise_std=0.1),
    "periodic": e.Periodic(e.Fields({"a": t.Uniform()}), period=2),
    "sparse": e.SparseUncorrelated(noise_std=0.1),
    "swissroll": e.SwissRoll(noise_std=0.1),
}
EXPECTED: dict[str, dict] = {
    "blobs": {
        "target": [[0, 1], [0, 1]],
        "feature": [
            [[-0.829319179, -1.61370695], [4.78529549, 5.29893541]],
            [[-0.0106964214, -1.24917865], [3.77160335, 5.52941132]],
        ],
    },
    "choice": {"a": [[0.390448213, 0.600895345], [0.256572485, 0.793641329]]},
    "circles": {
        "target": [[1, 1], [0, 0]],
        "feature": [
            [[-0.579179883, -0.0637996271], [0.687714398, -0.0186328292]],
            [[1.03366899, 0.0128809409], [-0.976553857, 0.0230334085]],
        ],
    },
    "friedman1": {
        "target": [[17.5645123, 16.5354118], [22.0752392, 15.0435314]],
        "feature": [
            [
                [0.882269263, 0.915003955, 0.38286376, 0.959305644, 0.390448213],
                [0.600895345, 0.256572485, 0.793641329, 0.940771461, 0.133185923],
            ],
            [
                [0.934598088, 0.59357965, 0.869404435, 0.567715287, 0.741094053],
                [0.429404497, 0.885442913, 0.573904455, 0.266580045, 0.627449155],
            ],
        ],
    },
    "friedman2": {
        "target": [[626.695679, 286.800659], [334.354828, 785.354004]],
        "feature": [
            [
                [88.2269287, 1620.43994, 0.38286376, 10.5930567],
                [39.0448227, 1107.30334, 0.256572485, 8.93641281],
            ],
            [
                [94.0771484, 343.23999, 0.934598088, 6.93579674],
                [86.9404449, 1053.09937, 0.741094053, 5.29404497],
            ],
        ],
    },
    "friedman3": {
        "target": [[1.47570121, 1.46095526], [1.3390193, 1.54079092]],
        "feature": [
            [
                [88.2269287, 1620.43994, 0.38286376, 10.5930567],
                [39.0448227, 1107.30334, 0.256572485, 8.93641281],
            ],
            [
                [94.0771484, 343.23999, 0.934598088, 6.93579674],
                [86.9404449, 1053.09937, 0.741094053, 5.29404497],
            ],
        ],
    },
    "hypercube": {
        "target": [[0, 1], [0, 0]],
        "feature": [
            [[1.04689252, 0.0460666083, -0.224571273], [-0.0372656584, 1.44164026, -0.127599403]],
            [[1.09233141, 0.0534701757, 0.106980935], [1.16187143, 0.222058058, -0.337959796]],
        ],
    },
    "linear": {
        "target": [[0.640474916, 0.721863508], [-1.44202244, 1.01314306]],
        "feature": [
            [[0.336690366, 0.128809407], [0.234462366, 0.23033303]],
            [[-1.12285638, -0.186328292], [2.20820141, -0.637997031]],
        ],
    },
    "moons": {
        "target": [[1, 1], [0, 0]],
        "feature": [
            [[2.22082019, 0.436200351], [-0.112285636, 0.481367171]],
            [[1.03366899, 0.0128809409], [-0.976553738, 0.0230332166]],
        ],
    },
    "periodic": {"a": [[0.882269263, 0.915003955], [0.38286376, 0.959305644]]},
    "sparse": {
        "target": [[6.30449724, 0.729198933], [5.48916769, -1.37179542]],
        "feature": [
            [
                [1.92691505, 1.48728418, 0.900717199, -2.10552144],
                [0.678418458, -1.23454499, -0.0430674814, -1.60466695],
            ],
            [
                [-0.752136171, 1.64872289, -0.392478645, -1.40360677],
                [-0.727881253, -0.559429884, -0.768838942, 0.76244539],
            ],
        ],
    },
    "swissroll": {
        "target": [[13.0275812, 13.3360987], [8.32079506, 13.7536316]],
        "feature": [
            [[11.554101, 8.18077946, 6.01851749], [9.51285172, 12.6649675, 9.30786037]],
            [[-3.69122481, 5.46895838, 7.54155684], [4.97764635, 16.5675716, 12.850193]],
        ],
    },
}


@pytest.mark.parametrize("name", GENERATORS)
def test_golden_values(name: str) -> None:
    generator: ExampleGenerator = GENERATORS[name]
    data = generator.generate((2, 2), rng=make_torch_generator(42))
    assert objects_are_allclose(
        data, {key: torch.tensor(value) for key, value in EXPECTED[name].items()}, atol=1e-6
    )
