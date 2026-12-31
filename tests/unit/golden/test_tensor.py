r"""Golden values of the tensor generators: ``seed -> output``.

A change of these values is a change of the random draws. It has to be
reviewed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch import op, tensor as t
from startorch.compose import Choice, Map
from startorch.core import Generator

if TYPE_CHECKING:
    from startorch.core import Generator


@pytest.mark.parametrize(
    ("generator", "expected"),
    [
        (
            t.Uniform(-1.0, 1.0),
            [[-0.611604691, 0.0318381786], [-0.501751781, -0.657858491]],
        ),
        (t.LogUniform(0.1, 10.0), [[0.244565576, 1.07606423], [0.314954817, 0.219857618]]),
        (t.AsinhUniform(-10.0, 10.0), [[-3.04867411, 0.0956030712], [-2.13956523, -3.52441597]]),
        (t.Integer(0, 100), [[55, 99], [44, 93]]),
        (t.Normal(), [[-2.97305751, -1.04053342], [-2.21008921, 0.857051432]]),
        (
            t.Normal(min_value=1.0, max_value=2.0),
            [[1.29312038, 1.0039432], [1.38713062, 1.03442347]],
        ),
        (t.HalfNormal(), [[2.97305751, 1.04053342], [2.21008921, 0.857051432]]),
        (t.LogNormal(), [[0.0511466898, 0.35326618], [0.10969086, 2.35620308]]),
        (t.Cauchy(), [[0.169940084, 45.4221001], [-0.187107116, 5.22131395]]),
        (t.HalfCauchy(), [[0.169940084, 45.4221001], [0.187107116, 5.22131395]]),
        (t.Exponential(), [[0.806498885, 4.96089029], [0.581825376, 2.80951595]]),
        (t.Poisson(3.0), [[6.0, 2.0], [3.0, 2.0]]),
        (t.Multinomial([1.0, 2.0, 3.0]), [[2, 1], [0, 1]]),
        (
            t.Normal(mean=t.Uniform(-1.0, 1.0), std=t.Uniform(0.5, 1.5)),
            [[-2.95729423, -1.28168178], [-2.66253662, 1.49637806]],
        ),
        (
            Choice([t.Uniform(), t.Normal()]),
            [[0.187447369, 0.316291392], [0.454107463, 0.366423905]],
        ),
        (
            Map(op.Add(), [t.Normal(), 1.0]),
            [[-0.415630698, 1.00374424], [1.10235918, 0.32053411]],
        ),
        (t.Bernoulli(0.5), [[1.0, 0.0], [1.0, 1.0]]),
        (t.Binomial(10, 0.5), [[7.0, 5.0], [5.0, 6.0]]),
        (t.NegativeBinomial(3.0, 0.5), [[1.0, 2.0], [1.0, 3.0]]),
        (t.Beta(2.0, 3.0), [[0.2528162, 0.159581587], [0.234164193, 0.785420001]]),
        (t.Gamma(2.0, 3.0), [[0.217308804, 0.365996391], [0.210531726, 0.732816994]]),
        (t.StudentT(3.0), [[-4.34175587, -2.15281343], [-2.12681198, 1.21730852]]),
        (t.Laplace(), [[-0.333181858, 4.26163006], [-0.183689296, 2.6560545]]),
        (t.Weibull(2.0), [[0.898052812, 2.22730565], [0.762774765, 1.67616105]]),
        (t.Pareto(2.0), [[1.49668026, 11.9465809], [1.3376478, 4.07454062]]),
        (
            t.MultivariateNormal(covariance=[[1.0, 0.5], [0.5, 1.0]]),
            [[-2.97305751, -2.38765717], [-2.21008921, -0.362816334]],
        ),
        (t.Dirichlet([1.0, 2.0]), [[0.0292339604, 0.970766068], [0.0740339234, 0.925966084]]),
        (
            t.LowRank([[1.0], [2.0]], noise_std=0.1),
            [[-3.00281048, -6.00158882], [-1.08046532, -2.03341317]],
        ),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, list) else "",
)
def test_golden_values(generator: Generator, expected: list) -> None:
    values = generator.generate((2, 2), rng=make_torch_generator(42))
    assert torch.allclose(values.double(), torch.tensor(expected, dtype=torch.float64))
