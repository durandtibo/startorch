r"""Golden values of the tensor generators: ``seed -> output``.

A change of these values is a change of the random draws. It has to be
reviewed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch import tensor as t

if TYPE_CHECKING:
    from startorch.tensor import TensorGenerator


@pytest.mark.parametrize(
    ("generator", "expected"),
    [
        (
            t.Uniform(-1.0, 1.0),
            [[0.7645385265, 0.8300079107], [-0.234272480, 0.9186112881]],
        ),
        (t.LogUniform(0.1, 10.0), [[5.814850807, 6.760952473], [0.583079159, 8.291082382]]),
        (t.AsinhUniform(-10.0, 10.0), [[4.898106575, 5.980378628], [-0.761599779, 7.822417736]]),
        (t.Integer(0, 100), [[5, 6], [12, 5]]),
        (t.Normal(), [[0.336690366, 0.128809407], [0.234462366, 0.230333030]]),
        (
            t.Normal(min_value=1.0, max_value=2.0),
            [[1.871273041, 1.862022638], [1.755977631, 1.882323623]],
        ),
        (t.HalfNormal(), [[0.336690366, 0.128809407], [0.234462366, 0.230333030]]),
        (t.LogNormal(), [[1.400305390, 1.137473345], [1.264228821, 1.259019256]]),
        (t.Cauchy(), [[-5.412487507, -4.993700981], [-2.444874287, -5.998639584]]),
        (t.HalfCauchy(), [[5.412487507, 4.993700981], [2.444874287, 5.998639584]]),
        (t.Exponential(), [[0.059914015, 0.064976126], [0.131916776, 0.054012951]]),
        (t.Poisson(3.0), [[1.0, 1.0], [4.0, 1.0]]),
        (t.Multinomial([1.0, 2.0, 3.0]), [[0, 0], [0, 0]]),
        (
            t.Normal(mean=t.Uniform(-1.0, 1.0), std=t.Uniform(0.5, 1.5)),
            [[-0.235306919, 0.624879956], [1.436391950, 0.093271971]],
        ),
        (
            t.Choice([t.Uniform(), t.Normal()]),
            [[0.390448213, 0.600895345], [0.256572485, 0.793641329]],
        ),
        (t.Add([t.Normal(), 1.0]), [[1.336690426, 1.128809452], [1.234462380, 1.230333090]]),
        (t.Bernoulli(0.5), [[0.0, 0.0], [1.0, 0.0]]),
        (t.Binomial(10, 0.5), [[2.0, 5.0], [5.0, 5.0]]),
        (t.NegativeBinomial(3.0, 0.5), [[1.0, 2.0], [2.0, 0.0]]),
        (t.Beta(2.0, 3.0), [[0.42609936, 0.200879127], [0.427619547, 0.825665832]]),
        (t.Gamma(2.0, 3.0), [[0.713404596, 0.612850249], [0.198906422, 0.479168326]]),
        (t.StudentT(3.0), [[0.722695708, 0.159624413], [0.21770975, 0.23189044]]),
        (t.Laplace(), [[-0.686996698, -0.582786202], [-2.974427462, -2.58758378]]),
        (t.Weibull(2.0), [[0.244773403, 0.254904151], [0.363203496, 0.23240687]]),
        (t.Pareto(2.0), [[1.03041029, 1.033021569], [1.06818223, 1.027374506]]),
        (
            t.MultivariateNormal(covariance=[[1.0, 0.5], [0.5, 1.0]]),
            [[0.336690366, 0.279897392], [0.234462366, 0.316705436]],
        ),
        (t.Dirichlet([1.0, 2.0]), [[0.347948879, 0.652051151], [0.068620212, 0.931379795]]),
        (
            t.LowRank([[1.0], [2.0]], noise_std=0.1),
            [[0.360136598, 0.696414053], [0.016523771, 0.238985986]],
        ),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, list) else "",
)
def test_golden_values(generator: TensorGenerator, expected: list) -> None:
    values = generator.generate((2, 2), rng=make_torch_generator(42))
    assert torch.allclose(values.double(), torch.tensor(expected, dtype=torch.float64))
