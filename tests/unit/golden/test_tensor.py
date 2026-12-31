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
            [[0.323306084, -0.459279895], [-0.943382144, 0.523822427]],
        ),
        (t.LogUniform(0.1, 10.0), [[2.1052618, 0.347312272], [0.113924697, 3.34058428]]),
        (t.AsinhUniform(-10.0, 10.0), [[1.12844086, -1.85537994], [-8.43022728, 2.30064678]]),
        (t.Integer(0, 100), [[29, 22], [57, 1]]),
        (t.Normal(), [[-0.19224979, 0.690380752], [-0.148118511, -0.0793759078]]),
        (
            t.Normal(min_value=1.0, max_value=2.0),
            [[1.53330088, 1.61156082], [1.27393317, 1.965891]],
        ),
        (t.HalfNormal(), [[0.19224979, 0.690380752], [0.148118511, 0.0793759078]]),
        (t.LogNormal(), [[0.82510072, 1.99447477], [0.862328887, 0.923692644]]),
        (t.Cauchy(), [[-0.75957948, -1.15994811], [0.251058489, -22.6883354]]),
        (t.HalfCauchy(), [[0.75957948, 1.15994811], [0.251058489, 22.6883354]]),
        (t.Exponential(), [[0.347042441, 0.256792784], [0.863452017, 0.0141198132]]),
        (t.Poisson(3.0), [[2.0, 0.0], [1.0, 3.0]]),
        (t.Multinomial([1.0, 2.0, 3.0]), [[0, 0], [0, 0]]),
        (
            t.Normal(mean=t.Uniform(-1.0, 1.0), std=t.Uniform(0.5, 1.5)),
            [[-0.837455392, 1.43035245], [-1.04676652, 0.500458419]],
        ),
        (
            Choice([t.Uniform(), t.Normal()]),
            [[0.589370906, -0.399894476], [0.356678545, 0.320112228]],
        ),
        (
            Map(op.Add(), [t.Normal(), 1.0]),
            [[2.50798774, -0.984233022], [0.564146042, 0.987783492]],
        ),
        (t.Bernoulli(0.5), [[0.0, 1.0], [1.0, 0.0]]),
        (t.Binomial(10, 0.5), [[3.0, 4.0], [4.0, 7.0]]),
        (t.NegativeBinomial(3.0, 0.5), [[2.0, 4.0], [5.0, 4.0]]),
        (t.Beta(2.0, 3.0), [[0.26536715, 0.363214076], [0.228380382, 0.356650144]]),
        (t.Gamma(2.0, 3.0), [[0.476863116, 0.908753216], [0.665991962, 0.781330645]]),
        (t.StudentT(3.0), [[-0.195727184, 0.639856637], [-0.264628172, -0.0895408243]]),
        (t.Laplace(), [[0.155884996, 0.118980482], [0.462987661, -0.443407655]]),
        (t.Weibull(2.0), [[0.589103103, 0.506747246], [0.929221213, 0.118826821]]),
        (t.Pareto(2.0), [[1.18948591, 1.13700366], [1.53991318, 1.00708485]]),
        (
            t.MultivariateNormal(covariance=[[1.0, 0.5], [0.5, 1.0]]),
            [[-0.19224979, 0.50176239], [-0.148118511, -0.142800808]],
        ),
        (t.Dirichlet([1.0, 2.0]), [[0.16062212, 0.83937788], [0.273791462, 0.726208508]]),
        (
            t.LowRank([[1.0], [2.0]], noise_std=0.1),
            [[-0.217185274, -0.436511666], [0.705416143, 1.28768981]],
        ),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, list) else "",
)
def test_golden_values(generator: Generator, expected: list) -> None:
    values = generator.generate((2, 2), rng=make_torch_generator(42))
    assert torch.allclose(values.double(), torch.tensor(expected, dtype=torch.float64))
