r"""Check that the laws of ``startorch.laws`` have the same distributions as
the functions of ``startorch.random`` that they replace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch

from startorch import laws, random

if TYPE_CHECKING:
    from startorch.core import Law

NUM_EXAMPLES = 100_000


def tensor(value: float) -> torch.Tensor:
    return torch.full((NUM_EXAMPLES,), float(value))


CASES: list[tuple[Any, list[float], Law]] = [
    (random.asinh_uniform, [-10.0, 100.0], laws.AsinhUniform(-10.0, 100.0)),
    (random.bernoulli, [0.3], laws.Bernoulli(0.3)),
    (random.beta, [2.0, 3.0], laws.Beta(2.0, 3.0)),
    (random.binomial, [10, 0.3], laws.Binomial(10, 0.3)),
    (random.cauchy, [1.0, 2.0], laws.Cauchy(1.0, 2.0)),
    (random.exponential, [2.0], laws.Exponential(2.0)),
    (random.gamma, [2.0, 3.0], laws.Gamma(2.0, 3.0)),
    (random.half_cauchy, [2.0], laws.HalfCauchy(2.0)),
    (random.half_normal, [2.0], laws.HalfNormal(2.0)),
    (random.laplace, [1.0, 2.0], laws.Laplace(1.0, 2.0)),
    (random.log_normal, [0.5, 0.5], laws.LogNormal(0.5, 0.5)),
    (random.log_uniform, [0.1, 10.0], laws.LogUniform(0.1, 10.0)),
    (random.negative_binomial, [4.0, 0.3], laws.NegativeBinomial(4.0, 0.3)),
    (random.normal, [1.0, 2.0], laws.Normal(1.0, 2.0)),
    (random.pareto, [3.0, 2.0], laws.Pareto(3.0, 2.0)),
    (random.poisson, [3.0], laws.Poisson(3.0)),
    (random.student_t, [5.0, 1.0, 2.0], laws.StudentT(5.0, 1.0, 2.0)),
    (random.uniform, [-1.0, 3.0], laws.Uniform(-1.0, 3.0)),
    (random.weibull, [2.0, 3.0], laws.Weibull(2.0, 3.0)),
]


@pytest.mark.parametrize(
    ("function", "parameters", "law"), CASES, ids=[case[0].__name__ for case in CASES]
)
def test_law_same_quantiles_as_function(function: Any, parameters: list[float], law: Law) -> None:
    levels = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
    old = function(*(tensor(value) for value in parameters), rng=torch.Generator().manual_seed(1))
    new = law.sample(NUM_EXAMPLES, rng=2)
    assert torch.allclose(
        new.float().quantile(levels), old.float().quantile(levels), rtol=0.05, atol=0.05
    )


@pytest.mark.parametrize(
    ("function", "law"),
    [
        (random.cauchy, laws.Cauchy()),
        (random.half_cauchy, laws.HalfCauchy()),
        (random.normal, laws.Normal()),
        (random.laplace, laws.Laplace()),
    ],
)
def test_truncated_same_quantiles_as_bounded_function(function: Any, law: Law) -> None:
    levels = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
    parameters = [tensor(1.0)] if law.inputs.keys() == {"scale"} else [tensor(0.0), tensor(1.0)]
    old = function(
        *parameters,
        min_value=tensor(1.0),
        max_value=tensor(3.0),
        rng=torch.Generator().manual_seed(1),
    )
    new = laws.Truncated(law, 1.0, 3.0).sample(NUM_EXAMPLES, rng=2)
    assert torch.allclose(new.quantile(levels), old.quantile(levels), atol=0.02)
