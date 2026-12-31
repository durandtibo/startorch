r"""Check the laws of the samplers with Kolmogorov-Smirnov tests."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch.random import (
    bernoulli,
    beta,
    binomial,
    cauchy,
    dirichlet,
    exponential,
    gamma,
    half_cauchy,
    half_normal,
    laplace,
    log_normal,
    multivariate_normal,
    negative_binomial,
    normal,
    pareto,
    poisson,
    student_t,
    weibull,
)
from startorch.random.laws import (
    CAUCHY,
    EXPONENTIAL,
    HALF_CAUCHY,
    HALF_NORMAL,
    LAPLACE,
    NORMAL,
    Law,
    sample_truncated,
)
from startorch.tensor import LowRank

if TYPE_CHECKING:
    from collections.abc import Callable

NUM_SAMPLES = 10000
# critical value of the Kolmogorov-Smirnov statistic at the 1% level
CRITICAL_VALUE = 1.63 / math.sqrt(NUM_SAMPLES)


def ks_statistic(values: torch.Tensor, cdf: Callable[[torch.Tensor], torch.Tensor]) -> float:
    expected = cdf(values.sort().values)
    n = values.numel()
    ranks = torch.arange(n + 1, dtype=torch.float64) / n
    return max((ranks[1:] - expected).max().item(), (expected - ranks[:-1]).max().item())


@pytest.mark.parametrize(
    ("law", "min_value", "max_value"),
    [
        (NORMAL, -math.inf, math.inf),
        (NORMAL, 0.5, 1.5),
        (NORMAL, -1.5, -0.5),
        (NORMAL, 9.0, 10.0),
        (NORMAL, -10.0, -9.0),
        (HALF_NORMAL, 0.0, math.inf),
        (HALF_NORMAL, 9.0, 10.0),
        (CAUCHY, -math.inf, math.inf),
        (CAUCHY, -2.0, 2.0),
        (CAUCHY, 100.0, 200.0),
        (HALF_CAUCHY, 0.0, math.inf),
        (HALF_CAUCHY, 1.0, 4.0),
        (EXPONENTIAL, 0.0, math.inf),
        (EXPONENTIAL, 1.0, 5.0),
        (EXPONENTIAL, 50.0, 51.0),
        (LAPLACE, -math.inf, math.inf),
        (LAPLACE, -1.0, 2.0),
        (LAPLACE, 20.0, 21.0),
        (LAPLACE, -21.0, -20.0),
    ],
)
def test_sample_truncated_law(law: Law, min_value: float, max_value: float) -> None:
    values = sample_truncated(
        law,
        loc=0.0,
        scale=1.0,
        min_value=min_value,
        max_value=max_value,
        size=(NUM_SAMPLES,),
        rng=make_torch_generator(1),
    ).double()
    low = torch.tensor(min_value, dtype=torch.float64)
    high = torch.tensor(max_value, dtype=torch.float64)

    def cdf(x: torch.Tensor) -> torch.Tensor:
        # the survival function keeps the precision in the upper tail
        if min_value > 0:
            return (law.sf(low) - law.sf(x)) / (law.sf(low) - law.sf(high))
        return (law.cdf(x) - law.cdf(low)) / (law.cdf(high) - law.cdf(low))

    assert ks_statistic(values, cdf) < CRITICAL_VALUE


def full(value: float) -> torch.Tensor:
    return torch.full((5000,), value)


@pytest.mark.parametrize(
    "values",
    [
        lambda rng: normal(
            full(0.0), full(1.0), min_value=full(9.0), max_value=full(10.0), rng=rng
        ),
        lambda rng: log_normal(
            full(0.0), full(1.0), min_value=full(1e4), max_value=full(1e5), rng=rng
        ),
        lambda rng: half_normal(full(1.0), max_value=full(1e-3), rng=rng),
        lambda rng: cauchy(full(0.0), full(1.0), min_value=full(1e8), max_value=full(2e8), rng=rng),
        lambda rng: half_cauchy(full(1.0), max_value=full(1e-3), rng=rng),
        lambda rng: exponential(full(1.0), max_value=full(1e-3), rng=rng),
    ],
)
def test_truncated_functions_do_not_collapse(
    values: Callable[[torch.Generator], torch.Tensor],
) -> None:
    assert values(make_torch_generator(1)).unique().numel() > 100


def test_negative_binomial_mean_and_variance() -> None:
    values = negative_binomial(
        torch.full((100000,), 3.0), torch.full((100000,), 0.25), rng=make_torch_generator(1)
    )
    # mean = r (1 - p) / p = 9, variance = mean / p = 36
    assert torch.allclose(
        torch.stack([values.mean(), values.var()]), torch.tensor([9.0, 36.0]), rtol=0.03
    )


def test_beta_mean_and_variance() -> None:
    values = beta(
        torch.full((100000,), 2.0), torch.full((100000,), 3.0), rng=make_torch_generator(1)
    )
    # mean = a / (a + b), variance = a b / ((a + b)^2 (a + b + 1))
    assert torch.allclose(
        torch.stack([values.mean(), values.var()]), torch.tensor([0.4, 0.04]), rtol=0.03
    )


def test_gamma_mean_and_variance() -> None:
    values = gamma(
        torch.full((100000,), 3.0), torch.full((100000,), 2.0), rng=make_torch_generator(1)
    )
    # mean = concentration / rate, variance = concentration / rate^2
    assert torch.allclose(
        torch.stack([values.mean(), values.var()]), torch.tensor([1.5, 0.75]), rtol=0.03
    )


def test_student_t_variance() -> None:
    values = student_t(
        torch.full((100000,), 10.0),
        torch.zeros(100000),
        torch.ones(100000),
        rng=make_torch_generator(1),
    )
    # variance = df / (df - 2)
    assert torch.allclose(values.var(), torch.tensor(1.25), rtol=0.03)


def test_laplace_unbounded_law() -> None:
    values = laplace(torch.zeros(NUM_SAMPLES), torch.ones(NUM_SAMPLES), rng=make_torch_generator(1))
    cdf = LAPLACE.cdf
    assert ks_statistic(values.double(), cdf) < CRITICAL_VALUE


@pytest.mark.parametrize(("min_value", "max_value"), [(0.0, math.inf), (0.5, 1.5)])
def test_weibull_law(min_value: float, max_value: float) -> None:
    values = weibull(
        torch.full((NUM_SAMPLES,), 2.0),
        torch.full((NUM_SAMPLES,), 3.0),
        min_value=torch.full((NUM_SAMPLES,), min_value),
        max_value=torch.full((NUM_SAMPLES,), max_value),
        rng=make_torch_generator(1),
    ).double()

    def law(x: torch.Tensor) -> torch.Tensor:
        return -torch.expm1(-((x / 3.0) ** 2))

    low, high = (law(torch.tensor(v, dtype=torch.float64)) for v in (min_value, max_value))
    assert ks_statistic(values, lambda x: (law(x) - low) / (high - low)) < CRITICAL_VALUE


@pytest.mark.parametrize(("min_value", "max_value"), [(3.0, math.inf), (4.0, 6.0)])
def test_pareto_law(min_value: float, max_value: float) -> None:
    values = pareto(
        torch.full((NUM_SAMPLES,), 2.0),
        torch.full((NUM_SAMPLES,), 3.0),
        min_value=torch.full((NUM_SAMPLES,), min_value),
        max_value=torch.full((NUM_SAMPLES,), max_value),
        rng=make_torch_generator(1),
    ).double()

    def law(x: torch.Tensor) -> torch.Tensor:
        return 1.0 - (3.0 / x) ** 2

    low, high = (law(torch.tensor(v, dtype=torch.float64)) for v in (min_value, max_value))
    assert ks_statistic(values, lambda x: (law(x) - low) / (high - low)) < CRITICAL_VALUE


def test_multivariate_normal_covariance() -> None:
    covariance = torch.tensor([[2.0, 0.6], [0.6, 1.0]])
    values = multivariate_normal(torch.zeros(100000, 2), covariance, rng=make_torch_generator(1))
    assert torch.allclose(torch.cov(values.T), covariance, atol=0.03)


def test_dirichlet_mean() -> None:
    values = dirichlet(torch.tensor([1.0, 2.0, 5.0]).expand(100000, 3), rng=make_torch_generator(1))
    assert torch.allclose(values.mean(dim=0), torch.tensor([0.125, 0.25, 0.625]), atol=0.005)


def test_low_rank_covariance() -> None:
    values = LowRank([[1.0], [2.0]], noise_std=0.5).generate(
        (100000, 2), rng=make_torch_generator(1)
    )
    # factor @ factor.T + noise_std^2 I
    expected = torch.tensor([[1.25, 2.0], [2.0, 4.25]])
    assert torch.allclose(torch.cov(values.T), expected, rtol=0.03)


def test_poisson_mean_and_variance() -> None:
    values = poisson(torch.full((100000,), 4.0), rng=make_torch_generator(1))
    assert values.mean().item() == pytest.approx(4.0, rel=0.02)
    assert values.var().item() == pytest.approx(4.0, rel=0.03)


def test_bernoulli_mean() -> None:
    values = bernoulli(torch.full((100000,), 0.3), rng=make_torch_generator(1))
    assert values.mean().item() == pytest.approx(0.3, rel=0.02)


def test_binomial_mean_and_variance() -> None:
    values = binomial(
        torch.full((100000,), 10.0), torch.full((100000,), 0.3), rng=make_torch_generator(1)
    )
    assert values.mean().item() == pytest.approx(3.0, rel=0.02)
    assert values.var().item() == pytest.approx(2.1, rel=0.03)
