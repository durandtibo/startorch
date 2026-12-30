r"""Check the laws of the samplers with Kolmogorov-Smirnov tests."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch

from startorch.random import (
    rand_trunc_cauchy,
    rand_trunc_exponential,
    rand_trunc_half_cauchy,
    rand_trunc_half_normal,
    rand_trunc_log_normal,
    rand_trunc_normal,
)
from startorch.random.laws import (
    CAUCHY,
    EXPONENTIAL,
    HALF_CAUCHY,
    HALF_NORMAL,
    NORMAL,
    Law,
    sample_truncated,
)
from startorch.utils.seed import get_torch_generator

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
        rng=get_torch_generator(1),
    ).double()
    low = torch.tensor(min_value, dtype=torch.float64)
    high = torch.tensor(max_value, dtype=torch.float64)

    def cdf(x: torch.Tensor) -> torch.Tensor:
        # the survival function keeps the precision in the upper tail
        if min_value > 0:
            return (law.sf(low) - law.sf(x)) / (law.sf(low) - law.sf(high))
        return (law.cdf(x) - law.cdf(low)) / (law.cdf(high) - law.cdf(low))

    assert ks_statistic(values, cdf) < CRITICAL_VALUE


@pytest.mark.parametrize(
    "values",
    [
        lambda rng: rand_trunc_normal((5000,), min_value=9.0, max_value=10.0, rng=rng),
        lambda rng: rand_trunc_log_normal((5000,), min_value=1e4, max_value=1e5, rng=rng),
        lambda rng: rand_trunc_half_normal((5000,), max_value=1e-3, rng=rng),
        lambda rng: rand_trunc_cauchy((5000,), min_value=1e8, max_value=2e8, rng=rng),
        lambda rng: rand_trunc_half_cauchy((5000,), max_value=1e-3, rng=rng),
        lambda rng: rand_trunc_exponential((5000,), max_value=1e-3, rng=rng),
    ],
)
def test_truncated_functions_do_not_collapse(
    values: Callable[[torch.Generator], torch.Tensor],
) -> None:
    assert values(get_torch_generator(1)).unique().numel() > 100
