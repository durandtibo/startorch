r"""Check that the functions of ``random`` return the default floating
data type, whatever the data type of their parameters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch import random

if TYPE_CHECKING:
    from collections.abc import Callable

DTYPES = [torch.int64, torch.float32, torch.float64]
BOUNDS = [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "law",
    [random.uniform, random.log_uniform, random.asinh_uniform],
    ids=lambda law: law.__name__,
)
def test_two_bound_law_dtype(law: Callable, dtype: torch.dtype) -> None:
    out = law(torch.ones(3, dtype=dtype), torch.full((3,), 2, dtype=dtype))
    assert out.dtype == torch.float32


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("has_min", "has_max"), BOUNDS)
@pytest.mark.parametrize(
    ("law", "num_parameters"),
    [
        (random.cauchy, 2),
        (random.normal, 2),
        (random.log_normal, 2),
        (random.exponential, 1),
        (random.half_cauchy, 1),
        (random.half_normal, 1),
        (random.pareto, 2),
        (random.weibull, 2),
        (random.laplace, 2),
    ],
)
def test_truncated_law_dtype(
    law: Callable, num_parameters: int, has_min: bool, has_max: bool, dtype: torch.dtype
) -> None:
    parameters = [torch.ones(3, dtype=dtype) for _ in range(num_parameters)]
    min_value = torch.full((3,), 1, dtype=dtype) if has_min else None
    max_value = torch.full((3,), 5, dtype=dtype) if has_max else None
    out = law(*parameters, min_value=min_value, max_value=max_value)
    assert out.dtype == torch.float32


@pytest.mark.parametrize("dtype", DTYPES)
def test_poisson_dtype(dtype: torch.dtype) -> None:
    assert random.poisson(torch.ones(3, dtype=dtype)).dtype == torch.float32


def test_bernoulli_dtype() -> None:
    assert random.bernoulli(torch.ones(3, dtype=torch.float64)).dtype == torch.float32


def test_binomial_dtype() -> None:
    values = random.binomial(torch.ones(3, dtype=torch.int64), torch.ones(3, dtype=torch.float64))
    assert values.dtype == torch.float32


def test_negative_binomial_dtype() -> None:
    parameter = torch.ones(3, dtype=torch.float64)
    assert random.negative_binomial(parameter, parameter).dtype == torch.float32


def test_beta_dtype() -> None:
    parameter = torch.ones(3, dtype=torch.float64)
    assert random.beta(parameter, parameter).dtype == torch.float32


def test_gamma_dtype() -> None:
    parameter = torch.ones(3, dtype=torch.float64)
    assert random.gamma(parameter, parameter).dtype == torch.float32


def test_student_t_dtype() -> None:
    parameter = torch.ones(3, dtype=torch.float64)
    assert random.student_t(parameter, parameter, parameter).dtype == torch.float32


def test_multivariate_normal_dtype() -> None:
    values = random.multivariate_normal(
        torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)
    )
    assert values.dtype == torch.float32


def test_dirichlet_dtype() -> None:
    assert random.dirichlet(torch.ones(3, dtype=torch.float64)).dtype == torch.float32


def test_normal_same_values_for_float32_and_float64_parameters() -> None:
    values = [
        random.normal(
            torch.zeros(5, dtype=dtype), torch.ones(5, dtype=dtype), rng=make_torch_generator(1)
        )
        for dtype in (torch.float32, torch.float64)
    ]
    assert torch.equal(*values)
