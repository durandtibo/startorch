from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import random
from startorch.random import kernels

SIZE = (4, 5)

# constant parameters of each law, exactly representable in float32
PARAMETERS = {
    "asinh_uniform": (-1.5, 2.5),
    "bernoulli": (0.25,),
    "beta": (1.5, 2.0),
    "binomial": (10.0, 0.25),
    "cauchy": (1.0, 2.0),
    "dirichlet": (1.5,),
    "exponential": (2.0,),
    "gamma": (1.5, 2.0),
    "half_cauchy": (2.0,),
    "half_normal": (2.0,),
    "laplace": (1.0, 2.0),
    "log_normal": (0.5, 0.25),
    "log_uniform": (0.5, 2.0),
    "negative_binomial": (2.0, 0.25),
    "normal": (1.0, 2.0),
    "pareto": (3.0, 2.0),
    "poisson": (2.0,),
    "student_t": (3.0, 1.0, 2.0),
    "uniform": (-1.5, 2.5),
    "weibull": (2.0, 3.0),
}


def test_kernels_has_one_function_per_law() -> None:
    assert set(kernels.__all__) == set(random.DOMAINS)


@pytest.mark.parametrize("law", PARAMETERS)
def test_kernel_numbers_give_the_values_of_the_law(law: str) -> None:
    tensors = [torch.full(SIZE, value) for value in PARAMETERS[law]]
    expected = getattr(random, law)(*tensors, rng=make_torch_generator(1))
    out = getattr(kernels, law)(SIZE, *PARAMETERS[law], rng=make_torch_generator(1))
    assert objects_are_equal(out, expected)


@pytest.mark.parametrize("law", PARAMETERS)
def test_kernel_tensors_give_the_values_of_the_law(law: str) -> None:
    tensors = [torch.full(SIZE, value) for value in PARAMETERS[law]]
    expected = getattr(random, law)(*tensors, rng=make_torch_generator(1))
    out = getattr(kernels, law)(SIZE, *tensors, rng=make_torch_generator(1))
    assert objects_are_equal(out, expected)


@pytest.mark.parametrize("law", ["asinh_uniform", "log_uniform", "uniform"])
def test_kernel_mixed_bounds(law: str) -> None:
    low, high = PARAMETERS[law]
    out = getattr(kernels, law)(SIZE, torch.full(SIZE, low), high, rng=make_torch_generator(1))
    expected = getattr(kernels, law)(SIZE, low, high, rng=make_torch_generator(1))
    assert objects_are_equal(out, expected)


def test_multivariate_normal() -> None:
    mean, factor = torch.zeros(SIZE), torch.eye(5)
    out = kernels.multivariate_normal(mean, factor, rng=make_torch_generator(1))
    expected = random.multivariate_normal(mean, factor, rng=make_torch_generator(1))
    assert objects_are_equal(out, expected)


#################################
#     Tests for the helpers     #
#################################


def test__rand() -> None:
    out = kernels._rand((2, 3), make_torch_generator(1))
    assert objects_are_equal(out, torch.rand(2, 3, generator=make_torch_generator(1)))


def test__randn() -> None:
    out = kernels._randn((2, 3), make_torch_generator(1))
    assert objects_are_equal(out, torch.randn(2, 3, generator=make_torch_generator(1)))


def test__expand_number() -> None:
    assert objects_are_equal(kernels._expand(2.0, (3,), None), torch.tensor([2.0, 2.0, 2.0]))


def test__expand_tensor() -> None:
    value = torch.ones(3)
    assert kernels._expand(value, (3,), None) is value


def test__transform_number() -> None:
    assert kernels._transform(torch.reciprocal, 4.0) == 0.25


def test__transform_number_is_rounded_as_a_tensor() -> None:
    assert kernels._transform(torch.log, 3.0) == torch.tensor(3.0).log().item()


def test__transform_tensor() -> None:
    out = kernels._transform(torch.reciprocal, torch.tensor([4.0]))
    assert objects_are_equal(out, torch.tensor([0.25]))


@pytest.mark.parametrize(
    ("low", "high"),
    [(0.0, 1.0), (torch.zeros(3), 1.0), (0.0, torch.ones(3))],
    ids=["numbers", "low", "high"],
)
def test__clamp(low: float | torch.Tensor, high: float | torch.Tensor) -> None:
    out = kernels._clamp(torch.tensor([-1.0, 0.5, 2.0]), low, high)
    assert objects_are_equal(out, torch.tensor([0.0, 0.5, 1.0]))
