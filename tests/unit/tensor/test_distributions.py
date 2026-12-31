r"""Contain the tests shared by the generators of the distributions."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from coola.random import make_torch_generator

from startorch.compose import Map
from startorch.core import Generator, Stream
from startorch.op import Add
from startorch.tensor import (
    AsinhUniform,
    Bernoulli,
    Beta,
    Binomial,
    Cauchy,
    Dirichlet,
    Exponential,
    Gamma,
    HalfCauchy,
    HalfNormal,
    Integer,
    Laplace,
    LogNormal,
    LogUniform,
    LowRank,
    MultivariateNormal,
    NegativeBinomial,
    Normal,
    Pareto,
    Poisson,
    StudentT,
    Uniform,
    Weibull,
)

if TYPE_CHECKING:
    from startorch.core import Generator

GENERATORS = [
    AsinhUniform(-1.0, 1.0),
    Cauchy(),
    Cauchy(min_value=-1.0, max_value=1.0),
    Exponential(),
    Exponential(max_value=2.0),
    HalfCauchy(),
    HalfCauchy(max_value=2.0),
    HalfNormal(),
    HalfNormal(max_value=2.0),
    Integer(0, 5),
    LogNormal(),
    LogNormal(min_value=1.0, max_value=2.0),
    LogUniform(0.1, 1.0),
    Normal(),
    Normal(min_value=-1.0, max_value=1.0),
    Poisson(),
    Uniform(),
    Bernoulli(),
    Binomial(10, 0.5),
    NegativeBinomial(3.0, 0.5),
    Beta(),
    Gamma(),
    StudentT(3.0),
    Laplace(),
    Laplace(min_value=-1.0, max_value=1.0),
    Weibull(),
    Weibull(2.0, max_value=2.0),
    Pareto(),
    Pareto(2.0, max_value=3.0),
    MultivariateNormal(),
    Dirichlet(),
    LowRank(Normal(), rank=2),
]
BOUNDED = [Normal, Cauchy, LogNormal, HalfNormal, HalfCauchy, Exponential, Laplace, Weibull, Pareto]

##########################################
#     Tests shared by distributions     #
##########################################


@pytest.mark.parametrize("generator", GENERATORS, ids=repr)
@pytest.mark.parametrize("size", [(4,), (2, 3, 1), (0, 3)])
def test_distribution_generate_shape(generator: Generator, size: tuple[int, ...]) -> None:
    assert generator.generate(size).shape == size


@pytest.mark.parametrize("generator", GENERATORS, ids=repr)
def test_distribution_generate_same_random_seed(generator: Generator) -> None:
    assert torch.equal(
        generator.generate((4, 12), rng=make_torch_generator(1)),
        generator.generate((4, 12), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("generator", GENERATORS, ids=repr)
def test_distribution_generate_different_random_seeds(generator: Generator) -> None:
    assert not torch.equal(
        generator.generate((4, 12), rng=make_torch_generator(1)),
        generator.generate((4, 12), rng=make_torch_generator(2)),
    )


@pytest.mark.parametrize("generator", GENERATORS, ids=repr)
def test_distribution_generate_global_rng(generator: Generator) -> None:
    torch.manual_seed(1)
    first = generator.generate((4, 12))
    torch.manual_seed(1)
    assert torch.equal(generator.generate((4, 12)), first)


@pytest.mark.parametrize("generator", GENERATORS, ids=repr)
def test_distribution_generate_dtype(generator: Generator) -> None:
    expected = torch.int64 if isinstance(generator, Integer) else torch.float32
    assert generator.generate((4,)).dtype == expected


############################
#     Tests for bounds     #
############################


@pytest.mark.parametrize("cls", BOUNDED)
def test_distribution_bounds(cls: type[Generator]) -> None:
    values = cls(min_value=0.5, max_value=1.5).generate((1000,), rng=make_torch_generator(1))
    assert torch.all((values >= 0.5) & (values <= 1.5))


@pytest.mark.parametrize("cls", BOUNDED)
def test_distribution_generator_bounds(cls: type[Generator]) -> None:
    generator = cls(min_value=Uniform(0.5, 1.0), max_value=Uniform(1.0, 1.5))
    values = generator.generate((1000,), rng=make_torch_generator(1))
    assert torch.all((values >= 0.5) & (values <= 1.5))


@pytest.mark.parametrize("cls", BOUNDED)
def test_distribution_incorrect_constant_bounds(cls: type[Generator]) -> None:
    with pytest.raises(ValueError, match=r"`min_value` that is higher than"):
        cls(min_value=2.0, max_value=1.0)


@pytest.mark.parametrize("cls", BOUNDED)
def test_distribution_incorrect_sampled_bounds(cls: type[Generator]) -> None:
    generator = cls(min_value=Uniform(2.0, 3.0), max_value=1.0)
    with pytest.raises(ValueError, match=r"`min_value` that is higher than"):
        generator.generate((4,))


################################
#     Tests for parameters     #
################################


@pytest.mark.parametrize(
    ("cls", "name"),
    [
        (Normal, "std"),
        (HalfNormal, "std"),
        (LogNormal, "std"),
        (Cauchy, "scale"),
        (HalfCauchy, "scale"),
        (Exponential, "rate"),
        (Laplace, "scale"),
        (Weibull, "concentration"),
        (Weibull, "scale"),
        (Pareto, "concentration"),
        (Pareto, "scale"),
        (Poisson, "rate"),
    ],
)
def test_distribution_incorrect_constant_parameter(cls: type[Generator], name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        cls(**{name: 0.0})


@pytest.mark.parametrize(
    ("cls", "name"),
    [
        (Normal, "std"),
        (HalfNormal, "std"),
        (LogNormal, "std"),
        (Cauchy, "scale"),
        (HalfCauchy, "scale"),
        (Exponential, "rate"),
        (Laplace, "scale"),
        (Weibull, "concentration"),
        (Weibull, "scale"),
        (Pareto, "concentration"),
        (Pareto, "scale"),
        (Poisson, "rate"),
    ],
)
def test_distribution_incorrect_sampled_parameter(cls: type[Generator], name: str) -> None:
    generator = cls(**{name: Uniform(-2.0, -1.0)})
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        generator.generate((4,))


@pytest.mark.parametrize("cls", [HalfNormal, HalfCauchy, Exponential, Weibull, Pareto])
def test_distribution_incorrect_max_value_of_positive_law(cls: type[Generator]) -> None:
    with pytest.raises(ValueError, match=r"All the `max_value` values have to be greater than 0"):
        cls(max_value=-1.0).generate((4,))


############################
#     Tests for Normal     #
############################


def test_normal_repr() -> None:
    assert repr(Normal()) == "Normal(mean=0.0, std=1.0, min_value=None, max_value=None)"


def test_normal_generate_constant_parameters() -> None:
    assert torch.equal(
        Normal(mean=1.0, std=2.0).generate((5,), rng=make_torch_generator(1)),
        torch.randn(
            5, generator=Stream.from_rng(make_torch_generator(1)).child("values").torch("cpu")
        )
        * 2.0
        + 1.0,
    )


def test_normal_generate_integer_parameters() -> None:
    assert Normal(mean=0, std=1).generate((5,)).dtype == torch.float32


############################
#     Tests for bounds     #
############################


def test_uniform_incorrect_range() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher than"):
        Uniform(2.0, 1.0)


def test_asinh_uniform_incorrect_range() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher than"):
        AsinhUniform(2.0, 1.0)


def test_log_uniform_incorrect_range() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher than"):
        LogUniform(2.0, 1.0)


@pytest.mark.parametrize("low", [0.0, -1.0])
def test_log_uniform_incorrect_low(low: float) -> None:
    with pytest.raises(ValueError, match=r"All the `low` values have to be greater than 0"):
        LogUniform(low, 1.0)


def test_log_uniform_incorrect_sampled_low() -> None:
    generator = LogUniform(Uniform(-2.0, -1.0), 1.0)
    with pytest.raises(ValueError, match=r"All the `low` values have to be greater than 0"):
        generator.generate((4,))


#############################
#     Tests for Integer     #
#############################


def test_integer_generate_values() -> None:
    values = Integer(2, 5).generate((1000,), rng=make_torch_generator(1))
    assert torch.equal(values.unique(), torch.tensor([2, 3, 4]))


@pytest.mark.parametrize("high", [0, -1])
def test_integer_incorrect_range(high: int) -> None:
    with pytest.raises(ValueError, match=r"All the `low` values have to be lower than"):
        Integer(0, high)


def test_integer_incorrect_sampled_range() -> None:
    generator = Integer(Integer(5, 6), 3)
    with pytest.raises(ValueError, match=r"All the `low` values have to be lower than"):
        generator.generate((4,))


@pytest.mark.parametrize(
    ("cls", "name"),
    [
        (Normal, "std"),
        (Normal, "mean"),
        (Exponential, "rate"),
        (Cauchy, "loc"),
        (Cauchy, "scale"),
        (Poisson, "rate"),
    ],
)
def test_distribution_nan_parameter(cls: type, name: str) -> None:
    with pytest.raises(ValueError, match=rf"`{name}` values have to be"):
        cls(**{name: math.nan})


def test_distribution_nan_bound() -> None:
    with pytest.raises(ValueError, match=r"`min_value` values cannot be nan"):
        Normal(min_value=math.nan)


def test_distribution_nan_sampled_parameter() -> None:
    generator = Normal(mean=Map(Add(), [math.nan]))
    with pytest.raises(ValueError, match=r"`mean` values have to be finite"):
        generator.generate((4,))


def test_distribution_numpy_parameter() -> None:
    assert Normal(mean=np.float32(1)).generate((4,)).shape == (4,)
