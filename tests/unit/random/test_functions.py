from __future__ import annotations

import math
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.random import (
    asinh_uniform,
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
    log_uniform,
    multivariate_normal,
    negative_binomial,
    normal,
    pareto,
    student_t,
    uniform,
    weibull,
)
from startorch.random.functions import _fill_bounds

if TYPE_CHECKING:
    from collections.abc import Callable
from startorch.random import poisson
from startorch.random.functions import _move_bounds, _prepare, _sample_truncated_log_normal

TOLERANCE = 0.05


#######################################
#     Tests for rand_trunc_cauchy     #
#######################################


##################################
#     Tests for trunc_cauchy     #
##################################


############################################
#     Tests for rand_trunc_exponential     #
############################################


#######################################
#     Tests for trunc_exponential     #
#######################################


############################################
#     Tests for rand_trunc_half_cauchy     #
############################################


#######################################
#     Tests for trunc_half_cauchy     #
#######################################


############################################
#     Tests for rand_trunc_half_normal     #
############################################


#######################################
#     Tests for trunc_half_normal     #
#######################################


###########################################
#     Tests for rand_trunc_log_normal     #
###########################################


######################################
#     Tests for trunc_log_normal     #
######################################


#######################################
#     Tests for rand_trunc_normal     #
#######################################


##################################
#     Tests for trunc_normal     #
##################################


##################################
#     Tests for rand_uniform     #
##################################


#############################
#     Tests for uniform     #
#############################


def test_uniform_1d() -> None:
    values = uniform(torch.zeros(100000), torch.ones(100000), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= 0.0
    assert values.max() < 1.0


def test_uniform_2d() -> None:
    values = uniform(torch.zeros(1000, 100), torch.ones(1000, 100), rng=make_torch_generator(1))
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.min() >= 0.0
    assert values.max() < 1.0


@pytest.mark.parametrize("low", [-1.0, 0.0, 1.0])
def test_uniform_low(low: float) -> None:
    values = uniform(
        torch.full((100000,), low), torch.full((100000,), 2.0), rng=make_torch_generator(1)
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= low
    assert values.max() < 2.0


@pytest.mark.parametrize("high", [0.1, 0.5, 1.0])
def test_uniform_high(high: float) -> None:
    values = uniform(torch.zeros(100000), torch.full((100000,), high), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= 0.0
    assert values.max() < high


def test_uniform_mock() -> None:
    with patch(
        "startorch.random.functions.torch.rand",
        Mock(return_value=torch.tensor([0.0, 0.5, 1.0])),
    ):
        assert uniform(torch.ones(3), torch.full((3,), 5.0), rng=make_torch_generator(1)).equal(
            torch.tensor([1.0, 3.0, 5.0])
        )


def test_uniform_incorrect_low_high() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Found at least one value in `low` that is higher than its associated value in `high`"
        ),
    ):
        uniform(torch.full((1000,), 1.0), torch.full((1000,), 0.5))


def test_uniform_range_overflow() -> None:
    with pytest.raises(ValueError, match=r"`high - low` values have to be finite"):
        uniform(torch.tensor([-3e38]), torch.tensor([3e38]))


def test_uniform_shape_mismatch() -> None:
    with pytest.raises(
        ValueError, match=r"Incorrect shapes. The shapes of all the input tensors must be equal:"
    ):
        uniform(torch.zeros(5), torch.ones(6), rng=make_torch_generator(1))


def test_uniform_same_random_seed() -> None:
    assert uniform(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1)).equal(
        uniform(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1))
    )


def test_uniform_different_random_seeds() -> None:
    assert not uniform(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1)).equal(
        uniform(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(2))
    )


######################################
#     Tests for rand_log_uniform     #
######################################


#################################
#     Tests for log_uniform     #
#################################


def test_log_uniform_1d() -> None:
    values = log_uniform(
        torch.full((100000,), 0.1),
        torch.full((100000,), 1000.0),
        rng=make_torch_generator(1),
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(108.56276311376536), rtol=TOLERANCE)
    assert values.min() >= 0.1
    assert values.max() < 1000.0


def test_log_uniform_2d() -> None:
    values = log_uniform(
        torch.full((1000, 100), 0.1),
        torch.full((1000, 100), 1000.0),
        rng=make_torch_generator(1),
    )
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(108.56276311376536), rtol=TOLERANCE)
    assert values.min() >= 0.1
    assert values.max() < 1000.0


@pytest.mark.parametrize("low", [0.01, 0.1, 1.0])
def test_log_uniform_low(low: float) -> None:
    values = log_uniform(
        torch.full((100000,), low),
        torch.full((100000,), 10.0),
        rng=make_torch_generator(1),
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(
        torch.tensor(10.0 - low).div(math.log(10.0 / low)), rtol=TOLERANCE
    )
    assert values.min() >= low
    assert values.max() < 10.0


@pytest.mark.parametrize("high", [1.0, 10.0, 100.0])
def test_log_uniform_high(high: float) -> None:
    values = log_uniform(
        torch.full((100000,), 0.1),
        torch.full((100000,), high),
        rng=make_torch_generator(1),
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(
        torch.tensor(high - 0.1).div(math.log(high / 0.1)), rtol=TOLERANCE
    )
    assert values.min() >= 0.1
    assert values.max() < high


def test_log_uniform_mock() -> None:
    with patch(
        "startorch.random.functions.torch.rand",
        Mock(return_value=torch.tensor([0.0, 0.5, 1.0])),
    ):
        assert log_uniform(
            torch.ones(3), torch.full((3,), 100.0), rng=make_torch_generator(1)
        ).allclose(torch.tensor([1.0, 10.0, 100.0], dtype=torch.float), atol=TOLERANCE)


@pytest.mark.parametrize("low", [0.0, -1.0])
def test_log_uniform_incorrect_low(low: float) -> None:
    # Regression test: low=0 returned nan.
    with pytest.raises(ValueError, match=r"All the `low` values have to be greater than 0"):
        log_uniform(torch.tensor([1.0, low, 2.0]), torch.full((3,), 10.0))


def test_log_uniform_incorrect_low_high() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Found at least one value in `low` that is higher than its associated value in `high`"
        ),
    ):
        log_uniform(torch.full((1000,), 2.0), torch.full((1000,), 0.5))


def test_log_uniform_shape_mismatch() -> None:
    with pytest.raises(
        ValueError, match=r"Incorrect shapes. The shapes of all the input tensors must be equal:"
    ):
        log_uniform(torch.full((5,), 0.01), torch.ones(6), rng=make_torch_generator(1))


def test_log_uniform_same_random_seed() -> None:
    assert log_uniform(
        torch.ones(1000),
        torch.full((1000,), 100.0),
        rng=make_torch_generator(1),
    ).equal(
        log_uniform(
            torch.ones(1000),
            torch.full((1000,), 100.0),
            rng=make_torch_generator(1),
        )
    )


def test_log_uniform_different_random_seeds() -> None:
    assert not log_uniform(
        torch.ones(1000),
        torch.full((1000,), 100.0),
        rng=make_torch_generator(1),
    ).equal(
        log_uniform(
            torch.ones(1000),
            torch.full((1000,), 100.0),
            rng=make_torch_generator(2),
        )
    )


########################################
#     Tests for rand_asinh_uniform     #
########################################


###################################
#     Tests for asinh_uniform     #
###################################


def test_asinh_uniform_1d() -> None:
    values = asinh_uniform(
        torch.full((100000,), -10.0),
        torch.full((100000,), 10.0),
        rng=make_torch_generator(1),
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(0.0), atol=TOLERANCE)
    assert values.median().allclose(torch.tensor(0.0), atol=TOLERANCE)
    assert values.min() >= -10.0
    assert values.max() < 10.0


def test_asinh_uniform_2d() -> None:
    values = asinh_uniform(
        torch.full((1000, 100), -10.0),
        torch.full((1000, 100), 10.0),
        rng=make_torch_generator(1),
    )
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(0.0), atol=TOLERANCE)
    assert values.median().allclose(torch.tensor(0.0), atol=TOLERANCE)
    assert values.min() >= -10.0
    assert values.max() < 10.0


@pytest.mark.parametrize("low", [-1.0, 0.0, 1.0])
def test_asinh_uniform_low(low: float) -> None:
    values = asinh_uniform(
        torch.full((100000,), low),
        torch.full((100000,), 10.0),
        rng=make_torch_generator(1),
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= low
    assert values.max() < 10.0


@pytest.mark.parametrize("high", [1.0, 10.0, 100.0])
def test_asinh_uniform_high(high: float) -> None:
    values = asinh_uniform(
        torch.full((100000,), 0.1),
        torch.full((100000,), high),
        rng=make_torch_generator(1),
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= 0.1
    assert values.max() < high


def test_asinh_uniform_mock() -> None:
    with patch(
        "startorch.random.functions.torch.rand",
        Mock(return_value=torch.tensor([0.0, 0.5, 1.0])),
    ):
        assert asinh_uniform(
            torch.full((3,), -100.0), torch.full((3,), 100.0), rng=make_torch_generator(1)
        ).allclose(torch.tensor([-100.0, 0.0, 100.0], dtype=torch.float), atol=TOLERANCE)


def test_asinh_uniform_incorrect_low_high() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Found at least one value in `low` that is higher than its associated value in `high`"
        ),
    ):
        asinh_uniform(torch.full((1000,), 2.0), torch.full((1000,), 0.5))


def test_asinh_uniform_shape_mismatch() -> None:
    with pytest.raises(
        ValueError, match=r"Incorrect shapes. The shapes of all the input tensors must be equal:"
    ):
        asinh_uniform(torch.zeros(5), torch.ones(6), rng=make_torch_generator(1))


def test_asinh_uniform_same_random_seed() -> None:
    assert asinh_uniform(
        torch.full((1000,), -100.0),
        torch.full((1000,), 100.0),
        rng=make_torch_generator(1),
    ).equal(
        asinh_uniform(
            torch.full((1000,), -100.0),
            torch.full((1000,), 100.0),
            rng=make_torch_generator(1),
        )
    )


def test_asinh_uniform_different_random_seeds() -> None:
    assert not asinh_uniform(
        torch.full((1000,), -100.0),
        torch.full((1000,), 100.0),
        rng=make_torch_generator(1),
    ).equal(
        asinh_uniform(
            torch.full((1000,), -100.0),
            torch.full((1000,), 100.0),
            rng=make_torch_generator(2),
        )
    )


##################################################
#     Tests for _sample_truncated_log_normal     #
##################################################


@pytest.mark.parametrize("min_value", [-1.0, 0.0, 1.0])
def test_sample_truncated_log_normal_bounds(min_value: float) -> None:
    values = _sample_truncated_log_normal(
        mean=0.0, std=1.0, min_value=min_value, max_value=2.0, size=(1000,)
    )
    assert torch.all((values >= max(min_value, 0.0)) & (values <= 2.0))


def test_sample_truncated_log_normal_incorrect_max_value() -> None:
    with pytest.raises(ValueError, match=r"All the `max_value` values have to be greater than 0"):
        _sample_truncated_log_normal(mean=0.0, std=1.0, min_value=-1.0, max_value=0.0, size=(10,))


TOLERANCE = 0.05


#################################
#     Tests for rand_cauchy     #
#################################


############################
#     Tests for cauchy     #
############################


def test_cauchy_1d() -> None:
    values = cauchy(torch.zeros(100000), torch.ones(100000), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.median().allclose(torch.tensor(0.0), atol=TOLERANCE)


def test_cauchy_2d() -> None:
    values = cauchy(torch.zeros(1000, 100), torch.ones(1000, 100), rng=make_torch_generator(1))
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.median().allclose(torch.tensor(0.0), atol=TOLERANCE)


@pytest.mark.parametrize("loc", [-1.0, 0.0, 1.0])
def test_cauchy_loc(loc: float) -> None:
    values = cauchy(torch.full((100000,), loc), torch.ones(100000), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.median().allclose(torch.tensor(loc), atol=TOLERANCE)


def test_cauchy_scale() -> None:
    assert not torch.allclose(
        cauchy(torch.zeros(100000), torch.full((100000,), 1.0), rng=make_torch_generator(1)).std(),
        cauchy(torch.zeros(100000), torch.full((100000,), 0.1), rng=make_torch_generator(1)).std(),
        atol=TOLERANCE,
    )


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_cauchy_scale_incorrect(scale: float) -> None:
    with pytest.raises(ValueError, match=r"All the `scale` values have to be greater than 0"):
        cauchy(torch.zeros(100000), torch.full((100000,), scale), rng=make_torch_generator(1))


def test_cauchy_shape_mismatch() -> None:
    with pytest.raises(ValueError, match=r"The shapes of all the input tensors must be equal"):
        cauchy(torch.zeros(5), torch.ones(6), rng=make_torch_generator(1))


def test_cauchy_same_random_seed() -> None:
    assert cauchy(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1)).equal(
        cauchy(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1))
    )


def test_cauchy_different_random_seeds() -> None:
    assert not cauchy(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1)).equal(
        cauchy(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(2))
    )


#################################
#     Tests for rand_normal     #
#################################


############################
#     Tests for normal     #
############################


def test_normal_1d() -> None:
    values = normal(torch.zeros(100000), torch.ones(100000), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(0.0), atol=TOLERANCE)
    assert values.std().allclose(torch.tensor(1.0), atol=TOLERANCE)


def test_normal_2d() -> None:
    values = normal(torch.zeros(1000, 100), torch.ones(1000, 100), rng=make_torch_generator(1))
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(0.0), atol=TOLERANCE)
    assert values.std().allclose(torch.tensor(1.0), atol=TOLERANCE)


@pytest.mark.parametrize("mean", [-1.0, 0.0, 1.0])
def test_normal_mean(mean: float) -> None:
    values = normal(torch.full((100000,), mean), torch.ones(100000), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(mean), atol=TOLERANCE)
    assert values.std().allclose(torch.tensor(1.0), atol=TOLERANCE)


@pytest.mark.parametrize("std", [0.1, 0.5, 1.0])
def test_normal_std(std: float) -> None:
    values = normal(torch.zeros(100000), torch.full((100000,), std), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(0.0), atol=TOLERANCE)
    assert values.std().allclose(torch.tensor(std), atol=TOLERANCE)


def test_normal_mock() -> None:
    with patch(
        "startorch.random.functions.torch.randn",
        Mock(return_value=torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])),
    ):
        assert normal(torch.ones(5), torch.full((5,), 2.0), rng=make_torch_generator(1)).equal(
            torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0])
        )


@pytest.mark.parametrize("std", [0.0, -1.0])
def test_normal_std_incorrect(std: float) -> None:
    with pytest.raises(ValueError, match=r"All the `std` values have to be greater than 0"):
        normal(torch.zeros(1000), torch.full((1000,), std))


def test_normal_shape_mismatch() -> None:
    with pytest.raises(ValueError, match=r"The shapes of all the input tensors must be equal"):
        normal(torch.zeros(5), torch.ones(6), rng=make_torch_generator(1))


def test_normal_same_random_seed() -> None:
    assert normal(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1)).equal(
        normal(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1))
    )


def test_normal_different_random_seeds() -> None:
    assert not normal(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(1)).equal(
        normal(torch.zeros(1000), torch.ones(1000), rng=make_torch_generator(2))
    )


TOLERANCE = 0.05

######################################
#     Tests for rand_exponential     #
######################################


#################################
#     Tests for exponential     #
#################################


def test_exponential_1d() -> None:
    values = exponential(torch.ones(100000), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(1.0), atol=TOLERANCE)
    assert values.median().allclose(torch.tensor(2.0).log(), atol=TOLERANCE)
    assert values.std().allclose(torch.tensor(1.0), atol=TOLERANCE)
    assert values.min() >= 0.0


def test_exponential_2d() -> None:
    values = exponential(torch.ones(1000, 100), rng=make_torch_generator(1))
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(1.0), atol=TOLERANCE)
    assert values.median().allclose(torch.tensor(2.0).log(), atol=TOLERANCE)
    assert values.std().allclose(torch.tensor(1.0), atol=TOLERANCE)
    assert values.min() >= 0.0


@pytest.mark.parametrize("rate", [0.5, 2.0])
def test_exponential_rate(rate: float) -> None:
    values = exponential(torch.full((100000,), rate), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(1.0).div(rate), atol=TOLERANCE)
    assert values.median().allclose(torch.tensor(2.0).log().div(rate), atol=TOLERANCE)
    assert values.std().allclose(torch.tensor(1.0).div(rate**2).sqrt(), atol=TOLERANCE)
    assert values.min() >= 0.0


def test_exponential_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"All the `rate` values have to be greater than 0"):
        exponential(torch.zeros(1000), rng=make_torch_generator(1))


def test_exponential_same_random_seed() -> None:
    assert exponential(torch.ones(1000), rng=make_torch_generator(1)).equal(
        exponential(torch.ones(1000), rng=make_torch_generator(1))
    )


def test_exponential_different_random_seeds() -> None:
    assert not exponential(torch.ones(1000), rng=make_torch_generator(1)).equal(
        exponential(torch.ones(1000), rng=make_torch_generator(2))
    )


######################################
#     Tests for rand_half_cauchy     #
######################################


#################################
#     Tests for half_cauchy     #
#################################


def test_half_cauchy_1d() -> None:
    values = half_cauchy(torch.ones(100000), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= 0.0


def test_half_cauchy_2d() -> None:
    values = half_cauchy(torch.ones(1000, 100), rng=make_torch_generator(1))
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.min() >= 0.0


def test_half_cauchy_scale() -> None:
    assert not half_cauchy(
        torch.ones(100000),
        rng=make_torch_generator(1),
    ).equal(
        half_cauchy(
            torch.full((100000,), 2.0),
            rng=make_torch_generator(1),
        )
    )


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_half_cauchy_scale_incorrect(scale: float) -> None:
    with pytest.raises(ValueError, match=r"All the `scale` values have to be greater than 0"):
        half_cauchy(torch.full((1000,), scale), rng=make_torch_generator(1))


def test_half_cauchy_same_random_seed() -> None:
    assert half_cauchy(torch.ones(1000), rng=make_torch_generator(1)).equal(
        half_cauchy(torch.ones(1000), rng=make_torch_generator(1))
    )


def test_half_cauchy_different_random_seeds() -> None:
    assert not half_cauchy(torch.ones(1000), rng=make_torch_generator(1)).equal(
        half_cauchy(torch.ones(1000), rng=make_torch_generator(2))
    )


######################################
#     Tests for rand_half_normal     #
######################################


#################################
#     Tests for half_normal     #
#################################


def test_half_normal_1d() -> None:
    values = half_normal(torch.ones(100000), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(math.sqrt(2.0 / math.pi)), atol=TOLERANCE)
    assert values.min() >= 0.0


def test_half_normal_2d() -> None:
    values = half_normal(torch.ones(1000, 100), rng=make_torch_generator(1))
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(math.sqrt(2.0 / math.pi)), atol=TOLERANCE)
    assert values.min() >= 0.0


@pytest.mark.parametrize("std", [0.5, 1.0])
def test_half_normal_std(std: float) -> None:
    values = half_normal(torch.full((100000,), std), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(math.sqrt(2.0 / math.pi)).mul(std), atol=TOLERANCE)
    assert values.min() >= 0.0


@pytest.mark.parametrize("std", [0.0, -1.0])
def test_half_normal_std_incorrect(std: float) -> None:
    with pytest.raises(ValueError, match=r"All the `std` values have to be greater than 0"):
        half_normal(torch.full((1000,), std), rng=make_torch_generator(1))


def test_half_normal_same_random_seed() -> None:
    assert half_normal(torch.ones(1000), rng=make_torch_generator(1)).equal(
        half_normal(torch.ones(1000), rng=make_torch_generator(1))
    )


def test_half_normal_different_random_seeds() -> None:
    assert not half_normal(torch.ones(1000), rng=make_torch_generator(1)).equal(
        half_normal(torch.ones(1000), rng=make_torch_generator(2))
    )


#####################################
#     Tests for rand_log_normal     #
#####################################


################################
#     Tests for log_normal     #
################################


def test_log_normal_1d() -> None:
    values = log_normal(torch.ones(100000), torch.full((100000,), 2.0), rng=make_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(3.0).exp(), rtol=TOLERANCE)
    assert values.median().allclose(torch.tensor(1.0).exp(), rtol=TOLERANCE)
    assert values.min() >= 0.0


def test_log_normal_2d() -> None:
    values = log_normal(
        torch.ones(1000, 100), torch.full((1000, 100), 2.0), rng=make_torch_generator(1)
    )
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(3.0).exp(), rtol=TOLERANCE)
    assert values.median().allclose(torch.tensor(1.0).exp(), rtol=TOLERANCE)
    assert values.min() >= 0.0


@pytest.mark.parametrize("mean", [1.0, 0.1])
@pytest.mark.parametrize("std", [1.0, 0.1])
def test_log_normal_mean_std(mean: float, std: float) -> None:
    values = log_normal(
        torch.full((100000,), mean), torch.full((100000,), std), rng=make_torch_generator(1)
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.mean().allclose(torch.tensor(mean + 0.5 * std**2).exp(), rtol=TOLERANCE)
    assert values.median().allclose(torch.tensor(mean).exp(), rtol=TOLERANCE)
    assert values.min() >= 0.0


@pytest.mark.parametrize("std", [0.0, -1.0])
def test_log_normal_std_incorrect(std: float) -> None:
    with pytest.raises(ValueError, match=r"All the `std` values have to be greater than 0"):
        log_normal(torch.ones(1000), torch.full((1000,), std), rng=make_torch_generator(1))


def test_log_normal_same_random_seed() -> None:
    assert log_normal(
        torch.ones(1000), torch.full((1000,), 2.0), rng=make_torch_generator(1)
    ).equal(log_normal(torch.ones(1000), torch.full((1000,), 2.0), rng=make_torch_generator(1)))


def test_log_normal_different_random_seeds() -> None:
    assert not log_normal(
        torch.ones(1000), torch.full((1000,), 2.0), rng=make_torch_generator(1)
    ).equal(log_normal(torch.ones(1000), torch.full((1000,), 2.0), rng=make_torch_generator(2)))


###########################################################
#     Tests for the bounds of the positive functions      #
###########################################################


@pytest.mark.parametrize("func", [half_cauchy, half_normal, exponential])
def test_positive_law_min_value_only(func: Callable) -> None:
    values = func(torch.ones(1000), min_value=torch.ones(1000), rng=make_torch_generator(1))
    assert torch.all(values >= 1.0)


@pytest.mark.parametrize("func", [half_cauchy, half_normal, exponential])
def test_positive_law_max_value_only(func: Callable) -> None:
    values = func(torch.ones(1000), max_value=torch.ones(1000), rng=make_torch_generator(1))
    assert torch.all(values <= 1.0)


def test_log_normal_min_value_only() -> None:
    values = log_normal(
        torch.zeros(1000), torch.ones(1000), min_value=torch.ones(1000), rng=make_torch_generator(1)
    )
    assert torch.all(values >= 1.0)


def test_log_normal_max_value_only() -> None:
    values = log_normal(
        torch.zeros(1000), torch.ones(1000), max_value=torch.ones(1000), rng=make_torch_generator(1)
    )
    assert torch.all(values <= 1.0)


TOLERANCE = 0.05

##################################
#     Tests for rand_poisson     #
##################################


#############################
#     Tests for poisson     #
#############################


def test_poisson_shape_and_dtype() -> None:
    values = poisson(torch.ones(2, 3), rng=make_torch_generator(1))
    assert (values.shape, values.dtype) == ((2, 3), torch.float32)


def test_poisson_same_random_seed() -> None:
    rate = torch.full((10,), 3.0)
    assert torch.equal(
        poisson(rate, rng=make_torch_generator(1)), poisson(rate, rng=make_torch_generator(1))
    )


@pytest.mark.parametrize("rate", [0.0, -1.0])
def test_poisson_incorrect_rate(rate: float) -> None:
    with pytest.raises(ValueError, match=r"All the `rate` values have to be greater than 0"):
        poisson(torch.tensor([1.0, rate]))


@pytest.mark.parametrize("max_value", [0.0, -1.0])
def test_log_normal_not_positive_max_value(max_value: float) -> None:
    with pytest.raises(ValueError, match=r"`max_value` values have to be greater than 0"):
        log_normal(torch.zeros(3), torch.ones(3), max_value=torch.full((3,), max_value))


##############################
#     Tests for _prepare     #
##############################


@pytest.mark.parametrize("dtype", [torch.long, torch.float16, torch.float64])
def test_prepare_dtype(dtype: torch.dtype) -> None:
    mean, std = _prepare(
        None, "normal", mean=torch.zeros(2, dtype=dtype), std=torch.ones(2, dtype=dtype)
    )
    assert objects_are_equal([mean, std], [torch.zeros(2), torch.ones(2)])


def test_prepare_does_not_modify_parameters() -> None:
    rate = torch.ones(2, dtype=torch.float64)
    _prepare(None, "exponential", rate=rate)
    assert objects_are_equal(rate, torch.ones(2, dtype=torch.float64))


def test_prepare_different_shapes() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes"):
        _prepare(None, "normal", mean=torch.zeros(2), std=torch.ones(3))


@pytest.mark.parametrize("value", [math.nan, math.inf, 1e39])
def test_prepare_not_finite(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `rate` values have to be finite"):
        _prepare(None, "exponential", rate=torch.tensor([value], dtype=torch.float64))


##################################
#     Tests for _move_bounds     #
##################################


def test_move_bounds_keeps_dtype_and_infinite_values() -> None:
    assert objects_are_equal(
        _move_bounds(None, torch.tensor([-math.inf], dtype=torch.float64), None),
        [torch.tensor([-math.inf], dtype=torch.float64), None],
    )


###############################
#     Tests for bernoulli     #
###############################


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_bernoulli_certain(value: float) -> None:
    assert objects_are_equal(bernoulli(torch.full((3,), value)), torch.full((3,), value))


def test_bernoulli_same_seed() -> None:
    prob = torch.full((10,), 0.5)
    assert objects_are_equal(
        bernoulli(prob, rng=make_torch_generator(1)), bernoulli(prob, rng=make_torch_generator(1))
    )


def test_bernoulli_empty() -> None:
    assert bernoulli(torch.ones(0)).shape == (0,)


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_bernoulli_incorrect_prob(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `prob` values have to be in \[0, 1\]"):
        bernoulli(torch.tensor([value]))


##############################
#     Tests for binomial     #
##############################


def test_binomial_certain() -> None:
    values = binomial(torch.tensor([5.0, 3.0]), torch.tensor([1.0, 0.0]))
    assert objects_are_equal(values, torch.tensor([5.0, 0.0]))


def test_binomial_same_seed() -> None:
    num_trials, prob = torch.full((10,), 8.0), torch.full((10,), 0.5)
    assert objects_are_equal(
        binomial(num_trials, prob, rng=make_torch_generator(1)),
        binomial(num_trials, prob, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize(
    ("num_trials", "prob", "match"),
    [
        (-1.0, 0.5, r"All the `num_trials` values have to be greater or equal to 0"),
        (1.5, 0.5, r"All the `num_trials` values have to be integers"),
        (1.0, 1.5, r"All the `prob` values have to be in \[0, 1\]"),
    ],
)
def test_binomial_incorrect_parameter(num_trials: float, prob: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        binomial(torch.tensor([num_trials]), torch.tensor([prob]))


def test_binomial_incorrect_shapes() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes"):
        binomial(torch.ones(2), torch.ones(3))


#######################################
#     Tests for negative_binomial     #
#######################################


def test_negative_binomial_certain_success() -> None:
    values = negative_binomial(torch.tensor([5.0, 3.0]), torch.ones(2))
    assert objects_are_equal(values, torch.zeros(2))


def test_negative_binomial_same_seed() -> None:
    num_successes, prob = torch.full((10,), 8.0), torch.full((10,), 0.5)
    assert objects_are_equal(
        negative_binomial(num_successes, prob, rng=make_torch_generator(1)),
        negative_binomial(num_successes, prob, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize(
    ("num_successes", "prob", "match"),
    [
        (0.0, 0.5, r"All the `num_successes` values have to be greater than 0"),
        (1.0, 0.0, r"All the `prob` values have to be in \(0, 1\]"),
        (1.0, 1.5, r"All the `prob` values have to be in \(0, 1\]"),
        (1e30, 1e-30, r"All the `rate` values have to be finite"),
    ],
)
def test_negative_binomial_incorrect_parameter(
    num_successes: float, prob: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        negative_binomial(torch.tensor([num_successes]), torch.tensor([prob]))


##########################
#     Tests for beta     #
##########################


def test_beta_shape() -> None:
    values = beta(torch.ones(2, 3), torch.ones(2, 3), rng=make_torch_generator(1))
    assert values.shape == (2, 3)


def test_beta_range() -> None:
    values = beta(torch.ones(100), torch.ones(100), rng=make_torch_generator(1))
    assert torch.all((values >= 0) & (values <= 1))


def test_beta_same_seed() -> None:
    parameter = torch.ones(10)
    assert objects_are_equal(
        beta(parameter, parameter, rng=make_torch_generator(1)),
        beta(parameter, parameter, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize(
    ("alpha", "beta_value", "name"), [(0.0, 1.0, "alpha"), (1.0, -1.0, "beta")]
)
def test_beta_incorrect_parameter(alpha: float, beta_value: float, name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        beta(torch.tensor([alpha]), torch.tensor([beta_value]))


def test_beta_incorrect_shapes() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes"):
        beta(torch.ones(2), torch.ones(3))


###########################
#     Tests for gamma     #
###########################


def test_gamma_shape() -> None:
    assert gamma(torch.ones(2, 3), torch.ones(2, 3)).shape == (2, 3)


def test_gamma_same_seed() -> None:
    parameter = torch.ones(10)
    assert objects_are_equal(
        gamma(parameter, parameter, rng=make_torch_generator(1)),
        gamma(parameter, parameter, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize(
    ("concentration", "rate", "name"), [(0.0, 1.0, "concentration"), (1.0, -1.0, "rate")]
)
def test_gamma_incorrect_parameter(concentration: float, rate: float, name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        gamma(torch.tensor([concentration]), torch.tensor([rate]))


def test_gamma_incorrect_shapes() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes"):
        gamma(torch.ones(2), torch.ones(3))


###############################
#     Tests for student_t     #
###############################


def test_student_t_shape() -> None:
    assert student_t(torch.ones(2, 3), torch.zeros(2, 3), torch.ones(2, 3)).shape == (2, 3)


def test_student_t_same_seed() -> None:
    zeros, ones = torch.zeros(10), torch.ones(10)
    assert objects_are_equal(
        student_t(ones, zeros, ones, rng=make_torch_generator(1)),
        student_t(ones, zeros, ones, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize(("df", "scale", "name"), [(0.0, 1.0, "df"), (1.0, -1.0, "scale")])
def test_student_t_incorrect_parameter(df: float, scale: float, name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        student_t(torch.tensor([df]), torch.zeros(1), torch.tensor([scale]))


def test_student_t_incorrect_shapes() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes"):
        student_t(torch.ones(2), torch.zeros(3), torch.ones(2))


#############################
#     Tests for laplace     #
#############################


def test_laplace_shape() -> None:
    assert laplace(torch.zeros(2, 3), torch.ones(2, 3)).shape == (2, 3)


def test_laplace_bounds() -> None:
    values = laplace(
        torch.zeros(1000),
        torch.ones(1000),
        min_value=torch.full((1000,), -1.0),
        max_value=torch.full((1000,), 2.0),
        rng=make_torch_generator(1),
    )
    assert torch.all((values >= -1.0) & (values <= 2.0))


def test_laplace_same_seed() -> None:
    zeros, ones = torch.zeros(10), torch.ones(10)
    assert objects_are_equal(
        laplace(zeros, ones, rng=make_torch_generator(1)),
        laplace(zeros, ones, rng=make_torch_generator(1)),
    )


def test_laplace_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"All the `scale` values have to be greater than 0"):
        laplace(torch.zeros(1), torch.zeros(1))


#############################
#     Tests for weibull     #
#############################


def test_weibull_shape() -> None:
    assert weibull(torch.ones(2, 3), torch.ones(2, 3)).shape == (2, 3)


def test_weibull_bounds() -> None:
    values = weibull(
        torch.full((1000,), 2.0),
        torch.ones(1000),
        min_value=torch.full((1000,), 0.5),
        max_value=torch.full((1000,), 1.5),
        rng=make_torch_generator(1),
    )
    assert torch.all((values >= 0.5) & (values <= 1.5))


def test_weibull_bounds_far_below_the_scale_do_not_collapse() -> None:
    values = weibull(
        torch.full((100,), 50.0),
        torch.ones(100),
        max_value=torch.full((100,), 0.1),
        rng=make_torch_generator(1),
    )
    assert values.unique().numel() > 50


def test_weibull_same_seed() -> None:
    ones = torch.ones(10)
    assert objects_are_equal(
        weibull(ones, ones, rng=make_torch_generator(1)),
        weibull(ones, ones, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize(
    ("concentration", "scale", "name"), [(0.0, 1.0, "concentration"), (1.0, 0.0, "scale")]
)
def test_weibull_incorrect_parameter(concentration: float, scale: float, name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        weibull(torch.tensor([concentration]), torch.tensor([scale]))


def test_weibull_incorrect_max_value() -> None:
    with pytest.raises(ValueError, match=r"All the `max_value` values have to be greater than 0"):
        weibull(torch.ones(1), torch.ones(1), max_value=torch.zeros(1))


def test_weibull_no_probability_mass() -> None:
    with pytest.raises(ValueError, match=r"no representable probability mass"):
        weibull(torch.full((1,), 2.0), torch.ones(1), min_value=torch.full((1,), 1e3))


##################################
#     Tests for _fill_bounds     #
##################################


def test_fill_bounds_missing() -> None:
    assert objects_are_equal(
        _fill_bounds(torch.ones(2), None, None),
        (torch.zeros(2), torch.full((2,), math.inf)),
    )


def test_fill_bounds_given() -> None:
    assert objects_are_equal(
        _fill_bounds(torch.ones(2), torch.ones(2), torch.full((2,), 3.0)),
        (torch.ones(2), torch.full((2,), 3.0)),
    )


def test_fill_bounds_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"`min_value` that is higher than"):
        _fill_bounds(torch.ones(2), torch.full((2,), 2.0), torch.ones(2))


def test_fill_bounds_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes"):
        _fill_bounds(torch.ones(2), torch.ones(3), None)


############################
#     Tests for pareto     #
############################


def test_pareto_shape() -> None:
    assert pareto(torch.ones(2, 3), torch.ones(2, 3)).shape == (2, 3)


def test_pareto_bounds() -> None:
    values = pareto(
        torch.full((1000,), 2.0),
        torch.ones(1000),
        min_value=torch.full((1000,), 2.0),
        max_value=torch.full((1000,), 3.0),
        rng=make_torch_generator(1),
    )
    assert torch.all((values >= 2.0) & (values <= 3.0))


def test_pareto_min_value_below_scale() -> None:
    values = pareto(
        torch.full((100,), 2.0),
        torch.full((100,), 5.0),
        min_value=torch.zeros(100),
        rng=make_torch_generator(1),
    )
    assert torch.all(values >= 5.0)


def test_pareto_same_seed() -> None:
    ones = torch.ones(10)
    assert objects_are_equal(
        pareto(ones, ones, rng=make_torch_generator(1)),
        pareto(ones, ones, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize(
    ("concentration", "scale", "name"), [(0.0, 1.0, "concentration"), (1.0, 0.0, "scale")]
)
def test_pareto_incorrect_parameter(concentration: float, scale: float, name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        pareto(torch.tensor([concentration]), torch.tensor([scale]))


def test_pareto_max_value_below_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale` that is higher than"):
        pareto(torch.ones(1), torch.full((1,), 2.0), max_value=torch.ones(1))


#########################################
#     Tests for multivariate_normal     #
#########################################


def test_multivariate_normal_shape() -> None:
    assert multivariate_normal(torch.zeros(4, 5, 3), torch.eye(3)).shape == (4, 5, 3)


def test_multivariate_normal_transforms_the_noise() -> None:
    values = multivariate_normal(
        torch.full((5, 2), 1.0), torch.eye(2) * 4.0, rng=make_torch_generator(1)
    )
    noise = torch.randn(5, 2, generator=make_torch_generator(1))
    assert values.allclose(noise * 2.0 + 1.0)


@pytest.mark.parametrize("shape", [(), (4, 3)])
def test_multivariate_normal_incorrect_mean_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"has to be the size of `covariance`"):
        multivariate_normal(torch.zeros(shape), torch.eye(2))


def test_multivariate_normal_incorrect_mean() -> None:
    with pytest.raises(ValueError, match=r"All the `mean` values have to be finite"):
        multivariate_normal(torch.full((2,), math.nan), torch.eye(2))


def test_multivariate_normal_incorrect_covariance() -> None:
    with pytest.raises(ValueError, match=r"`covariance` has to be positive definite"):
        multivariate_normal(torch.zeros(2), torch.zeros(2, 2))


###############################
#     Tests for dirichlet     #
###############################


def test_dirichlet_sums_to_1() -> None:
    values = dirichlet(torch.ones(4, 3), rng=make_torch_generator(1))
    assert values.sum(dim=-1).allclose(torch.ones(4))


def test_dirichlet_same_seed() -> None:
    concentration = torch.ones(4, 3)
    assert objects_are_equal(
        dirichlet(concentration, rng=make_torch_generator(1)),
        dirichlet(concentration, rng=make_torch_generator(1)),
    )


def test_dirichlet_scalar() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        dirichlet(torch.tensor(1.0))


def test_dirichlet_incorrect_concentration() -> None:
    with pytest.raises(ValueError, match=r"`concentration` values have to be greater than 0"):
        dirichlet(torch.zeros(3))
