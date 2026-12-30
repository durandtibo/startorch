import math
from unittest.mock import Mock, patch

import pytest
import torch

from startorch.random import (
    asinh_uniform,
    log_uniform,
    uniform,
)
from startorch.random.bounded import _sample_truncated_log_normal
from startorch.utils.seed import get_torch_generator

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
    values = uniform(torch.zeros(100000), torch.ones(100000), rng=get_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= 0.0
    assert values.max() < 1.0


def test_uniform_2d() -> None:
    values = uniform(torch.zeros(1000, 100), torch.ones(1000, 100), rng=get_torch_generator(1))
    assert values.shape == (1000, 100)
    assert values.dtype == torch.float
    assert values.min() >= 0.0
    assert values.max() < 1.0


@pytest.mark.parametrize("low", [-1.0, 0.0, 1.0])
def test_uniform_low(low: float) -> None:
    values = uniform(
        torch.full((100000,), low), torch.full((100000,), 2.0), rng=get_torch_generator(1)
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= low
    assert values.max() < 2.0


@pytest.mark.parametrize("high", [0.1, 0.5, 1.0])
def test_uniform_high(high: float) -> None:
    values = uniform(torch.zeros(100000), torch.full((100000,), high), rng=get_torch_generator(1))
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= 0.0
    assert values.max() < high


def test_uniform_mock() -> None:
    with patch(
        "startorch.random.bounded.torch.rand",
        Mock(return_value=torch.tensor([0.0, 0.5, 1.0])),
    ):
        assert uniform(torch.ones(3), torch.full((3,), 5.0), rng=get_torch_generator(1)).equal(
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


def test_uniform_shape_mismatch() -> None:
    with pytest.raises(
        ValueError, match=r"Incorrect shapes. The shapes of all the input tensors must be equal:"
    ):
        uniform(torch.zeros(5), torch.ones(6), rng=get_torch_generator(1))


def test_uniform_same_random_seed() -> None:
    assert uniform(torch.zeros(1000), torch.ones(1000), rng=get_torch_generator(1)).equal(
        uniform(torch.zeros(1000), torch.ones(1000), rng=get_torch_generator(1))
    )


def test_uniform_different_random_seeds() -> None:
    assert not uniform(torch.zeros(1000), torch.ones(1000), rng=get_torch_generator(1)).equal(
        uniform(torch.zeros(1000), torch.ones(1000), rng=get_torch_generator(2))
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
        rng=get_torch_generator(1),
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
        rng=get_torch_generator(1),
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
        rng=get_torch_generator(1),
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
        rng=get_torch_generator(1),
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
        "startorch.random.bounded.torch.rand",
        Mock(return_value=torch.tensor([0.0, 0.5, 1.0])),
    ):
        assert log_uniform(
            torch.ones(3), torch.full((3,), 100.0), rng=get_torch_generator(1)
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
        log_uniform(torch.full((5,), 0.01), torch.ones(6), rng=get_torch_generator(1))


def test_log_uniform_same_random_seed() -> None:
    assert log_uniform(
        torch.ones(1000),
        torch.full((1000,), 100.0),
        rng=get_torch_generator(1),
    ).equal(
        log_uniform(
            torch.ones(1000),
            torch.full((1000,), 100.0),
            rng=get_torch_generator(1),
        )
    )


def test_log_uniform_different_random_seeds() -> None:
    assert not log_uniform(
        torch.ones(1000),
        torch.full((1000,), 100.0),
        rng=get_torch_generator(1),
    ).equal(
        log_uniform(
            torch.ones(1000),
            torch.full((1000,), 100.0),
            rng=get_torch_generator(2),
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
        rng=get_torch_generator(1),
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
        rng=get_torch_generator(1),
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
        rng=get_torch_generator(1),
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
        rng=get_torch_generator(1),
    )
    assert values.shape == (100000,)
    assert values.dtype == torch.float
    assert values.min() >= 0.1
    assert values.max() < high


def test_asinh_uniform_mock() -> None:
    with patch(
        "startorch.random.bounded.torch.rand",
        Mock(return_value=torch.tensor([0.0, 0.5, 1.0])),
    ):
        assert asinh_uniform(
            torch.full((3,), -100.0), torch.full((3,), 100.0), rng=get_torch_generator(1)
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
        asinh_uniform(torch.zeros(5), torch.ones(6), rng=get_torch_generator(1))


def test_asinh_uniform_same_random_seed() -> None:
    assert asinh_uniform(
        torch.full((1000,), -100.0),
        torch.full((1000,), 100.0),
        rng=get_torch_generator(1),
    ).equal(
        asinh_uniform(
            torch.full((1000,), -100.0),
            torch.full((1000,), 100.0),
            rng=get_torch_generator(1),
        )
    )


def test_asinh_uniform_different_random_seeds() -> None:
    assert not asinh_uniform(
        torch.full((1000,), -100.0),
        torch.full((1000,), 100.0),
        rng=get_torch_generator(1),
    ).equal(
        asinh_uniform(
            torch.full((1000,), -100.0),
            torch.full((1000,), 100.0),
            rng=get_torch_generator(2),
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
