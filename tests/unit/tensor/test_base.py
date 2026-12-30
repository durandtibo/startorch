from __future__ import annotations

import math
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest
import torch
from coola.random import make_torch_generator

from startorch.tensor import Full, TensorGenerator, Uniform
from startorch.tensor.base import (
    sample_float,
    sample_int,
    validate_constant,
    validate_constant_bounds,
)
from startorch.utils.validation import validate_positive

#####################################
#     Tests for TensorGenerator     #
#####################################


def test_tensor_generator_generate_passes_checked_size_and_rng() -> None:
    rng = make_torch_generator(1)
    with patch.object(Full, "_generate", return_value=torch.ones(2)) as generate:
        Full(1.0).generate([np.int64(2)], rng=rng)
    generate.assert_called_once_with((2,), rng=rng)


def test_tensor_generator_generate_negative_size() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        Full(1.0).generate((2, -1))


def test_tensor_generator_generate_size_not_a_tuple() -> None:
    with pytest.raises(TypeError, match=r"has to be a tuple or a list"):
        Full(1.0).generate(4)


def test_tensor_generator_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        TensorGenerator()


##########################
#     Tests for Full     #
##########################


@pytest.mark.parametrize("size", [(), (4,), (2, 3), (2, 0)])
def test_full_generate_shape(size: tuple[int, ...]) -> None:
    assert Full(1.0).generate(size).shape == size


def test_full_generate_values() -> None:
    assert torch.equal(Full(42).generate((3,)), torch.tensor([42, 42, 42]))


def test_full_generate_dtype() -> None:
    assert Full(1, dtype=torch.float).generate((3,)).dtype == torch.float


def test_full_generate_draws_no_random_number() -> None:
    rng = make_torch_generator(1)
    state = rng.get_state()
    Full(1.0).generate((3,), rng=rng)
    assert torch.equal(rng.get_state(), state)


#######################################
#     Tests for validate_constant     #
#######################################


def test_validate_constant_valid() -> None:
    validate_constant(Full(1.0), validate_positive, "std")


@pytest.mark.parametrize("generator", [None, Uniform(-2.0, -1.0)])
def test_validate_constant_ignores_non_constant(generator: TensorGenerator | None) -> None:
    validate_constant(generator, validate_positive, "std")


def test_validate_constant_invalid() -> None:
    with pytest.raises(ValueError, match=r"All the `std` values have to be greater than 0"):
        validate_constant(Full(0.0), validate_positive, "std")


##################################
#     Tests for sample_float     #
##################################


def test_sample_float() -> None:
    assert torch.equal(sample_float(Full(1), (3,), None), torch.ones(3))


def test_sample_float_none() -> None:
    assert sample_float(None, (3,), None) is None


##############################################
#     Tests for validate_constant_bounds     #
##############################################


@pytest.mark.parametrize(
    ("min_value", "max_value"),
    [
        (None, None),
        (Full(1.0), None),
        (None, Full(1.0)),
        (Full(1.0), Full(1.0)),
        (Uniform(2.0, 3.0), Full(1.0)),
    ],
)
def test_validate_constant_bounds_valid(min_value: Full | None, max_value: Full | None) -> None:
    validate_constant_bounds(min_value, max_value)


def test_validate_constant_bounds_invalid() -> None:
    with pytest.raises(ValueError, match=r"`min_value` that is higher than"):
        validate_constant_bounds(Full(2.0), Full(1.0))


@pytest.mark.parametrize(
    ("min_value", "max_value"), [(Full(math.nan), None), (None, Full(math.nan))]
)
def test_validate_constant_bounds_nan(min_value: Full | None, max_value: Full | None) -> None:
    with pytest.raises(ValueError, match=r"values cannot be nan"):
        validate_constant_bounds(min_value, max_value)


@pytest.mark.parametrize(
    ("min_value", "max_value"), [(Full(-math.inf), None), (None, Full(math.inf))]
)
def test_validate_constant_bounds_infinite(min_value: Full | None, max_value: Full | None) -> None:
    validate_constant_bounds(min_value, max_value)


def test_validate_constant_bounds_names() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher than .* `high`"):
        validate_constant_bounds(Full(2.0), Full(1.0), "low", "high")


################################
#     Tests for sample_int     #
################################


@pytest.mark.parametrize("value", [0, 3, 2.0])
def test_sample_int(value: float) -> None:
    out = sample_int(Full(value), None, name="period", low=0)
    assert type(out) is int


def test_sample_int_value() -> None:
    assert sample_int(Full(3.0), None, name="period", low=1) == 3


@pytest.mark.parametrize("value", [2.7, math.nan, math.inf])
def test_sample_int_not_integer(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `period` values have to be"):
        sample_int(Full(value), None, name="period", low=1)


def test_sample_int_too_low() -> None:
    with pytest.raises(ValueError, match=r"greater or equal to 1"):
        sample_int(Full(0), None, name="period", low=1)


######################################
#     Tests for resolve_optional     #
######################################


def test_tensor_generator_resolve_optional_none() -> None:
    assert TensorGenerator.resolve_optional(None) is None


def test_tensor_generator_resolve_optional_number() -> None:
    assert isinstance(TensorGenerator.resolve_optional(1.0), Full)


@pytest.mark.parametrize(
    "value", [np.int64(3), np.int32(3), np.float32(3.0), np.float64(3.0), Fraction(3, 1)]
)
def test_tensor_generator_resolve_real_number(value: object) -> None:
    assert torch.equal(
        TensorGenerator.resolve(value).generate((2,)).to(torch.float), torch.tensor([3.0, 3.0])
    )


@pytest.mark.parametrize("value", [True, np.bool_(True), 1j, "1"])
def test_tensor_generator_resolve_not_real_number(value: object) -> None:
    with pytest.raises(TypeError, match=r"is not a TensorGenerator instance"):
        TensorGenerator.resolve(value)
