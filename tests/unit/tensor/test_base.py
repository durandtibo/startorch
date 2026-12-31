from __future__ import annotations

import math
from fractions import Fraction
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core.rng import split
from startorch.tensor import (
    Cauchy,
    Exponential,
    Full,
    HalfCauchy,
    HalfNormal,
    LogNormal,
    Normal,
    TensorGenerator,
    Uniform,
)
from startorch.tensor.base import (
    BoundedGenerator,
    _validate_fill_value,
    resolve_bounds,
    resolve_data,
    resolve_int,
    resolve_parameter,
    resolve_probability,
    sample_float,
    sample_int,
    sample_parameters,
)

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


@pytest.mark.parametrize("value", [True, False])
def test_full_bool_value(value: bool) -> None:
    assert Full(value).generate((2,)).dtype == torch.bool


@pytest.mark.parametrize("value", [np.int64(3), np.float32(3.0)])
def test_full_numpy_value(value: object) -> None:
    assert Full(value).generate((1,)).item() == 3


@pytest.mark.parametrize("value", ["a", None, 1j, [1.0]])
def test_full_incorrect_value(value: object) -> None:
    with pytest.raises(TypeError, match=r"value"):
        Full(value)


def test_full_dtype_name() -> None:
    assert Full(1.0, dtype="float64").generate((2,)).dtype == torch.float64


def test_full_incorrect_dtype() -> None:
    with pytest.raises(TypeError, match=r"Incorrect data type"):
        Full(1.0, dtype="abc")


def test_full_generate_draws_no_random_number() -> None:
    rng = make_torch_generator(1)
    state = rng.get_state()
    Full(1.0).generate((3,), rng=rng)
    assert torch.equal(rng.get_state(), state)


@pytest.mark.parametrize(
    ("value", "dtype"), [(-1, "uint8"), (1.7, "int64"), (300, "int8"), (2, "bool")]
)
def test_full_value_not_representable(value: float, dtype: str) -> None:
    with pytest.raises(ValueError, match=r"cannot be represented by the data type"):
        Full(value, dtype=dtype)


##########################################
#     Tests for _validate_fill_value     #
##########################################


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (True, torch.bool),
        (0, torch.bool),
        (255, torch.uint8),
        (-128, torch.int8),
        (2.0, torch.int64),
        (True, torch.float32),
        (0.1, torch.float32),
        (math.nan, torch.float32),
        (-math.inf, torch.float16),
        (1e39, torch.float64),
        (1.5, torch.complex64),
    ],
)
def test_validate_fill_value(value: float, dtype: torch.dtype) -> None:
    _validate_fill_value(value, dtype)


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (-1, torch.uint8),
        (256, torch.uint8),
        (300, torch.int8),
        (1.7, torch.int64),
        (math.nan, torch.int64),
        (math.inf, torch.int64),
        (2**70, torch.int64),
        (2, torch.bool),
        (1e39, torch.float32),
        (1e5, torch.float16),
    ],
)
def test_validate_fill_value_incorrect(value: float, dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match=r"cannot be represented by the data type"):
        _validate_fill_value(value, dtype)


#######################################
#     Tests for resolve_parameter     #
#######################################


def test_resolve_parameter_number() -> None:
    assert repr(resolve_parameter(2.0, "std")) == "Full(value=2.0, dtype=None)"


def test_resolve_parameter_generator() -> None:
    generator = Uniform()
    assert resolve_parameter(generator, "std") is generator


@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0])
def test_resolve_parameter_not_positive_allowed(value: float) -> None:
    assert isinstance(resolve_parameter(value, "mean"), Full)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_resolve_parameter_not_finite(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `mean` values have to be finite"):
        resolve_parameter(value, "mean")


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan])
def test_resolve_parameter_positive_invalid(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `std` values have to be greater than 0"):
        resolve_parameter(value, "std", positive=True)


def test_resolve_parameter_positive_infinite() -> None:
    with pytest.raises(ValueError, match=r"All the `std` values have to be finite"):
        resolve_parameter(math.inf, "std", positive=True)


def test_resolve_parameter_non_constant_is_not_checked() -> None:
    assert isinstance(resolve_parameter(Uniform(-2.0, -1.0), "std", positive=True), Uniform)


def test_resolve_parameter_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"is not a TensorGenerator instance"):
        resolve_parameter("a", "std")


##################################
#     Tests for sample_float     #
##################################


def test_sample_float() -> None:
    assert torch.equal(sample_float(Full(1), (3,), None), torch.ones(3))


def test_sample_float_none() -> None:
    assert sample_float(None, (3,), None) is None


####################################
#     Tests for resolve_bounds     #
####################################


def test_resolve_bounds() -> None:
    low, high = resolve_bounds(0.0, 1.0)
    assert (repr(low), repr(high)) == ("Full(value=0.0, dtype=None)", "Full(value=1.0, dtype=None)")


def test_resolve_bounds_none() -> None:
    assert resolve_bounds(None, None) == (None, None)


def test_resolve_bounds_equal() -> None:
    low, high = resolve_bounds(1.0, 1.0)
    assert isinstance(low, Full)
    assert isinstance(high, Full)


@pytest.mark.parametrize(("min_value", "max_value"), [(-math.inf, None), (None, math.inf)])
def test_resolve_bounds_infinite(min_value: float | None, max_value: float | None) -> None:
    assert resolve_bounds(min_value, max_value) != (None, None)


def test_resolve_bounds_non_constant_is_not_checked() -> None:
    low, _ = resolve_bounds(Uniform(2.0, 3.0), 1.0)
    assert isinstance(low, Uniform)


def test_resolve_bounds_not_ordered() -> None:
    with pytest.raises(ValueError, match=r"`min_value` that is higher than"):
        resolve_bounds(2.0, 1.0)


@pytest.mark.parametrize(("min_value", "max_value"), [(math.nan, None), (None, math.nan)])
def test_resolve_bounds_nan(min_value: float | None, max_value: float | None) -> None:
    with pytest.raises(ValueError, match=r"values cannot be nan"):
        resolve_bounds(min_value, max_value)


def test_resolve_bounds_names() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher than .* `high`"):
        resolve_bounds(2.0, 1.0, min_name="low", max_name="high")


#################################
#     Tests for resolve_int     #
#################################


@pytest.mark.parametrize("value", [1, 3, 2.0])
def test_resolve_int(value: float) -> None:
    assert isinstance(resolve_int(value, "period", low=1), Full)


def test_resolve_int_non_constant_is_not_checked() -> None:
    assert isinstance(resolve_int(Uniform(), "period", low=1), Uniform)


@pytest.mark.parametrize("value", [2.7, math.nan])
def test_resolve_int_not_integer(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `period` values have to be"):
        resolve_int(value, "period", low=1)


def test_resolve_int_too_low() -> None:
    with pytest.raises(ValueError, match=r"greater or equal to 1"):
        resolve_int(0, "period", low=1)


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


######################################
#     Tests for BoundedGenerator     #
######################################


def test_bounded_generator_calls_the_law() -> None:
    law = Mock(return_value=torch.ones(2))
    generator = BoundedGenerator(law, {"rate": Full(3.0)}, min_value=1.0, max_value=None)
    generator.generate((2,), rng=make_torch_generator(1))
    assert objects_are_equal(
        (law.call_args.args, law.call_args.kwargs["min_value"], law.call_args.kwargs["max_value"]),
        ((torch.full((2,), 3.0),), torch.ones(2), None),
    )


def test_bounded_generator_law_uses_the_values_stream() -> None:
    law = Mock(return_value=torch.ones(2))
    BoundedGenerator(law, {}, min_value=None, max_value=None).generate(
        (2,), rng=make_torch_generator(1)
    )
    expected = split(make_torch_generator(1), ["values"])["values"]
    assert objects_are_equal(
        torch.rand(3, generator=law.call_args.kwargs["rng"]), torch.rand(3, generator=expected)
    )


def test_bounded_generator_incorrect_bounds() -> None:
    with pytest.raises(ValueError, match=r"`min_value` that is higher"):
        BoundedGenerator(Mock(), {}, min_value=2.0, max_value=1.0)


@pytest.mark.parametrize("cls", [Exponential, HalfCauchy, HalfNormal, LogNormal])
@pytest.mark.parametrize("max_value", [0.0, -1.0])
def test_bounded_generator_positive_law_incorrect_max_value(cls: type, max_value: float) -> None:
    with pytest.raises(ValueError, match=r"`max_value` values have to be greater than 0"):
        cls(max_value=max_value)


@pytest.mark.parametrize("cls", [Cauchy, Normal])
def test_bounded_generator_negative_max_value(cls: type) -> None:
    assert cls(max_value=-1.0).generate((4,)).max() <= -1.0


#########################################
#     Tests for resolve_probability     #
#########################################


@pytest.mark.parametrize("value", [0.0, 0.5, 1])
def test_resolve_probability_constant(value: float) -> None:
    assert repr(resolve_probability(value, "prob")) == f"Full(value={value}, dtype=None)"


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_resolve_probability_out_of_range(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `prob` values have to be in \[0, 1\]"):
        resolve_probability(value, "prob")


def test_resolve_probability_positive() -> None:
    with pytest.raises(ValueError, match=r"All the `prob` values have to be greater than 0"):
        resolve_probability(0.0, "prob", positive=True)


def test_resolve_probability_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"TensorGenerator"):
        resolve_probability(True, "prob")


##################################
#     Tests for resolve_data     #
##################################


@pytest.mark.parametrize("value", [[1, 2], (1, 2), torch.tensor([1, 2])])
def test_resolve_data_integer_data(value: object) -> None:
    assert objects_are_equal(resolve_data(value), torch.tensor([1.0, 2.0]))


def test_resolve_data_keeps_floating_dtype() -> None:
    assert resolve_data(torch.ones(2, dtype=torch.float64)).dtype == torch.float64


def test_resolve_data_copies_the_data() -> None:
    value = torch.ones(2)
    resolve_data(value).add_(1)
    assert objects_are_equal(value, torch.ones(2))


def test_resolve_data_generator() -> None:
    generator = Full(1.0)
    assert resolve_data(generator) is generator


def test_resolve_data_number() -> None:
    assert repr(resolve_data(2.0)) == "Full(value=2.0, dtype=None)"


def test_resolve_data_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"TensorGenerator"):
        resolve_data("abc")


#######################################
#     Tests for sample_parameters     #
#######################################


def test_sample_parameters_values() -> None:
    values, _ = sample_parameters((2,), make_torch_generator(1), a=Full(1), b=None)
    assert objects_are_equal(values, [torch.ones(2), None])


def test_sample_parameters_stream_of_values() -> None:
    _, rng = sample_parameters((2,), make_torch_generator(1), a=Full(1.0))
    expected = split(make_torch_generator(1), ["values"])["values"]
    assert objects_are_equal(torch.rand(3, generator=rng), torch.rand(3, generator=expected))


def test_sample_parameters_stream_of_parameter() -> None:
    (value,), _ = sample_parameters((3,), make_torch_generator(1), a=Uniform())
    expected = Uniform().generate((3,), rng=split(make_torch_generator(1), ["a"])["a"])
    assert objects_are_equal(value, expected)


def test_sample_parameters_independent_of_other_parameters() -> None:
    (first, _), _ = sample_parameters((3,), make_torch_generator(1), a=Uniform(), b=Full(1.0))
    (second, _), _ = sample_parameters((3,), make_torch_generator(1), a=Uniform(), b=Uniform())
    assert objects_are_equal(first, second)


def test_sample_parameters_law_stream_independent_of_parameters() -> None:
    _, first = sample_parameters((3,), make_torch_generator(1), a=Full(1.0))
    _, second = sample_parameters((3,), make_torch_generator(1), a=Uniform())
    assert objects_are_equal(torch.rand(3, generator=first), torch.rand(3, generator=second))
