from __future__ import annotations

import math
from fractions import Fraction
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Full, Generator
from startorch.core.rng import split
from startorch.tensor import Cauchy, Exponential, HalfCauchy, HalfNormal, LogNormal, Normal, Uniform
from startorch.tensor.base import (
    BoundedGenerator,
    _split_parameters,
    _to_number,
    resolve_bounds,
    resolve_data,
    sample_checked_parameters,
    sample_float,
    sample_int,
    sample_parameters,
)
from startorch.utils.domain import NON_NEGATIVE_INTEGER, POSITIVE_INTEGER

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


################################
#     Tests for sample_int     #
################################


@pytest.mark.parametrize("value", [0, 3, 2.0])
def test_sample_int(value: float) -> None:
    out = sample_int(Full(value), None, name="period", domain=NON_NEGATIVE_INTEGER)
    assert type(out) is int


def test_sample_int_value() -> None:
    assert sample_int(Full(3.0), None, name="period", domain=POSITIVE_INTEGER) == 3


@pytest.mark.parametrize("value", [2.7, math.nan, math.inf])
def test_sample_int_not_integer(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `period` values have to be"):
        sample_int(Full(value), None, name="period", domain=POSITIVE_INTEGER)


def test_sample_int_too_low() -> None:
    with pytest.raises(ValueError, match=r"greater or equal to 1"):
        sample_int(Full(0), None, name="period", domain=POSITIVE_INTEGER)


######################################
#     Tests for resolve_optional     #
######################################


def test_tensor_generator_resolve_optional_none() -> None:
    assert Generator.resolve_optional(None) is None


def test_tensor_generator_resolve_optional_number() -> None:
    assert isinstance(Generator.resolve_optional(1.0), Full)


@pytest.mark.parametrize(
    "value", [np.int64(3), np.int32(3), np.float32(3.0), np.float64(3.0), Fraction(3, 1)]
)
def test_tensor_generator_resolve_real_number(value: object) -> None:
    assert torch.equal(
        Generator.resolve_tensor(value).generate((2,)).to(torch.float), torch.tensor([3.0, 3.0])
    )


@pytest.mark.parametrize("value", [True, np.bool_(True), 1j, "1"])
def test_tensor_generator_resolve_not_real_number(value: object) -> None:
    with pytest.raises(TypeError, match=r"is not a Generator instance"):
        Generator.resolve_tensor(value)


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
    with pytest.raises(TypeError, match=r"Generator"):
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


###############################################
#     Tests for sample_checked_parameters     #
###############################################


def test_sample_checked_parameters_constants_are_numbers() -> None:
    values, _ = sample_checked_parameters((3,), None, "normal", {"mean": Full(1), "std": Full(2.0)})
    assert values == [1.0, 2.0]


def test_sample_checked_parameters_generated() -> None:
    values, _ = sample_checked_parameters((3,), None, "exponential", {"rate": Uniform(1.0, 2.0)})
    assert values[0].shape == (3,)


def test_sample_checked_parameters_same_streams_as_sample_parameters() -> None:
    parameters = {"mean": Uniform(), "std": Uniform(1.0, 2.0)}
    values, rng = sample_checked_parameters((3,), make_torch_generator(1), "normal", parameters)
    expected, expected_rng = sample_parameters((3,), make_torch_generator(1), **parameters)
    assert objects_are_equal([values, rng.get_state()], [list(expected), expected_rng.get_state()])


def test_sample_checked_parameters_out_of_domain() -> None:
    with pytest.raises(ValueError, match=r"All the `rate` values have to be greater than 0"):
        sample_checked_parameters((3,), None, "exponential", {"rate": Uniform(-2.0, -1.0)})


class _WrongShape(Generator):
    def _generate(self, size: tuple[int, ...], *, rng: torch.Generator | None) -> torch.Tensor:
        return torch.rand(len(size), generator=rng)


def test_sample_checked_parameters_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shape of `rate`"):
        sample_checked_parameters((3,), None, "exponential", {"rate": _WrongShape()})


def test_sample_checked_parameters_relations() -> None:
    relations = Mock(side_effect=ValueError("inconsistent"))

    with pytest.raises(ValueError, match=r"inconsistent"):
        sample_checked_parameters(
            (3,),
            None,
            "exponential",
            {"rate": Uniform(1.0, 2.0)},
            relations=relations,
            conditions=lambda _: [torch.tensor(False)],
        )


def test_sample_checked_parameters_conditions_without_relations() -> None:
    with pytest.raises(ValueError, match=r"parameters of the law 'exponential' are not consistent"):
        sample_checked_parameters(
            (3,),
            None,
            "exponential",
            {"rate": Uniform(1.0, 2.0)},
            conditions=lambda _: [torch.tensor(False)],
        )


########################################
#     Tests for _split_parameters      #
########################################


def test__split_parameters_skips_constants() -> None:
    streams = _split_parameters(None, {"a": Full(1.0), "b": None, "c": Uniform()})
    assert list(streams) == ["c", "values"]


################################
#     Tests for _to_number     #
################################


@pytest.mark.parametrize(
    ("generator", "expected"),
    # 0.1 in float32 is 0.10000000149011612
    [(Full(2), 2.0), (Full(True), 1.0), (Full(0.1), 0.10000000149011612)],
)
def test__to_number(generator: Full, expected: float) -> None:
    assert _to_number(generator) == expected
