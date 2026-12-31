from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import patch

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory.config import OBJECT_TARGET
from coola.random import make_torch_generator
from typing_extensions import override

from startorch.core import Field, Full, Generator, Stream, generate_batch, generate_tensor
from startorch.core.generator import _validate_data, _validate_fill_value
from startorch.example.tabular import SwissRoll
from startorch.tensor import Uniform

###############################
#     Tests for Generator     #
###############################

if TYPE_CHECKING:
    from startorch.core.field import Spec


class Echo(Generator):
    spec: ClassVar[dict[str, Field]] = {"a": Field()}
    min_ndim = 1
    max_ndim = 2

    @override
    def _generate(
        self,
        size: tuple[int, ...],
        *,
        stream: Stream,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        return {"a": torch.zeros(size)}


class Zeros(Generator):
    @override
    def _generate(
        self,
        size: tuple[int, ...],
        *,
        stream: Stream,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.zeros(size)


def test_generator_generate_tensor() -> None:
    assert objects_are_equal(Zeros().generate([2, 3]), torch.zeros(2, 3))


def test_generator_generate_batch() -> None:
    assert objects_are_equal(Echo().generate([2, 3]), {"a": torch.zeros(2, 3)})


def test_generator_generate_passes_checked_size_and_rng() -> None:
    rng = make_torch_generator(1)
    with patch.object(Zeros, "_generate", return_value=torch.ones(2)) as generate:
        Zeros().generate([np.int64(2)], rng=rng)
    generate.assert_called_once_with(
        (2,), stream=Stream.from_rng(make_torch_generator(1)), device=torch.device("cpu")
    )


def test_generator_generate_negative_size() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        Zeros().generate((2, -1))


def test_generator_generate_size_not_a_tuple() -> None:
    with pytest.raises(TypeError, match=r"has to be a tuple or a list"):
        Zeros().generate(4)


def test_generator_generate_not_enough_dimensions() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        Echo().generate(())


def test_generator_generate_too_many_dimensions() -> None:
    with pytest.raises(ValueError, match=r"at most 2 dimension"):
        Echo().generate((1, 2, 3))


def test_generator_generate_wrong_output() -> None:
    with (
        patch.object(Echo, "_generate", return_value={"b": torch.ones(1)}),
        pytest.raises(KeyError, match=r"are not the declared keys"),
    ):
        Echo().generate((1,))


def test_generator_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        Generator()


@pytest.mark.parametrize("value", [2, 2.0, np.float32(2.0)])
def test_generator_resolve_number(value: float) -> None:
    assert isinstance(Generator.resolve(value), Full)


def test_generator_resolve_dict() -> None:
    generator = Generator.resolve({OBJECT_TARGET: "startorch.example.tabular.SwissRoll"})
    assert isinstance(generator, SwissRoll)


@pytest.mark.parametrize("value", [True, "a", None])
def test_generator_resolve_incorrect(value: object) -> None:
    with pytest.raises(TypeError, match=r"is not a Generator instance"):
        Generator.resolve(value)


def test_generator_resolve_tensor() -> None:
    generator = Uniform()
    assert Generator.resolve_tensor(generator) is generator


def test_generator_resolve_tensor_batch() -> None:
    with pytest.raises(TypeError, match=r"Expected a generator of tensors but SwissRoll"):
        Generator.resolve_tensor(SwissRoll())


def test_generator_resolve_batch() -> None:
    generator = SwissRoll()
    assert Generator.resolve_batch(generator) is generator


@pytest.mark.parametrize("value", [1.0, Uniform()])
def test_generator_resolve_batch_tensor(value: object) -> None:
    with pytest.raises(TypeError, match=r"Expected a generator of batches"):
        Generator.resolve_batch(value)


def test_generator_resolve_optional_none() -> None:
    assert Generator.resolve_optional(None) is None


def test_generator_resolve_optional_number() -> None:
    assert isinstance(Generator.resolve_optional(1.0), Full)


def test_generator_resolve_optional_batch() -> None:
    with pytest.raises(TypeError, match=r"Expected a generator of tensors"):
        Generator.resolve_optional(SwissRoll())


#####################################
#     Tests for generate_tensor     #
#####################################


def test_generate_tensor() -> None:
    assert objects_are_equal(generate_tensor(Full(1.0), (2,)), torch.ones(2))


def test_generate_tensor_rng() -> None:
    assert objects_are_equal(
        generate_tensor(Uniform(), (3,), rng=make_torch_generator(1)),
        Uniform().generate((3,), rng=make_torch_generator(1)),
    )


def test_generate_tensor_batch_generator() -> None:
    with pytest.raises(TypeError, match=r"Expected a tensor from SwissRoll"):
        generate_tensor(SwissRoll(), (2,))


####################################
#     Tests for generate_batch     #
####################################


def test_generate_batch() -> None:
    assert objects_are_equal(generate_batch(Echo(), (2,)), {"a": torch.zeros(2)})


def test_generate_batch_tensor_generator() -> None:
    with pytest.raises(TypeError, match=r"Expected a batch from Full"):
        generate_batch(Full(1.0), (2,))


####################################
#     Tests for _validate_data     #
####################################


@pytest.mark.parametrize(
    ("data", "spec"),
    [
        (torch.ones(1), Field()),
        (torch.ones(2, 3), Field("float", (3,))),
        ({"a": torch.ones(1), "b": torch.ones(1)}, {"b": Field(), "a": Field("float")}),
        ({}, {}),
    ],
)
def test_validate_data(data: object, spec: Spec) -> None:
    _validate_data(data, spec)


def test_validate_data_not_a_tensor() -> None:
    with pytest.raises(TypeError, match=r"has to generate a tensor"):
        _validate_data({}, Field())


def test_validate_data_not_a_dict() -> None:
    with pytest.raises(TypeError, match=r"has to generate a dict"):
        _validate_data(torch.ones(1), {"a": Field()})


@pytest.mark.parametrize("data", [{}, {"b": 1}, {"a": 1, "b": 2}])
def test_validate_data_wrong_keys(data: dict) -> None:
    with pytest.raises(KeyError, match=r"are not the declared keys"):
        _validate_data(data, {"a": Field()})


def test_validate_data_wrong_kind() -> None:
    with pytest.raises(TypeError, match=r"The generated tensor has to be of kind 'int'"):
        _validate_data(torch.ones(1), Field("int"))


def test_validate_data_wrong_shape_of_key() -> None:
    with pytest.raises(ValueError, match=r"The value of 'a' has to end with the shape \(2,\)"):
        _validate_data({"a": torch.ones(1)}, {"a": Field(shape=(2,))})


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


def test_generator_generate_int_seed() -> None:
    with patch.object(Zeros, "_generate", return_value=torch.zeros(2)) as generate:
        Zeros().generate((2,), rng=42)
    assert generate.call_args.kwargs["stream"] == Stream(42)


def test_generator_generate_device() -> None:
    with patch.object(Zeros, "_generate", return_value=torch.zeros(2)) as generate:
        Zeros().generate((2,), device="meta")
    assert generate.call_args.kwargs["device"] == torch.device("meta")


def test_generator_keys_of_batch() -> None:
    assert Echo().keys == ("a",)


def test_generator_keys_of_tensor() -> None:
    assert Full(1.0).keys is None


@pytest.mark.parametrize(
    ("value", "dtype", "kind"),
    [(True, None, "bool"), (1, None, "int"), (1.0, None, "float"), (1, torch.float32, "float")],
)
def test_full_spec(value: float, dtype: torch.dtype | None, kind: str) -> None:
    assert Full(value, dtype=dtype).spec == Field(kind, ())
