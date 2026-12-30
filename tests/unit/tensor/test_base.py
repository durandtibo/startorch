from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.tensor import Full, TensorGenerator, Uniform
from startorch.tensor.base import check_constant, draw_float
from startorch.utils.seed import get_torch_generator
from startorch.utils.validation import check_positive

#####################################
#     Tests for TensorGenerator     #
#####################################


def test_is_config_tensor_generator_true() -> None:
    assert is_config({OBJECT_TARGET: "startorch.tensor.Uniform"}, TensorGenerator)


def test_is_config_tensor_generator_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, TensorGenerator)


def test_tensor_generator_resolve_object() -> None:
    generator = Uniform()
    assert TensorGenerator.resolve(generator) is generator


def test_tensor_generator_resolve_config() -> None:
    generator = TensorGenerator.resolve({OBJECT_TARGET: "startorch.tensor.Uniform"})
    assert isinstance(generator, Uniform)


@pytest.mark.parametrize("value", [2, 2.5])
def test_tensor_generator_resolve_number(value: float) -> None:
    assert repr(TensorGenerator.resolve(value)) == f"Full(value={value}, dtype=None)"


@pytest.mark.parametrize("value", [True, "abc", None])
def test_tensor_generator_resolve_wrong_type(value: Any) -> None:
    with pytest.raises(TypeError, match=r"expected a TensorGenerator, got"):
        TensorGenerator.resolve(value)


def test_tensor_generator_resolve_config_wrong_kind() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        TensorGenerator.resolve({OBJECT_TARGET: "startorch.transformer.Identity"})


def test_tensor_generator_resolve_number_for_child_class() -> None:
    with pytest.raises(TypeError, match=r"expected a Uniform, got Full"):
        Uniform.resolve(1.0)


def test_tensor_generator_repr_shows_constants_as_numbers() -> None:
    assert repr(Uniform(1.0, 2.0)) == "Uniform(low=1.0, high=2.0)"


def test_tensor_generator_repr_shows_full_with_dtype() -> None:
    assert repr(Uniform(Full(1.0, dtype=torch.double), 2.0)) == (
        "Uniform(\n  (low): Full(value=1.0, dtype=torch.float64)\n  (high): 2.0\n)"
    )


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
    rng = get_torch_generator(1)
    state = rng.get_state()
    Full(1.0).generate((3,), rng=rng)
    assert torch.equal(rng.get_state(), state)


####################################
#     Tests for check_constant     #
####################################


def test_check_constant_valid() -> None:
    check_constant(Full(1.0), check_positive, "std")


@pytest.mark.parametrize("generator", [None, Uniform(-2.0, -1.0)])
def test_check_constant_ignores_non_constant(generator: TensorGenerator | None) -> None:
    check_constant(generator, check_positive, "std")


def test_check_constant_invalid() -> None:
    with pytest.raises(ValueError, match=r"All the `std` values have to be greater than 0"):
        check_constant(Full(0.0), check_positive, "std")


################################
#     Tests for draw_float     #
################################


def test_draw_float() -> None:
    assert torch.equal(draw_float(Full(1), (3,), None), torch.ones(3))


def test_draw_float_none() -> None:
    assert draw_float(None, (3,), None) is None
