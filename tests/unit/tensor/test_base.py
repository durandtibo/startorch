from __future__ import annotations

import pytest
import torch

from startorch.tensor import Full, TensorGenerator, Uniform
from startorch.tensor.base import check_constant, draw_float
from startorch.utils.seed import get_torch_generator
from startorch.utils.validation import check_positive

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
