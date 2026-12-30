from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.tensor import Add, Div, Fmod, Full, Mul, Normal, Sub
from startorch.tensor.math import _BinaryGenerator, _ReduceGenerator

if TYPE_CHECKING:
    from startorch.tensor import TensorGenerator

#########################
#     Tests for Add     #
#########################


def test_add_generate() -> None:
    assert torch.equal(Add([Full(1.0), 2.0, 3.0]).generate((2,)), torch.tensor([6.0, 6.0]))


def test_add_generate_one_term() -> None:
    assert torch.equal(Add([2.0]).generate((2,)), torch.tensor([2.0, 2.0]))


def test_add_generate_promotes_integers() -> None:
    assert torch.equal(Add([Full(1), 0.5]).generate((2,)), torch.tensor([1.5, 1.5]))


def test_add_empty() -> None:
    with pytest.raises(ValueError, match=r"terms must not be empty"):
        Add([])


#########################
#     Tests for Mul     #
#########################


def test_mul_generate() -> None:
    assert torch.equal(Mul([Full(2.0), 3.0, 4.0]).generate((2,)), torch.tensor([24.0, 24.0]))


def test_mul_empty() -> None:
    with pytest.raises(ValueError, match=r"factors must not be empty"):
        Mul([])


#########################
#     Tests for Sub     #
#########################


def test_sub_generate() -> None:
    assert torch.equal(Sub(5.0, 3.0).generate((2,)), torch.tensor([2.0, 2.0]))


#########################
#     Tests for Div     #
#########################


@pytest.mark.parametrize(
    ("rounding_mode", "value"), [(None, -2.5), ("trunc", -2.0), ("floor", -3.0)]
)
def test_div_generate(rounding_mode: str | None, value: float) -> None:
    generator = Div(-5.0, 2.0, rounding_mode=rounding_mode)
    assert torch.equal(generator.generate((2,)), torch.tensor([value, value]))


def test_div_incorrect_rounding_mode() -> None:
    with pytest.raises(ValueError, match=r"rounding_mode must be one of .* got 'up'"):
        Div(1.0, 2.0, rounding_mode="up")


##########################
#     Tests for Fmod     #
##########################


def test_fmod_generate() -> None:
    assert torch.equal(Fmod(-5.0, 2.0).generate((2,)), torch.tensor([-1.0, -1.0]))


################################
#     Tests shared by all     #
################################


@pytest.mark.parametrize(
    "generator",
    [
        Add([Normal(), Normal()]),
        Mul([Normal(), Normal()]),
        Sub(Normal(), Normal()),
        Div(Normal(), Normal()),
        Fmod(Normal(), Normal()),
    ],
    ids=lambda generator: type(generator).__name__,
)
def test_combinator_generate_same_random_seed(generator: TensorGenerator) -> None:
    assert torch.equal(
        generator.generate((2, 3), rng=make_torch_generator(1)),
        generator.generate((2, 3), rng=make_torch_generator(1)),
    )


def test__reduce_generator_left_to_right() -> None:
    generator = _ReduceGenerator([Full(10), Full(3), Full(2)], torch.sub)
    assert objects_are_equal(generator.generate((2,)), torch.full((2,), 5))


def test__binary_generator_operand_order() -> None:
    generator = _BinaryGenerator(Full(10), Full(3), torch.sub)
    assert objects_are_equal(generator.generate((2,)), torch.full((2,), 7))
