from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Field, Op
from startorch.op import Add, Div, Fmod, Linear, Mul, SineWave, Sub

#########################
#     Tests for Add     #
#########################


@pytest.mark.parametrize(
    ("values", "expected"), [([7.0], 7.0), ([7.0, 2.0], 9.0), ([7.0, 2.0, 1.0], 10.0)]
)
def test_add_apply(values: list[float], expected: float) -> None:
    inputs = [torch.tensor([value]) for value in values]
    assert objects_are_equal(Add().apply(*inputs), torch.tensor([expected]))


def test_add_apply_one_input_returns_a_copy() -> None:
    values = torch.ones(2)
    Add().apply(values).add_(1)
    assert objects_are_equal(values, torch.ones(2))


def test_add_apply_no_input() -> None:
    with pytest.raises(ValueError, match=r"Add takes at least 1 input"):
        Add().apply()


#########################
#     Tests for Mul     #
#########################


@pytest.mark.parametrize(
    ("values", "expected"), [([7.0], 7.0), ([7.0, 2.0], 14.0), ([7.0, 2.0, 3.0], 42.0)]
)
def test_mul_apply(values: list[float], expected: float) -> None:
    inputs = [torch.tensor([value]) for value in values]
    assert objects_are_equal(Mul().apply(*inputs), torch.tensor([expected]))


def test_mul_apply_one_input_returns_a_copy() -> None:
    values = torch.ones(2)
    Mul().apply(values).add_(1)
    assert objects_are_equal(values, torch.ones(2))


#######################################
#     Tests for binary operations     #
#######################################


@pytest.mark.parametrize(
    ("op", "expected"), [(Sub(), 5.0), (Div(), 3.5), (Fmod(), 1.0)], ids=["sub", "div", "fmod"]
)
def test_binary_apply(op: Sub | Div | Fmod, expected: float) -> None:
    out = op.apply(torch.tensor([7.0]), torch.tensor([2.0]))
    assert objects_are_equal(out, torch.tensor([expected]))


@pytest.mark.parametrize("op", [Sub(), Div(), Fmod()], ids=["sub", "div", "fmod"])
def test_binary_apply_one_input(op: Sub | Div | Fmod) -> None:
    with pytest.raises(ValueError, match=r"takes 2 input"):
        op.apply(torch.ones(1))


#########################
#     Tests for Div     #
#########################


@pytest.mark.parametrize(("rounding_mode", "expected"), [("floor", -4.0), ("trunc", -3.0)])
def test_div_apply_rounding_mode(rounding_mode: str, expected: float) -> None:
    out = Div(rounding_mode=rounding_mode).apply(torch.tensor([-7.0]), torch.tensor([2.0]))
    assert objects_are_equal(out, torch.tensor([expected]))


def test_div_incorrect_rounding_mode() -> None:
    with pytest.raises(ValueError, match=r"rounding_mode"):
        Div(rounding_mode="nope")


############################
#     Tests for Linear     #
############################


def test_linear_apply() -> None:
    out = Linear().apply(torch.tensor([2.0]), torch.tensor([3.0]), torch.tensor([1.0]))
    assert objects_are_equal(out, torch.tensor([7.0]))


def test_linear_apply_two_inputs() -> None:
    with pytest.raises(ValueError, match=r"Linear takes 3 input"):
        Linear().apply(torch.ones(1), torch.ones(1))


##############################
#     Tests for SineWave     #
##############################


def test_sine_wave_apply() -> None:
    out = SineWave().apply(
        torch.tensor([0.0, 1.0]),
        torch.tensor([0.25, 0.25]),
        torch.zeros(2),
        torch.tensor([2.0, 2.0]),
    )
    assert torch.allclose(out, torch.tensor([0.0, 2.0]))


def test_sine_wave_apply_one_input() -> None:
    with pytest.raises(ValueError, match=r"SineWave takes 4 input"):
        SineWave().apply(torch.ones(1))


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (
            Add(),
            [Field("int", (3,), time=True), Field("int", (3,), time=True)],
            Field("int", (3,), time=True),
        ),
        (
            Add(),
            [Field("int", (3,), time=True), Field("float", (3,), time=True)],
            Field("float", (3,), time=True),
        ),
        (Mul(), [Field("int", (3,), time=True)], Field("int", (3,), time=True)),
        (
            Sub(),
            [Field("int", (3,), time=True), Field("int", (3,), time=True)],
            Field("int", (3,), time=True),
        ),
        (
            Fmod(),
            [Field("int", (3,), time=True), Field("int", (3,), time=True)],
            Field("int", (3,), time=True),
        ),
        (
            Linear(),
            [
                Field("int", (3,), time=True),
                Field("int", (3,), time=True),
                Field("int", (3,), time=True),
            ],
            Field("int", (3,), time=True),
        ),
        (
            Div(),
            [Field("int", (3,), time=True), Field("int", (3,), time=True)],
            Field("float", (3,), time=True),
        ),
        (
            Div(rounding_mode="floor"),
            [Field("int", (3,), time=True), Field("int", (3,), time=True)],
            Field("int", (3,), time=True),
        ),
        (
            SineWave(),
            [
                Field("int", (3,), time=True),
                Field("int", (3,), time=True),
                Field("int", (3,), time=True),
                Field("int", (3,), time=True),
            ],
            Field("float", (3,), time=True),
        ),
    ],
)
def test_arithmetic_infer(operation: Op, inputs: list[Field], output: Field) -> None:
    assert operation.infer(*inputs) == output
