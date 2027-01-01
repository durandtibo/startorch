from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Op, Var
from startorch.ops import Fmod, Linear, SineWave

##########################
#     Tests for Fmod     #
#######################################


def test_fmod_apply() -> None:
    out = Fmod().apply(torch.tensor([7.0]), torch.tensor([2.0]))
    assert objects_are_equal(out, torch.tensor([1.0]))


def test_fmod_apply_one_input() -> None:
    with pytest.raises(ValueError, match=r"takes 2 input"):
        Fmod().apply(torch.ones(1))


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
            Fmod(),
            [Var("int", (3,)), Var("int", (3,))],
            Var("int", (3,)),
        ),
        (
            Linear(),
            [
                Var("int", (3,)),
                Var("int", (3,)),
                Var("int", (3,)),
            ],
            Var("int", (3,)),
        ),
        (
            SineWave(),
            [
                Var("int", (3,)),
                Var("int", (3,)),
                Var("int", (3,)),
                Var("int", (3,)),
            ],
            Var("float", (3,)),
        ),
    ],
)
def test_arithmetic_infer(operation: Op, inputs: list[Var], output: Var) -> None:
    assert operation.infer(*inputs) == output


def test_fmod_infer_bool() -> None:
    with pytest.raises(TypeError, match=r"Fmod does not support values of kind 'bool'"):
        Fmod().infer(Var("bool"), Var("bool"))


def test_fmod_infer_bool_divisor() -> None:
    with pytest.raises(TypeError, match=r"Fmod does not support values of kind 'bool'"):
        Fmod().infer(Var("int"), Var("bool"))
