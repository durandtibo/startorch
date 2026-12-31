from __future__ import annotations

import pytest
import torch

from startorch import op
from startorch.core import Field, Op
from startorch.op import Abs, Exp, Neg

PAIRS = [
    (op.Abs, torch.abs),
    (op.Acosh, torch.acosh),
    (op.Asinh, torch.asinh),
    (op.Atanh, torch.atanh),
    (op.Ceil, torch.ceil),
    (op.Cos, torch.cos),
    (op.Cosh, torch.cosh),
    (op.Exp, torch.exp),
    (op.Expm1, torch.expm1),
    (op.Floor, torch.floor),
    (op.Frac, torch.frac),
    (op.Log, torch.log),
    (op.Log1p, torch.log1p),
    (op.Neg, torch.neg),
    (op.Rsqrt, torch.rsqrt),
    (op.Sigmoid, torch.sigmoid),
    (op.Sin, torch.sin),
    (op.Sinc, torch.sinc),
    (op.Sinh, torch.sinh),
    (op.Sqrt, torch.sqrt),
    (op.Tan, torch.tan),
    (op.Tanh, torch.tanh),
]

############################################
#     Tests for elementwise operations     #
############################################


@pytest.mark.parametrize(("cls", "function"), PAIRS)
def test_elementwise_apply(cls: type, function: object) -> None:
    values = torch.tensor([0.5, 1.5])
    assert torch.equal(cls().apply(values).nan_to_num(), function(values).nan_to_num())


@pytest.mark.parametrize("cls", [cls for cls, _ in PAIRS])
def test_elementwise_apply_does_not_change_input(cls: type) -> None:
    values = torch.tensor([0.5, 1.5])
    cls().apply(values)
    assert torch.equal(values, torch.tensor([0.5, 1.5]))


def test_elementwise_repr() -> None:
    assert repr(op.Abs()) == "Abs()"


def test_elementwise_apply_two_inputs() -> None:
    with pytest.raises(ValueError, match=r"Abs takes 1 input"):
        op.Abs().apply(torch.ones(1), torch.ones(1))


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (Abs(), [Field("int", (3,), time=True)], Field("int", (3,), time=True)),
        (Neg(), [Field("int", (3,), time=True)], Field("int", (3,), time=True)),
        (Exp(), [Field("int", (3,), time=True)], Field("float", (3,), time=True)),
    ],
)
def test_unary_infer(operation: Op, inputs: list[Field], output: Field) -> None:
    assert operation.infer(*inputs) == output
