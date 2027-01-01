from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch import ops
from startorch.core import Op, Var
from startorch.ops import Ceil, Exp, Floor, Frac, Log

PAIRS = [
    (ops.Abs, torch.abs),
    (ops.Acosh, torch.acosh),
    (ops.Asinh, torch.asinh),
    (ops.Atanh, torch.atanh),
    (ops.Ceil, torch.ceil),
    (ops.Cos, torch.cos),
    (ops.Cosh, torch.cosh),
    (ops.Exp, torch.exp),
    (ops.Expm1, torch.expm1),
    (ops.Floor, torch.floor),
    (ops.Frac, torch.frac),
    (ops.Log, torch.log),
    (ops.Log1p, torch.log1p),
    (ops.Neg, torch.neg),
    (ops.Rsqrt, torch.rsqrt),
    (ops.Sigmoid, torch.sigmoid),
    (ops.Sin, torch.sin),
    (ops.Sinc, torch.sinc),
    (ops.Sinh, torch.sinh),
    (ops.Sqrt, torch.sqrt),
    (ops.Tan, torch.tan),
    (ops.Tanh, torch.tanh),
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
    assert repr(ops.Abs()) == "Abs()"


def test_elementwise_apply_two_inputs() -> None:
    with pytest.raises(ValueError, match=r"Abs takes 1 input"):
        ops.Abs().apply(torch.ones(1), torch.ones(1))


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (Exp(), [Var("int", (3,))], Var("float", (3,))),
    ],
)
def test_unary_infer(operation: Op, inputs: list[Var], output: Var) -> None:
    assert operation.infer(*inputs) == output


@pytest.mark.parametrize(
    ("operation", "kind"),
    [(Ceil(), "bool"), (Floor(), "bool"), (Frac(), "bool"), (Frac(), "int")],
)
def test_unary_infer_unsupported_kind(operation: Op, kind: str) -> None:
    with pytest.raises(TypeError, match=rf"does not support values of kind '{kind}'"):
        operation.infer(Var(kind))


def test_exp_invert() -> None:
    value, log_abs_det = Exp().invert(torch.tensor([1.0, -1.0]), [None])
    assert objects_are_allclose(
        (value, log_abs_det), (torch.tensor([0.0, 0.0]), torch.tensor([0.0, torch.inf]))
    )


def test_log_invert() -> None:
    value, log_abs_det = Log().invert(torch.tensor([0.0]), [None])
    assert objects_are_allclose((value, log_abs_det), (torch.tensor([1.0]), torch.tensor([-0.0])))
