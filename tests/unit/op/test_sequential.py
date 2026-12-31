from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory.config import OBJECT_TARGET

from startorch.core import Field, Op, Var
from startorch.op import Abs, Add, Argmax, Exp, MissingValues, Neg, Sequential, Sub

################################
#     Tests for Sequential     #
################################


def test_sequential_apply_order() -> None:
    op = Sequential([Neg(), {OBJECT_TARGET: "startorch.op.Exp"}])
    assert torch.equal(op.apply(torch.tensor([0.0])), torch.tensor([1.0]))


def test_sequential_apply_first_operation_with_two_inputs() -> None:
    op = Sequential([Sub(), Abs()])
    assert torch.equal(op.apply(torch.tensor([1.0]), torch.tensor([3.0])), torch.tensor([2.0]))


def test_sequential_check_num_inputs() -> None:
    with pytest.raises(ValueError, match=r"Sub takes 2 input"):
        Sequential([Sub(), Exp()]).check_num_inputs(1)


def test_sequential_second_operation_with_two_inputs() -> None:
    with pytest.raises(ValueError, match=r"Sub takes 2 input"):
        Sequential([Abs(), Sub()])


def test_sequential_empty() -> None:
    with pytest.raises(ValueError, match=r"ops must not be empty"):
        Sequential([])


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (
            Sequential([Add(), Exp()]),
            [Field("int", (3,), time=True), Field("int", (3,), time=True)],
            Field("float", (3,), time=True),
        ),
    ],
)
def test_sequential_infer(operation: Op, inputs: list[Field], output: Field) -> None:
    assert operation.infer(*inputs) == output


def test_sequential_op_with_several_outputs() -> None:
    with pytest.raises(ValueError, match=r"have to have one output"):
        Sequential([MissingValues(0.5)])


def test_sequential_infer_var() -> None:
    op = Sequential([Argmax(), Abs()])
    assert op.infer_var(Var("float", (4,))) == Var("int", (1,))


def test_sequential_compute_batch() -> None:
    out = Sequential([Add(), Abs()]).compute_batch([-torch.ones(2), torch.zeros(2, 3)])
    assert objects_are_equal(out, torch.ones(2, 3))
