from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory.config import OBJECT_TARGET

from startorch.core import Op, Var
from startorch.ops import Abs, Add, Argmax, Cumsum, Exp, Neg, Sequential, Sub

################################
#     Tests for Sequential     #
################################


def test_sequential_apply_order() -> None:
    op = Sequential([Neg(), {OBJECT_TARGET: "startorch.ops.Exp"}])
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
            [Var("int", (3,)), Var("int", (3,))],
            Var("float", (3,)),
        ),
    ],
)
def test_sequential_infer(operation: Op, inputs: list[Var], output: Var) -> None:
    assert operation.infer(*inputs) == output


def test_sequential_infer_var() -> None:
    op = Sequential([Argmax(), Abs()])
    assert op.infer_var(Var("float", (4,))) == Var("int", (1,))


def test_sequential_compute_batch() -> None:
    out = Sequential([Add(), Abs()]).compute_batch([-torch.ones(2), torch.zeros(2, 3)])
    assert objects_are_equal(out, torch.ones(2, 3))


def test_sequential_over_time() -> None:
    assert Sequential([Abs(), Cumsum()]).axis == "time"


def test_sequential_not_over_time() -> None:
    assert Sequential([Abs()]).axis is None


def test_sequential_compute_one_steps_as_examples() -> None:
    op = Sequential([Add(), Cumsum()])
    out = op.compute_batch([torch.ones(2, 3), torch.ones(2, 3)])
    assert objects_are_equal(out, torch.tensor([[2.0, 4.0, 6.0], [2.0, 4.0, 6.0]]))


def test_sequential_compute_one_over_time_sequence() -> None:
    op = Sequential([Cumsum(), Argmax()])
    out = op._compute_one(Argmax(), [torch.tensor([[[1.0, 2.0], [3.0, 0.0]]])])
    assert objects_are_equal(out, torch.tensor([[[1], [0]]]))


def test_sequential_compute_one_step_operation() -> None:
    out = Sequential([Neg()])._compute_one(Neg(), [torch.ones(2, 3)])
    assert objects_are_equal(out, -torch.ones(2, 3))
