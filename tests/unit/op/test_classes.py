from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Field, Op, Var
from startorch.op import Argmax, Threshold

############################
#     Tests for Argmax     #
############################


def test_argmax_repr() -> None:
    assert repr(Argmax()) == "Argmax()"


def test_argmax_apply() -> None:
    out = Argmax().apply(torch.tensor([[0.0, 2.0, 1.0], [3.0, 0.0, 1.0]]))
    assert objects_are_equal(out, torch.tensor([[1], [0]]))


def test_argmax_apply_tie() -> None:
    assert objects_are_equal(Argmax().apply(torch.tensor([1.0, 1.0])), torch.tensor([0]))


@pytest.mark.parametrize("size", [(), (0,), (2, 3)])
def test_argmax_apply_shape(size: tuple[int, ...]) -> None:
    assert Argmax().apply(torch.ones(*size, 4)).shape == (*size, 1)


def test_argmax_apply_no_class() -> None:
    with pytest.raises(ValueError, match=r"at least 1 class"):
        Argmax().apply(torch.ones(2, 0))


###############################
#     Tests for Threshold     #
###############################


def test_threshold_repr() -> None:
    assert repr(Threshold(1)) == "Threshold(threshold=1.0)"


def test_threshold_apply() -> None:
    out = Threshold(0.5).apply(torch.tensor([0.2, 0.5, 0.9]))
    assert objects_are_equal(out, torch.tensor([0, 0, 1]))


def test_threshold_apply_integers() -> None:
    assert objects_are_equal(Threshold().apply(torch.tensor([-1, 1])), torch.tensor([0, 1]))


@pytest.mark.parametrize("size", [(0, 2), (2, 3, 4)])
def test_threshold_apply_shape(size: tuple[int, ...]) -> None:
    assert Threshold().apply(torch.ones(size)).shape == size


@pytest.mark.parametrize("threshold", [float("nan"), float("inf")])
def test_threshold_incorrect_value(threshold: float) -> None:
    with pytest.raises(ValueError, match=r"threshold"):
        Threshold(threshold)


def test_threshold_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"threshold"):
        Threshold("0")


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (Argmax(), [Field("float", (3,), time=True)], Field("int", (1,), time=True)),
        (Argmax(), [Field()], Field("int", (1,))),
        (Threshold(), [Field("float", (3,), time=True)], Field("int", (3,), time=True)),
    ],
)
def test_classes_infer(operation: Op, inputs: list[Field], output: Field) -> None:
    assert operation.infer(*inputs) == output


def test_argmax_infer_categories() -> None:
    assert Argmax().infer_categories(Var("float", (3,))) == 3


def test_threshold_infer_categories() -> None:
    assert Threshold().infer_categories(Var("float")) == 2
