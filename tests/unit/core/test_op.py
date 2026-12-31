from __future__ import annotations

import pytest
import torch
from coola.factory.config import OBJECT_TARGET

from startorch.core import Field, Op
from startorch.op import Abs

########################
#     Tests for Op     #
########################


class Double(Op):
    def _apply(self, *inputs: torch.Tensor, **kwargs: object) -> torch.Tensor:
        return inputs[0] * kwargs.get("factor", 2)


class Count(Double):
    num_inputs = None


def test_op_apply() -> None:
    assert torch.equal(Double().apply(torch.ones(2)), torch.full((2,), 2.0))


@pytest.mark.parametrize("num_inputs", [0, 2])
def test_op_apply_incorrect_number_of_inputs(num_inputs: int) -> None:
    with pytest.raises(ValueError, match=r"Double takes 1 input"):
        Double().apply(*[torch.ones(1)] * num_inputs)


@pytest.mark.parametrize("num_inputs", [1, 3])
def test_op_check_num_inputs_any(num_inputs: int) -> None:
    Count().check_num_inputs(num_inputs)


def test_op_check_num_inputs_any_zero() -> None:
    with pytest.raises(ValueError, match=r"at least 1 input"):
        Count().check_num_inputs(0)


def test_op_resolve_dict() -> None:
    assert isinstance(Op.resolve({OBJECT_TARGET: "startorch.op.Abs"}), Abs)


def test_op_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Op"):
        Op.resolve({OBJECT_TARGET: "startorch.tensor.Uniform"})


def test_op_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        Op()


def test_op_infer_default_is_unknown() -> None:
    assert Double().infer(Field("float", (2,))) == Field()


def test_op_infer_incorrect_number_of_inputs() -> None:
    with pytest.raises(ValueError, match=r"takes 1 input"):
        Double().infer(Field(), Field())
