from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from typing_extensions import override

from startorch.core import Var
from startorch.datasets.sequence.utils import TokenOp, check_length, draw_lengths


class Zeros(TokenOp):
    @override
    def forward(self, *inputs: torch.Tensor, stream: object) -> torch.Tensor:
        return inputs[0]


#############################
#     Tests for TokenOp     #
#############################


def test_token_op_over_time() -> None:
    assert Zeros(num_columns=2, num_tokens=5).over_time


def test_token_op_infer_categories() -> None:
    assert Zeros(num_columns=2, num_tokens=5).infer(Var("int")).categories == 5


def test_token_op_infer() -> None:
    assert Zeros(num_columns=2, num_tokens=5).infer(Var("int", ())) == Var(
        "int", (2,), categories=5
    )


##################################
#     Tests for check_length     #
##################################


def test_check_length_minimum() -> None:
    assert check_length(3, 3) is None


def test_check_length_too_short() -> None:
    with pytest.raises(ValueError, match=r"at least 3 \(received 2\)"):
        check_length(2, 3)


##################################
#     Tests for draw_lengths     #
##################################


def test_draw_lengths() -> None:
    assert objects_are_equal(
        draw_lengths(torch.tensor([0.0, 0.49, 0.5, 0.999, 1.0]), 2, 3),
        torch.tensor([2, 2, 3, 3, 3]),
    )


def test_draw_lengths_one_value() -> None:
    assert objects_are_equal(draw_lengths(torch.tensor([0.0, 0.9]), 4, 4), torch.tensor([4, 4]))


def test_draw_lengths_empty() -> None:
    assert draw_lengths(torch.zeros(0), 1, 3).shape == (0,)
