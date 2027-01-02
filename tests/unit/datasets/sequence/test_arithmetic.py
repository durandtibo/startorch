from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import arithmetic
from startorch.datasets.sequence.arithmetic import (
    _infer_addition_tokens,
    _make_addition,
    addition_tokens,
)

####################################
#     Tests for _make_addition     #
####################################


def test_make_addition() -> None:
    # 95 + 17 = 112 and 3 + 4 = 7
    data = _make_addition(
        torch.tensor([[5, 9], [3, 8]]), torch.tensor([[7, 1], [4, 8]]), torch.tensor([2, 1]), 10
    )
    assert objects_are_equal(
        data,
        (
            torch.tensor([[10, 6, 11, 2, 8, 12, 0, 0, 0, 0], [4, 11, 5, 12, 0, 0, 0, 0, 0, 0]]),
            torch.tensor([[0, 0, 0, 0, 0, 0, 2, 2, 3, 0], [0, 0, 0, 0, 1, 8, 0, 0, 0, 0]]),
        ),
    )


####################################
#     Tests for addition_tokens     #
####################################


def test_addition_tokens_apply_mask() -> None:
    digits = torch.zeros(2, 9, 2, dtype=torch.long)
    fraction = torch.tensor([[0.0] * 9, [0.9] * 9])
    output = addition_tokens.apply(digits, fraction, min_digits=1)
    assert output[..., 2].sum(dim=1).tolist() == [6, 9]


################################
#     Tests for arithmetic     #
################################


def test_arithmetic_repr() -> None:
    assert repr(arithmetic()) == "arithmetic()"


@pytest.mark.parametrize("size", [(4, 6), (4, 11), (0, 9)])
def test_arithmetic_sample_shape(size: tuple[int, int]) -> None:
    batch = arithmetic().sample(size[0], sizes={"time": size[1]}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_arithmetic_sample_sum() -> None:
    batch = arithmetic().sample(100, sizes={"time": 9}, rng=1)
    tens = torch.tensor([10, 1])
    first = (batch["input"][:, 0:2] - 1) @ tens
    second = (batch["input"][:, 3:5] - 1) @ tens
    total = (batch["target"][:, 6:9] - 1) @ torch.tensor([100, 10, 1])
    assert objects_are_equal(total, first + second)


def test_arithmetic_sample_variable_lengths() -> None:
    batch = arithmetic(min_digits=1).sample(100, sizes={"time": 12}, rng=1)
    assert batch["time_mask"].sum(dim=1).unique().tolist() == [6, 9, 12]


@pytest.mark.parametrize(("min_digits", "length", "required"), [(None, 5, 6), (3, 11, 12)])
def test_arithmetic_sample_too_short(min_digits: int | None, length: int, required: int) -> None:
    with pytest.raises(ValueError, match=rf"at least {required}"):
        arithmetic(min_digits=min_digits).sample(2, sizes={"time": length})


def test_arithmetic_incorrect_value() -> None:
    with pytest.raises(ValueError, match=r"min_digits"):
        arithmetic(min_digits=0)


def test_arithmetic_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"min_digits"):
        arithmetic(min_digits=1.5)


############################################
#     Tests for _infer_addition_tokens     #
############################################


def test_infer_addition_tokens() -> None:
    assert _infer_addition_tokens() == Var("int", (3,), categories=13)
