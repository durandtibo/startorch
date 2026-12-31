from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.task import Arithmetic
from startorch.example.task.arithmetic import _make_addition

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
        {
            "input": torch.tensor(
                [[10, 6, 11, 2, 8, 12, 0, 0, 0, 0], [4, 11, 5, 12, 0, 0, 0, 0, 0, 0]]
            ),
            "target": torch.tensor(
                [[0, 0, 0, 0, 0, 0, 2, 2, 3, 0], [0, 0, 0, 0, 1, 8, 0, 0, 0, 0]]
            ),
        },
    )


################################
#     Tests for Arithmetic     #
################################


def test_arithmetic_repr() -> None:
    assert repr(Arithmetic()) == "Arithmetic(min_digits=None)"


@pytest.mark.parametrize("size", [(4, 6), (4, 11), (0, 9)])
def test_arithmetic_generate_shape(size: tuple[int, int]) -> None:
    batch = Arithmetic().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_arithmetic_generate_sum() -> None:
    batch = Arithmetic().generate((100, 9), rng=make_torch_generator(1))
    tens = torch.tensor([10, 1])
    first = (batch["input"][:, 0:2] - 1) @ tens
    second = (batch["input"][:, 3:5] - 1) @ tens
    total = (batch["target"][:, 6:9] - 1) @ torch.tensor([100, 10, 1])
    assert objects_are_equal(total, first + second)


def test_arithmetic_generate_variable_lengths() -> None:
    batch = Arithmetic(min_digits=1).generate((100, 12), rng=make_torch_generator(1))
    assert batch["mask"].sum(dim=1).unique().tolist() == [6, 9, 12]


@pytest.mark.parametrize(("min_digits", "seq_len", "required"), [(None, 5, 6), (3, 11, 12)])
def test_arithmetic_generate_too_short(min_digits: int | None, seq_len: int, required: int) -> None:
    with pytest.raises(ValueError, match=rf"at least {required}"):
        Arithmetic(min_digits=min_digits).generate((2, seq_len))


@pytest.mark.parametrize(("size", "match"), [((8,), "at least 2"), ((2, 9, 1), "at most 2")])
def test_arithmetic_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Arithmetic().generate(size)


def test_arithmetic_incorrect_value() -> None:
    with pytest.raises(ValueError, match=r"min_digits"):
        Arithmetic(min_digits=0)


def test_arithmetic_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"min_digits"):
        Arithmetic(min_digits=1.5)


def test_arithmetic_keys() -> None:
    assert Arithmetic().keys == (ct.INPUT, ct.TARGET)


def test_arithmetic_keys_variable_length() -> None:
    assert Arithmetic(min_digits=1).keys == (ct.INPUT, ct.TARGET, ct.MASK)
