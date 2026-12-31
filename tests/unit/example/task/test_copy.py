from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.task import Copy, Reverse, SortTask
from startorch.example.task.copy import _make_copy_task

#####################################
#     Tests for _make_copy_task     #
#####################################


def test_make_copy_task() -> None:
    symbols = torch.tensor([[5, 6], [7, 8]])
    assert objects_are_equal(
        _make_copy_task(symbols, torch.tensor([2, 1]), 6),
        {
            "input": torch.tensor([[5, 6, 1, 0, 0, 0], [7, 1, 0, 0, 0, 0]]),
            "target": torch.tensor([[0, 0, 0, 5, 6, 0], [0, 0, 7, 0, 0, 0]]),
        },
    )


def test_make_copy_task_answer() -> None:
    data = _make_copy_task(torch.tensor([[5, 6]]), torch.tensor([2]), 5, torch.tensor([[8, 9]]))
    assert objects_are_equal(data["target"], torch.tensor([[0, 0, 0, 8, 9]]))


##########################
#     Tests for Copy     #
##########################


def test_copy_repr() -> None:
    assert repr(Copy()) == "Copy(num_symbols=8, min_length=None)"


@pytest.mark.parametrize("size", [(4, 3), (4, 8), (0, 5)])
def test_copy_generate_shape(size: tuple[int, int]) -> None:
    batch = Copy().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_copy_generate_target_repeats_input() -> None:
    batch = Copy().generate((4, 11), rng=make_torch_generator(1))
    assert objects_are_equal(batch["target"][:, 6:], batch["input"][:, :5])


def test_copy_generate_symbols() -> None:
    batch = Copy(num_symbols=3).generate((100, 11), rng=make_torch_generator(1))
    assert batch["input"][:, :5].unique().tolist() == [2, 3, 4]


def test_copy_generate_variable_lengths() -> None:
    batch = Copy(min_length=2).generate((100, 11), rng=make_torch_generator(1))
    assert batch["mask"].sum(dim=1).unique().tolist() == [5, 7, 9, 11]


def test_copy_generate_delimiter_in_the_middle_of_the_mask() -> None:
    batch = Copy(min_length=1).generate((100, 9), rng=make_torch_generator(1))
    delimiter = (batch["input"] == 1).long().argmax(dim=1)
    assert objects_are_equal(2 * delimiter + 1, batch["mask"].sum(dim=1))


def test_copy_generate_padding_is_blank() -> None:
    batch = Copy(min_length=1).generate((100, 9), rng=make_torch_generator(1))
    assert not batch["input"][~batch["mask"]].any()


def test_copy_generate_same_rng() -> None:
    generator = Copy(min_length=1)
    assert objects_are_equal(
        generator.generate((4, 9), rng=make_torch_generator(1)),
        generator.generate((4, 9), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize(("min_length", "seq_len", "required"), [(None, 2, 3), (4, 8, 9)])
def test_copy_generate_too_short(min_length: int | None, seq_len: int, required: int) -> None:
    with pytest.raises(ValueError, match=rf"at least {required}"):
        Copy(min_length=min_length).generate((2, seq_len))


@pytest.mark.parametrize(("size", "match"), [((4,), "at least 2"), ((2, 5, 1), "at most 2")])
def test_copy_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Copy().generate(size)


@pytest.mark.parametrize("name", ["num_symbols", "min_length"])
def test_copy_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Copy(**{name: 0})


@pytest.mark.parametrize("name", ["num_symbols", "min_length"])
def test_copy_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Copy(**{name: 1.5})


#############################
#     Tests for Reverse     #
#############################


def test_reverse_repr() -> None:
    assert repr(Reverse()) == "Reverse(num_symbols=8, min_length=None)"


def test_reverse_generate_target() -> None:
    batch = Reverse().generate((4, 11), rng=make_torch_generator(1))
    assert objects_are_equal(batch["target"][:, 6:], batch["input"][:, :5].flip(1))


def test_reverse_generate_variable_lengths() -> None:
    batch = Reverse(min_length=1).generate((100, 9), rng=make_torch_generator(1))
    assert objects_are_equal(batch["target"].sum(dim=1), batch["input"].sum(dim=1) - 1)


def test_reverse_make_answer() -> None:
    answer = Reverse()._make_answer(torch.tensor([[2, 3, 4], [5, 6, 7]]), torch.tensor([3, 2]))
    assert objects_are_equal(answer[0], torch.tensor([4, 3, 2]))


##############################
#     Tests for SortTask     #
##############################


def test_sort_task_repr() -> None:
    assert repr(SortTask()) == "SortTask(num_symbols=8, min_length=None)"


def test_sort_task_generate_target() -> None:
    batch = SortTask().generate((4, 11), rng=make_torch_generator(1))
    assert objects_are_equal(batch["target"][:, 6:], batch["input"][:, :5].sort(dim=1).values)


def test_sort_task_make_answer_ignores_unused_symbols() -> None:
    answer = SortTask()._make_answer(torch.tensor([[5, 3, 2]]), torch.tensor([2]))
    assert objects_are_equal(answer[:, :2], torch.tensor([[3, 5]]))


def test_copy_keys() -> None:
    assert Copy().keys == (ct.INPUT, ct.TARGET)


def test_copy_keys_variable_length() -> None:
    assert Copy(min_length=1).keys == (ct.INPUT, ct.TARGET, ct.MASK)
