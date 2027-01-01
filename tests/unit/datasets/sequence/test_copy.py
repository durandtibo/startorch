from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.sequence import Copy, Reverse, SortTask
from startorch.datasets.sequence.copy import CopyTokens

################################
#     Tests for CopyTokens     #
################################


def test_copy_tokens_apply() -> None:
    op = CopyTokens(num_symbols=8, min_length=1, answer="copy")
    symbols = torch.tensor([[5, 6, 9, 9, 9, 9], [7, 8, 9, 9, 9, 9]])
    fraction = torch.tensor([[0.9] * 6, [0.0] * 6])
    output = op.apply(symbols, fraction)
    assert objects_are_equal(
        output.unbind(dim=-1),
        (
            torch.tensor([[5, 6, 1, 0, 0, 0], [7, 1, 0, 0, 0, 0]]),
            torch.tensor([[0, 0, 0, 5, 6, 0], [0, 0, 7, 0, 0, 0]]),
            torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]]),
        ),
    )


@pytest.mark.parametrize(
    ("answer", "expected"), [("copy", [5, 3, 4]), ("reverse", [4, 3, 5]), ("sort", [3, 4, 5])]
)
def test_copy_tokens_make_answer(answer: str, expected: list[int]) -> None:
    op = CopyTokens(num_symbols=8, min_length=None, answer=answer)
    result = op._make_answer(torch.tensor([[5, 3, 4]]), torch.tensor([[3]]))
    assert objects_are_equal(result, torch.tensor([expected]))


def test_copy_tokens_make_answer_sort_ignores_unused_symbols() -> None:
    op = CopyTokens(num_symbols=8, min_length=None, answer="sort")
    result = op._make_answer(torch.tensor([[5, 3, 2]]), torch.tensor([[2]]))
    assert objects_are_equal(result[:, :2], torch.tensor([[3, 5]]))


##########################
#     Tests for Copy     #
##########################


def test_copy_repr() -> None:
    assert repr(Copy()) == "Copy(num_symbols=8, min_length=None)"


@pytest.mark.parametrize("size", [(4, 3), (4, 8), (0, 5)])
def test_copy_sample_shape(size: tuple[int, int]) -> None:
    batch = Copy().sample(size[0], sizes={"time": size[1]}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_copy_schema_categories() -> None:
    assert Copy(num_symbols=3).schema["target"].categories == 5


def test_copy_sample_target_repeats_input() -> None:
    batch = Copy().sample(4, sizes={"time": 11}, rng=1)
    assert objects_are_equal(batch["target"][:, 6:], batch["input"][:, :5])


def test_copy_sample_symbols() -> None:
    batch = Copy(num_symbols=3).sample(100, sizes={"time": 11}, rng=1)
    assert batch["input"][:, :5].unique().tolist() == [2, 3, 4]


def test_copy_sample_variable_lengths() -> None:
    batch = Copy(min_length=2).sample(100, sizes={"time": 11}, rng=1)
    assert batch["time_mask"].sum(dim=1).unique().tolist() == [5, 7, 9, 11]


def test_copy_sample_delimiter_in_the_middle_of_the_mask() -> None:
    batch = Copy(min_length=1).sample(100, sizes={"time": 9}, rng=1)
    delimiter = (batch["input"] == 1).long().argmax(dim=1)
    assert objects_are_equal(2 * delimiter + 1, batch["time_mask"].sum(dim=1))


def test_copy_sample_padding_is_blank() -> None:
    batch = Copy(min_length=1).sample(100, sizes={"time": 9}, rng=1)
    assert not batch["input"][~batch["time_mask"]].any()


def test_copy_sample_same_rng() -> None:
    dataset = Copy(min_length=1)
    assert objects_are_equal(
        dataset.sample(4, sizes={"time": 9}, rng=1), dataset.sample(4, sizes={"time": 9}, rng=1)
    )


@pytest.mark.parametrize(("min_length", "length", "required"), [(None, 2, 3), (4, 8, 9)])
def test_copy_sample_too_short(min_length: int | None, length: int, required: int) -> None:
    with pytest.raises(ValueError, match=rf"at least {required}"):
        Copy(min_length=min_length).sample(2, sizes={"time": length})


@pytest.mark.parametrize("name", ["num_symbols", "min_length"])
def test_copy_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Copy(**{name: 0})


@pytest.mark.parametrize("name", ["num_symbols", "min_length"])
def test_copy_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Copy(**{name: 1.5})


def test_copy_config_round_trip() -> None:
    dataset = Copy(min_length=2)
    resolved = Copy.resolve(dataset.to_config())
    assert objects_are_equal(
        resolved.sample(3, sizes={"time": 9}, rng=1), dataset.sample(3, sizes={"time": 9}, rng=1)
    )


#########################################
#     Tests for Reverse and SortTask    #
#########################################


def test_reverse_repr() -> None:
    assert repr(Reverse()) == "Reverse(num_symbols=8, min_length=None)"


def test_reverse_sample_target() -> None:
    batch = Reverse().sample(4, sizes={"time": 11}, rng=1)
    assert objects_are_equal(batch["target"][:, 6:], batch["input"][:, :5].flip(1))


def test_sort_task_repr() -> None:
    assert repr(SortTask()) == "SortTask(num_symbols=8, min_length=None)"


def test_sort_task_sample_target() -> None:
    batch = SortTask().sample(4, sizes={"time": 11}, rng=1)
    assert objects_are_equal(batch["target"][:, 6:], batch["input"][:, :5].sort(dim=1).values)
