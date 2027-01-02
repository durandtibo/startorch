from __future__ import annotations

from functools import partial

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import function_composition
from startorch.datasets.sequence.composition import (
    _infer_composition_tokens,
    _make_pairs,
    composition_tokens,
)

#######################################
#     Tests for composition_tokens     #
#######################################

# the function 0 swaps the two symbols, the function 1 keeps them
FUNCTIONS = torch.tensor([[[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]])


def make_op() -> partial[torch.Tensor]:
    return partial(
        composition_tokens.apply, pairs=torch.tensor([[0, 1]]), num_symbols=2, num_functions=2
    )


def test_composition_tokens_apply() -> None:
    op = make_op()
    output = op(
        torch.arange(5).view(1, 5),
        torch.zeros(1, 5, dtype=torch.long),
        torch.zeros(1, 5, dtype=torch.long),
        FUNCTIONS.expand(1, 5, 2, 2, 2),
    )
    assert objects_are_equal(output, torch.tensor([[[2, 0], [4, 0], [5, 0], [1, 3], [0, 0]]]))


def test_composition_tokens_too_short() -> None:
    op = make_op()
    zeros = torch.zeros(1, 3, dtype=torch.long)
    with pytest.raises(ValueError, match=r"at least 4"):
        op(zeros, zeros, zeros, FUNCTIONS.expand(1, 3, 2, 2, 2))


#########################################
#     Tests for function_composition     #
#########################################


def drawn_pairs(split: str) -> set[tuple[int, int]]:
    dataset = function_composition(num_symbols=4, num_functions=3, split=split)
    tokens = dataset.sample(500, sizes={"time": 4}, rng=1)["input"]
    # the tokens of the functions start after the 2 special tokens and the 4 symbols
    return {(first - 6, second - 6) for first, second in tokens[:, 1:3].tolist()}


def test_function_composition_train_pairs() -> None:
    assert drawn_pairs("train") == {(0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 2)}


def test_function_composition_test_pairs() -> None:
    assert drawn_pairs("test") == {(0, 0), (1, 2), (2, 1)}


def test_function_composition_target() -> None:
    dataset = function_composition(num_symbols=5, num_functions=4, split="test")
    batch = dataset.sample(20, sizes={"time": 6}, rng=1, keep="all")
    functions = batch["functions"].argmax(dim=-1)
    symbol = batch["input"][:, 0] - 2
    first = batch["input"][:, 1] - 7
    second = batch["input"][:, 2] - 7
    assert objects_are_equal(batch["target"][:, 3], functions[second, functions[first, symbol]] + 2)


def test_function_composition_blank_targets() -> None:
    batch = function_composition().sample(5, sizes={"time": 8}, rng=1)
    assert torch.count_nonzero(batch["target"], dim=1).tolist() == [1] * 5


def test_function_composition_splits_share_the_functions() -> None:
    train = function_composition()
    test = function_composition(split="test")
    assert objects_are_equal(
        train.sample(1, sizes={"time": 4}, rng=1, keep="all")["functions"],
        test.sample(1, sizes={"time": 4}, rng=1, keep="all")["functions"],
    )


def test_function_composition_no_example() -> None:
    batch = function_composition().sample(0, sizes={"time": 4}, rng=1)
    assert batch["input"].shape == (0, 4)


def test_function_composition_too_short() -> None:
    with pytest.raises(ValueError, match=r"at least 4"):
        function_composition().sample(2, sizes={"time": 3}, rng=1)


@pytest.mark.parametrize(("split", "num_pairs"), [("train", 12), ("test", 4)])
def test_make_pairs_number(split: str, num_pairs: int) -> None:
    assert len(_make_pairs(4, 1, split)) == num_pairs


def test_make_pairs_two_held_out() -> None:
    assert len(_make_pairs(4, 2, "test")) == 8


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_symbols", 1),
        ("num_functions", 1),
        ("num_held_out", 0),
        ("num_held_out", 6),
        ("split", "validation"),
    ],
)
def test_function_composition_incorrect_value(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        function_composition(**{name: value})


@pytest.mark.parametrize("name", ["num_symbols", "num_functions", "num_held_out"])
def test_function_composition_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        function_composition(**{name: 2.5})


###############################################
#     Tests for _infer_composition_tokens     #
###############################################


def test_infer_composition_tokens() -> None:
    assert _infer_composition_tokens(num_symbols=2, num_functions=3) == Var(
        "int", (2,), categories=7
    )


#######################################
#     Tests for composition_steps     #
#######################################


def test_composition_steps_give_the_answer() -> None:
    model = function_composition(scratchpad=True)
    batch = model.sample(32, sizes={"time": 4}, rng=1, keep="all")
    functions = batch["functions"].argmax(dim=-1)
    # the second function, read from the input, applied to the intermediate symbol
    second = batch["input"][:, 2] - 2 - 8
    answer = functions[second, batch["scratchpad"] - 2] + 2
    assert objects_are_equal(answer, batch["target"][:, 3])
