from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import FunctionComposition
from startorch.datasets.sequence.composition import CompositionTokens

#######################################
#     Tests for CompositionTokens     #
#######################################

# the function 0 swaps the two symbols, the function 1 keeps them
FUNCTIONS = torch.tensor([[1, 0], [0, 1]])


def test_composition_tokens_apply() -> None:
    op = CompositionTokens(FUNCTIONS, torch.tensor([[0, 1]]))
    output = op.apply(
        torch.arange(5).view(1, 5),
        torch.zeros(1, 5, dtype=torch.long),
        torch.zeros(1, 5, dtype=torch.long),
    )
    assert objects_are_equal(output, torch.tensor([[[2, 0], [4, 0], [5, 0], [1, 3], [0, 0]]]))


def test_composition_tokens_too_short() -> None:
    op = CompositionTokens(FUNCTIONS, torch.tensor([[0, 1]]))
    zeros = torch.zeros(1, 3, dtype=torch.long)
    with pytest.raises(ValueError, match=r"at least 4"):
        op.apply(zeros, zeros, zeros)


def test_composition_tokens_infer() -> None:
    op = CompositionTokens(FUNCTIONS, torch.tensor([[0, 1]]))
    assert op.infer(*[Var("int")] * 3) == Var("int", (2,), categories=6)


#########################################
#     Tests for FunctionComposition     #
#########################################


def drawn_pairs(split: str) -> set[tuple[int, int]]:
    dataset = FunctionComposition(num_symbols=4, num_functions=3, split=split, seed=1)
    tokens = dataset.sample(500, sizes={"time": 4}, rng=1)["input"]
    # the tokens of the functions start after the 2 special tokens and the 4 symbols
    return {(first - 6, second - 6) for first, second in tokens[:, 1:3].tolist()}


def test_function_composition_train_pairs() -> None:
    assert drawn_pairs("train") == {(0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 2)}


def test_function_composition_test_pairs() -> None:
    assert drawn_pairs("test") == {(0, 0), (1, 2), (2, 1)}


def test_function_composition_target() -> None:
    dataset = FunctionComposition(num_symbols=5, num_functions=4, split="test", seed=2)
    functions = dataset._make_functions()
    batch = dataset.sample(20, sizes={"time": 6}, rng=1)
    symbol = batch["input"][:, 0] - 2
    first = batch["input"][:, 1] - 7
    second = batch["input"][:, 2] - 7
    assert objects_are_equal(batch["target"][:, 3], functions[second, functions[first, symbol]] + 2)


def test_function_composition_blank_targets() -> None:
    batch = FunctionComposition(seed=1).sample(5, sizes={"time": 8}, rng=1)
    assert torch.count_nonzero(batch["target"], dim=1).tolist() == [1] * 5


def test_function_composition_splits_share_the_functions() -> None:
    train = FunctionComposition(seed=3)
    test = FunctionComposition(split="test", seed=3)
    assert objects_are_equal(train._make_functions(), test._make_functions())


def test_function_composition_no_example() -> None:
    batch = FunctionComposition(seed=1).sample(0, sizes={"time": 4}, rng=1)
    assert batch["input"].shape == (0, 4)


def test_function_composition_too_short() -> None:
    with pytest.raises(ValueError, match=r"at least 4"):
        FunctionComposition(seed=1).sample(2, sizes={"time": 3}, rng=1)


def test_make_functions_are_permutations() -> None:
    functions = FunctionComposition(num_symbols=4, num_functions=3, seed=1)._make_functions()
    assert objects_are_equal(functions.sort(dim=1).values, torch.arange(4).expand(3, 4))


@pytest.mark.parametrize(("split", "num_pairs"), [("train", 12), ("test", 4)])
def test_make_pairs_number(split: str, num_pairs: int) -> None:
    dataset = FunctionComposition(num_functions=4, split=split, seed=1)
    assert len(dataset._make_pairs()) == num_pairs


def test_make_pairs_two_held_out() -> None:
    dataset = FunctionComposition(num_functions=4, num_held_out=2, split="test", seed=1)
    assert len(dataset._make_pairs()) == 8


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
        FunctionComposition(**{name: value}, seed=1)


@pytest.mark.parametrize("name", ["num_symbols", "num_functions", "num_held_out", "seed"])
def test_function_composition_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        FunctionComposition(**{"seed": 1, name: 2.5})
