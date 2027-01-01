from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.sequence import Palindromes
from startorch.datasets.sequence.palindrome import PalindromeTokens

######################################
#     Tests for PalindromeTokens     #
######################################


def test_palindrome_tokens_palindrome() -> None:
    output = PalindromeTokens(num_symbols=3, prob=1.0).apply(
        torch.tensor([[0, 2, 1]]), torch.zeros(1, 3, 3)
    )
    assert objects_are_equal(output, torch.tensor([[[1, 0], [3, 0], [1, 2]]]))


def test_palindrome_tokens_not_palindrome() -> None:
    output = PalindromeTokens(num_symbols=3, prob=0.0).apply(
        torch.tensor([[0, 2, 1]]), torch.zeros(1, 3, 3)
    )
    # the first symbol is changed from 0 to 1
    assert objects_are_equal(output, torch.tensor([[[2, 0], [3, 0], [1, 1]]]))


#################################
#     Tests for Palindromes     #
#################################


@pytest.mark.parametrize("length", [2, 5, 6])
def test_palindromes_label_matches_the_string(length: int) -> None:
    batch = Palindromes().sample(200, sizes={"time": length}, rng=1)
    symmetric = (batch["input"] == batch["input"].flip(1)).all(dim=1)
    assert objects_are_equal(batch["target"][:, -1], symmetric.long() + 1)


def test_palindromes_symbols() -> None:
    tokens = Palindromes(num_symbols=3).sample(200, sizes={"time": 6}, rng=1)["input"]
    assert tokens.unique().tolist() == [1, 2, 3]


def test_palindromes_fraction() -> None:
    batch = Palindromes(prob=0.25).sample(4000, sizes={"time": 4}, rng=1)
    assert (batch["target"][:, -1] == 2).float().mean().item() == pytest.approx(0.25, abs=0.02)


def test_palindromes_length_too_short() -> None:
    with pytest.raises(ValueError, match=r"`length` has to be at least 2"):
        Palindromes().sample(1, sizes={"time": 1})


@pytest.mark.parametrize(("name", "value"), [("num_symbols", 1), ("prob", 1.5)])
def test_palindromes_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Palindromes(**{name: value})
