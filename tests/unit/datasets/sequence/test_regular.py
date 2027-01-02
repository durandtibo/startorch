from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import regular_grammar
from startorch.datasets.sequence.regular import _infer_automaton_tokens

####################################
#     Tests for regular_grammar     #
####################################

PARITY = [[0, 1], [1, 0]]


def test_regular_grammar_parity() -> None:
    batch = regular_grammar(PARITY, accepting=[0]).sample(20, sizes={"time": 12}, rng=1)
    ones = (batch["input"] == 2).long().cumsum(dim=1)
    assert objects_are_equal(batch["target"], (ones % 2 == 0).long() + 1)


def test_regular_grammar_symbols() -> None:
    batch = regular_grammar([[0, 0, 0]], accepting=[0]).sample(100, sizes={"time": 5}, rng=1)
    assert batch["input"].unique().tolist() == [1, 2, 3]


def test_regular_grammar_no_accepting_state() -> None:
    batch = regular_grammar(PARITY, accepting=[]).sample(3, sizes={"time": 4}, rng=1)
    assert batch["target"].unique().tolist() == [1]


def test_regular_grammar_empty() -> None:
    assert regular_grammar(PARITY, accepting=[0]).sample(0, sizes={"time": 4})["input"].shape == (
        0,
        4,
    )


def test_regular_grammar_incorrect_dtype() -> None:
    with pytest.raises(TypeError, match=r"`transitions` has to contain integers"):
        regular_grammar([[0.5]], accepting=[0])


@pytest.mark.parametrize("transitions", [[[1]], [[-1]]])
def test_regular_grammar_incorrect_state(transitions: list) -> None:
    with pytest.raises(ValueError, match=r"`transitions` has to contain states"):
        regular_grammar(transitions, accepting=[0])


@pytest.mark.parametrize("accepting", [[2], [-1], [0.5]])
def test_regular_grammar_incorrect_accepting(accepting: list) -> None:
    with pytest.raises(ValueError, match=r"`accepting` has to contain states"):
        regular_grammar(PARITY, accepting=accepting)


def test_regular_grammar_accepting_not_iterable() -> None:
    with pytest.raises(TypeError, match=r"accepting must be an instance of .*Iterable"):
        regular_grammar([[0, 1], [1, 0]], accepting=0)


#############################################
#     Tests for _infer_automaton_tokens     #
#############################################


def test_infer_automaton_tokens() -> None:
    assert _infer_automaton_tokens(transitions=torch.zeros(2, 3)) == Var("int", (2,), categories=4)
