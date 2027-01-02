from __future__ import annotations

from functools import partial

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import context_free_grammar
from startorch.datasets.sequence.grammar import _infer_grammar_tokens, grammar_tokens

###################################
#     Tests for grammar_tokens     #
###################################


def test_grammar_tokens_apply() -> None:
    # S -> a b
    op = partial(
        grammar_tokens.apply,
        rules=torch.tensor([[1, 2]]),
        probabilities=torch.ones(1, 1),
        num_terminals=2,
    )
    assert objects_are_equal(
        op(torch.zeros(1, 3, 4)), torch.tensor([[[1, 2, 1], [2, 0, 1], [0, 0, 0]]])
    )


########################################
#     Tests for context_free_grammar     #
########################################


def strings(batch: dict[str, torch.Tensor], symbols: str) -> list[str]:
    return [
        "".join(symbols[token - 1] for token in row if token) for row in batch["input"].tolist()
    ]


def is_expression(text: str) -> bool:
    depth = 0
    expect_value = True
    for character in text:
        if expect_value and character == "(":
            depth += 1
        elif expect_value and character == "x":
            expect_value = False
        elif not expect_value and character == "+":
            expect_value = True
        elif not expect_value and character == ")" and depth:
            depth -= 1
        else:
            return False
    return not expect_value and depth == 0


def test_context_free_grammar_default_strings_are_expressions() -> None:
    batch = context_free_grammar().sample(100, sizes={"time": 200}, rng=1)
    # the order of the first occurrence of the terminals in the rules
    assert all(is_expression(text) for text in strings(batch, "+()x"))


def test_context_free_grammar_balanced_strings() -> None:
    grammar = context_free_grammar([("S", ["a", "S", "b"], 1.0), ("S", ["a", "b"], 1.0)])
    batch = grammar.sample(50, sizes={"time": 100}, rng=1)
    assert all(
        text == "a" * (len(text) // 2) + "b" * (len(text) // 2) for text in strings(batch, "ab")
    )


def test_context_free_grammar_weights() -> None:
    grammar = context_free_grammar([("S", ["a"], 3.0), ("S", ["b"], 1.0)])
    batch = grammar.sample(4000, sizes={"time": 1}, rng=1)
    assert (batch["input"] == 1).float().mean().item() == pytest.approx(0.75, abs=0.02)


def test_context_free_grammar_target_is_the_next_token() -> None:
    batch = context_free_grammar().sample(20, sizes={"time": 10}, rng=1)
    assert objects_are_equal(batch["target"][:, :-1], batch["input"][:, 1:])


def test_context_free_grammar_mask() -> None:
    batch = context_free_grammar().sample(20, sizes={"time": 10}, rng=1)
    assert objects_are_equal(batch["time_mask"], batch["input"] > 0)


def test_context_free_grammar_cut_at_length() -> None:
    batch = context_free_grammar([("S", ["a", "S"], 1.0)]).sample(2, sizes={"time": 5}, rng=1)
    assert objects_are_equal(batch["input"], torch.ones(2, 5, dtype=torch.long))


def test_context_free_grammar_cut_when_the_stack_is_full() -> None:
    # each derivation adds a symbol that remains to derive, and gives no token
    batch = context_free_grammar([("S", ["S", "a"], 1.0)]).sample(2, sizes={"time": 3}, rng=1)
    assert objects_are_equal(batch["input"], torch.zeros(2, 3, dtype=torch.long))


def test_context_free_grammar_cut_when_the_derivation_is_too_long() -> None:
    batch = context_free_grammar([("S", ["S"], 1.0)]).sample(2, sizes={"time": 3}, rng=1)
    assert objects_are_equal(batch["input"], torch.zeros(2, 3, dtype=torch.long))


def test_context_free_grammar_empty() -> None:
    assert context_free_grammar().sample(0, sizes={"time": 4})["input"].shape == (0, 4)


@pytest.mark.parametrize(
    ("rules", "message"),
    [
        ([], r"at least one rule"),
        ([("S", ["a"])], r"A rule has to be"),
        ([("S", [], 1.0)], r"non-empty list"),
        ([("S", "a", 1.0)], r"non-empty list"),
        ([("S", ["a"], 0.0)], r"weight"),
    ],
)
def test_context_free_grammar_incorrect_rules(rules: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        context_free_grammar(rules)


def test_context_free_grammar_incorrect_symbol() -> None:
    with pytest.raises(TypeError, match=r"symbols of a rule have to be strings"):
        context_free_grammar([("S", [1], 1.0)])


def test_context_free_grammar_rules_not_iterable() -> None:
    with pytest.raises(TypeError, match=r"rules must be an instance of .*Iterable"):
        context_free_grammar(1.0)


def test_context_free_grammar_rule_not_a_tuple() -> None:
    with pytest.raises(TypeError, match=r"rule must be an instance of"):
        context_free_grammar([1.0])


###########################################
#     Tests for _infer_grammar_tokens     #
###########################################


def test_infer_grammar_tokens() -> None:
    assert _infer_grammar_tokens(num_terminals=4) == Var("int", (3,), categories=5)
