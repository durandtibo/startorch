from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import induction_heads
from startorch.datasets.sequence.induction import _infer_induction_tokens, induction_tokens

#####################################
#     Tests for induction_tokens     #
#####################################


def test_induction_tokens_apply() -> None:
    keys = torch.tensor([[[0.2, 0.9, 0.1]]]).expand(1, 4, 3)
    assert objects_are_equal(
        induction_tokens.apply(torch.arange(4).view(1, 4), keys, num_symbols=3, period=2),
        torch.tensor([[[3, 0], [1, 0], [3, 1], [1, 3]]]),
    )


####################################
#     Tests for induction_heads     #
####################################


def test_induction_heads_repeats_the_block() -> None:
    tokens = induction_heads(period=4).sample(5, sizes={"time": 12}, rng=1)["input"]
    assert objects_are_equal(tokens[:, 4:], tokens[:, :-4])


def test_induction_heads_distinct_symbols() -> None:
    tokens = induction_heads(num_symbols=5, period=5).sample(20, sizes={"time": 5}, rng=1)["input"]
    assert objects_are_equal(tokens.sort(dim=1).values, torch.arange(1, 6).expand(20, 5))


def test_induction_heads_target_is_the_next_symbol() -> None:
    batch = induction_heads(period=3).sample(5, sizes={"time": 10}, rng=1)
    assert objects_are_equal(batch["target"][:, 3:-1], batch["input"][:, 4:])


def test_induction_heads_target_is_blank_in_the_first_block() -> None:
    batch = induction_heads(period=3).sample(5, sizes={"time": 10}, rng=1)
    assert objects_are_equal(batch["target"][:, :3], torch.zeros(5, 3, dtype=torch.long))


def test_induction_heads_length_shorter_than_period() -> None:
    assert induction_heads(period=8).sample(2, sizes={"time": 3}, rng=1)["input"].shape == (2, 3)


@pytest.mark.parametrize(("name", "value"), [("period", 0), ("num_symbols", 4)])
def test_induction_heads_incorrect_argument(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        induction_heads(**{name: value})


def test_induction_heads_length_0() -> None:
    assert objects_are_equal(
        induction_heads().sample(2, sizes={"time": 0}, rng=1),
        {
            "input": torch.zeros(2, 0, dtype=torch.long),
            "target": torch.zeros(2, 0, dtype=torch.long),
        },
    )


#############################################
#     Tests for _infer_induction_tokens     #
#############################################


def test_infer_induction_tokens() -> None:
    assert _infer_induction_tokens(num_symbols=2) == Var("int", (2,), categories=3)
