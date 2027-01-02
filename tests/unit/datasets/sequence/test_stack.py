from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import stack_operations
from startorch.datasets.sequence.stack import _infer_stack_tokens, stack_depths, stack_tokens

#################################
#     Tests for stack_tokens     #
#################################


def test_stack_tokens_apply() -> None:
    output = stack_tokens.apply(
        torch.tensor([[1, 0, 0, 0, 0]]),
        torch.tensor([[0.0, 0.0, 0.9, 0.9, 0.9]]),
        num_symbols=2,
        push_prob=0.5,
    )
    assert objects_are_equal(output, torch.tensor([[[2, 2], [1, 1], [3, 2], [3, 0], [3, 0]]]))


#####################################
#     Tests for stack_operations     #
#####################################


def expected_target(tokens: list[int], pop: int) -> list[int]:
    stack, target = [], []
    for token in tokens:
        if token != pop:
            stack.append(token)
        elif stack:
            stack.pop()
        target.append(stack[-1] if stack else 0)
    return target


def test_stack_operations_target_is_the_top() -> None:
    batch = stack_operations(num_symbols=4).sample(20, sizes={"time": 30}, rng=1)
    assert batch["target"].tolist() == [expected_target(row, 5) for row in batch["input"].tolist()]


def test_stack_operations_only_pushes() -> None:
    batch = stack_operations(push_prob=1.0).sample(3, sizes={"time": 5}, rng=1)
    assert objects_are_equal(batch["target"], batch["input"])


def test_stack_operations_only_pops() -> None:
    batch = stack_operations(push_prob=0.0).sample(3, sizes={"time": 5}, rng=1)
    assert objects_are_equal(batch["target"], torch.zeros(3, 5, dtype=torch.long))


@pytest.mark.parametrize(("name", "value"), [("num_symbols", 0), ("push_prob", -0.5)])
def test_stack_operations_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        stack_operations(**{name: value})


#########################################
#     Tests for _infer_stack_tokens     #
#########################################


def test_infer_stack_tokens() -> None:
    assert _infer_stack_tokens(num_symbols=2) == Var("int", (2,), categories=4)


##################################
#     Tests for stack_depths     #
##################################


def test_stack_depths_empty_stack_has_blank_target() -> None:
    batch = stack_operations(scratchpad=True).sample(16, sizes={"time": 20}, rng=1)
    assert objects_are_equal(batch["scratchpad"] == 0, batch["target"] == 0)


def test_stack_depths_apply() -> None:
    assert stack_depths.apply(torch.tensor([[0.9, 0.0]]), push_prob=0.5).tolist() == [[0, 1]]
