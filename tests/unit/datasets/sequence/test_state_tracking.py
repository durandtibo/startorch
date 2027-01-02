from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import state_tracking
from startorch.datasets.sequence.state_tracking import (
    _infer_tracking_tokens,
    swap_states,
    tracking_tokens,
)

####################################
#     Tests for tracking_tokens     #
####################################


def tokens(first: list, distance: list, query: int, length: int) -> list:
    return tracking_tokens.apply(
        torch.arange(length).view(1, length),
        torch.tensor(first).expand(1, length, len(first)),
        torch.tensor(distance).expand(1, length, len(distance)),
        torch.full((1, length), query),
        num_objects=3,
        num_swaps=len(first),
    )[0].tolist()


def test_tracking_tokens_apply() -> None:
    # the swaps (0, 1) then (1, 2) move the object 1 to the position 2
    assert tokens([0, 1], [1, 1], query=2, length=6) == [
        [1, 0],
        [2, 0],
        [2, 0],
        [3, 0],
        [3, 1],
        [0, 0],
    ]


def test_tracking_tokens_wraps_the_second_position() -> None:
    assert tokens([2], [1], query=0, length=3) == [[3, 0], [1, 0], [1, 3]]


def test_tracking_tokens_too_short() -> None:
    with pytest.raises(ValueError, match=r"at least 3"):
        tokens([0], [1], query=0, length=2)


###################################
#     Tests for state_tracking     #
###################################


def track(first: list, distance: list, query: int) -> int:
    state = [1, 2, 3, 4]
    for a, d in zip(first, distance, strict=True):
        b = (a + d) % 4
        state[a], state[b] = state[b], state[a]
    return state[query]


def test_state_tracking_target_is_the_object_at_the_query() -> None:
    batch = state_tracking(num_objects=4, num_swaps=3).sample(
        50, sizes={"time": 7}, rng=1, keep="all"
    )
    expected = list(
        map(track, batch["first"].tolist(), batch["distance"].tolist(), batch["query"].tolist())
    )
    assert batch["target"][:, 6].tolist() == expected


def test_state_tracking_blank_targets() -> None:
    batch = state_tracking().sample(5, sizes={"time": 12}, rng=1)
    assert torch.count_nonzero(batch["target"], dim=1).tolist() == [1] * 5


@pytest.mark.parametrize(("name", "value"), [("num_objects", 1), ("num_swaps", 0)])
def test_state_tracking_incorrect_argument(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        state_tracking(**{name: value})


############################################
#     Tests for _infer_tracking_tokens     #
############################################


def test_infer_tracking_tokens() -> None:
    assert _infer_tracking_tokens(num_objects=3) == Var("int", (2,), categories=4)


#################################
#     Tests for swap_states     #
#################################


def test_swap_states_last_state_gives_the_answer() -> None:
    model = state_tracking(scratchpad=True)
    batch = model.sample(32, sizes={"time": 9}, rng=1, keep="all")
    answer = batch["scratchpad"][:, -1].gather(1, batch["query"].unsqueeze(1))
    assert objects_are_equal(answer[:, 0], batch["target"][:, 8])


def test_swap_states_apply() -> None:
    states = swap_states.apply(torch.tensor([[2]]), torch.tensor([[1]]), num_objects=3, num_swaps=1)
    assert states.tolist() == [[[3, 2, 1]]]
