from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import multi_hop_recall
from startorch.datasets.sequence.multi_hop import _infer_hop_tokens, hop_steps, hop_tokens

###############################
#     Tests for hop_tokens     #
###############################


def test_hop_tokens_apply() -> None:
    keys = torch.tensor([[[0.1, 0.2, 0.3]]]).expand(1, 5, 3)
    order = torch.tensor([[[0.1, 0.9]]]).expand(1, 5, 2)
    output = hop_tokens.apply(
        torch.arange(5).view(1, 5),
        keys,
        order,
        torch.ones(1, 5, dtype=torch.long),
        num_pairs=2,
        num_keys=3,
        num_hops=1,
    )
    assert objects_are_equal(output, torch.tensor([[[1, 0], [2, 0], [2, 0], [3, 0], [2, 3]]]))


####################################
#     Tests for multi_hop_recall     #
####################################


def answer(tokens: list[int], num_pairs: int, num_hops: int) -> int:
    links = dict(zip(tokens[0 : 2 * num_pairs : 2], tokens[1 : 2 * num_pairs : 2], strict=True))
    key = tokens[2 * num_pairs]
    for _ in range(num_hops):
        key = links[key]
    return key


@pytest.mark.parametrize("num_hops", [1, 2, 5])
def test_multi_hop_recall_follows_the_links(num_hops: int) -> None:
    batch = multi_hop_recall(num_pairs=5, num_hops=num_hops).sample(50, sizes={"time": 13}, rng=1)
    expected = [answer(row, 5, num_hops) for row in batch["input"].tolist()]
    assert batch["target"][:, 10].tolist() == expected


def test_multi_hop_recall_target_is_blank_elsewhere() -> None:
    target = multi_hop_recall().sample(10, sizes={"time": 12}, rng=1)["target"]
    assert int((target != 0).sum()) == 10


def test_multi_hop_recall_length_too_short() -> None:
    with pytest.raises(ValueError, match=r"`length` has to be at least 9"):
        multi_hop_recall().sample(1, sizes={"time": 8})


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"num_pairs": 0}, "num_pairs"),
        ({"num_hops": 0}, "num_hops"),
        ({"num_pairs": 2, "num_hops": 3}, "num_pairs"),
        ({"num_keys": 4}, "num_keys"),
    ],
)
def test_multi_hop_recall_incorrect_argument(kwargs: dict, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        multi_hop_recall(**kwargs)


#######################################
#     Tests for _infer_hop_tokens     #
#######################################


def test_infer_hop_tokens() -> None:
    assert _infer_hop_tokens(num_keys=3) == Var("int", (2,), categories=4)


###############################
#     Tests for hop_steps     #
###############################


def test_hop_steps_last_key_is_the_answer() -> None:
    batch = multi_hop_recall(num_pairs=4, num_hops=3, scratchpad=True).sample(
        32, sizes={"time": 9}, rng=1
    )
    assert objects_are_equal(batch["scratchpad"][:, -1], batch["target"][:, 8])


def test_hop_steps_apply() -> None:
    assert hop_steps.apply(
        torch.tensor([[0.3, 0.1, 0.2]]), torch.tensor([0]), num_hops=1
    ).tolist() == [[3]]
