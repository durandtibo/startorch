from __future__ import annotations

from functools import partial

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import key_value_recall
from startorch.datasets.sequence.key_value import _infer_recall_tokens, recall_tokens

##################################
#     Tests for recall_tokens     #
##################################


def test_recall_tokens_apply() -> None:
    op = partial(recall_tokens.apply, num_pairs=2, num_keys=3, num_values=4)
    output = op(
        torch.arange(6).view(1, 6),
        torch.tensor([0.5, 0.9, 0.1]).expand(1, 6, 3),
        torch.tensor([0, 3]).expand(1, 6, 2),
        torch.ones(1, 6, dtype=torch.long),
    )
    # the keys are 3 and 1, the values 4 and 7, and the second pair is queried
    assert objects_are_equal(
        output.unbind(dim=-1),
        (torch.tensor([[3, 4, 1, 7, 1, 0]]), torch.tensor([[0, 0, 0, 0, 7, 0]])),
    )


####################################
#     Tests for key_value_recall     #
####################################


def test_key_value_recall_repr() -> None:
    assert repr(key_value_recall()) == "key_value_recall()"


@pytest.mark.parametrize("size", [(4, 9), (4, 12), (0, 9)])
def test_key_value_recall_sample_shape(size: tuple[int, int]) -> None:
    batch = key_value_recall().sample(size[0], sizes={"time": size[1]}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_key_value_recall_sample_distinct_keys() -> None:
    batch = key_value_recall(num_pairs=3, num_keys=3).sample(100, sizes={"time": 7}, rng=1)
    assert objects_are_equal(
        batch["input"][:, :6:2].sort(dim=1).values, torch.tensor([1, 2, 3]).expand(100, 3)
    )


def test_key_value_recall_sample_target_is_value_of_query() -> None:
    batch = key_value_recall(num_pairs=3).sample(100, sizes={"time": 7}, rng=1)
    matches = batch["input"][:, :6:2] == batch["input"][:, 6:7]
    assert objects_are_equal(batch["input"][:, 1:6:2][matches], batch["target"][:, 6])


def test_key_value_recall_sample_too_short() -> None:
    with pytest.raises(ValueError, match=r"at least 9"):
        key_value_recall().sample(2, sizes={"time": 8})


@pytest.mark.parametrize(("name", "value"), [("num_pairs", 0), ("num_values", 0), ("num_keys", 3)])
def test_key_value_recall_incorrect_value(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        key_value_recall(**{name: value})


@pytest.mark.parametrize("name", ["num_pairs", "num_keys", "num_values"])
def test_key_value_recall_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        key_value_recall(**{name: 1.5})


def test_key_value_recall_distractors() -> None:
    dataset = key_value_recall(num_pairs=2, num_keys=3, num_values=4, num_distractors=3)
    batch = dataset.sample(20, sizes={"time": 10}, rng=1, keep="all")
    # the tokens of the distractors follow the ones of the keys and values
    assert objects_are_equal(batch["input"][:, 4:7], batch["distractors"] + 8)


def test_key_value_recall_distractors_query_follows() -> None:
    dataset = key_value_recall(num_pairs=2, num_distractors=3)
    target = dataset.sample(20, sizes={"time": 10}, rng=1)["target"]
    assert target.nonzero()[:, 1].tolist() == [7] * 20


def test_key_value_recall_distractors_categories() -> None:
    dataset = key_value_recall(num_keys=5, num_values=4, num_distractors=1)
    assert dataset.schema["input"].categories == 14


def test_key_value_recall_distractors_too_short() -> None:
    with pytest.raises(ValueError, match=r"at least 12"):
        key_value_recall(num_distractors=3).sample(1, sizes={"time": 11})


def test_key_value_recall_incorrect_num_distractors() -> None:
    with pytest.raises(ValueError, match=r"num_distractors"):
        key_value_recall(num_distractors=-1)


##########################################
#     Tests for _infer_recall_tokens     #
##########################################


def test_infer_recall_tokens() -> None:
    assert _infer_recall_tokens(num_keys=3, num_values=2, num_distractors=0) == Var(
        "int", (2,), categories=6
    )
