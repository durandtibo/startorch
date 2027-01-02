from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model
from startorch.datasets.sequence import copy, share_vocabulary, stack_operations
from startorch.datasets.sequence.vocabulary import offset_tokens
from startorch.laws import Normal

###################################
#     Tests for offset_tokens     #
###################################


def test_offset_tokens() -> None:
    assert offset_tokens.apply(torch.tensor([0, 2]), offset=3, num_tokens=6).tolist() == [0, 5]


######################################
#     Tests for share_vocabulary     #
######################################


def tasks() -> dict[str, Model]:
    return {"copy": copy(num_symbols=4), "stack": stack_operations(num_symbols=3)}


def test_share_vocabulary_first_task_is_unchanged() -> None:
    assert objects_are_equal(
        share_vocabulary(tasks())["copy"].sample(4, sizes={"time": 9}, rng=1),
        tasks()["copy"].sample(4, sizes={"time": 9}, rng=1),
    )


def test_share_vocabulary_other_tasks_are_shifted() -> None:
    offset = tasks()["copy"].schema["input"].categories - 1
    original = tasks()["stack"].sample(4, sizes={"time": 9}, rng=1)["input"]
    shifted = share_vocabulary(tasks())["stack"].sample(4, sizes={"time": 9}, rng=1)["input"]
    assert objects_are_equal(shifted, torch.where(original == 0, 0, original + offset))


def test_share_vocabulary_not_tokens() -> None:
    with pytest.raises(ValueError, match=r"have to be tokens"):
        share_vocabulary({"noise": Model({"input": Normal(), "target": Normal()})})


def test_share_vocabulary_not_a_model() -> None:
    with pytest.raises(TypeError, match=r"task"):
        share_vocabulary({"task": 1})
