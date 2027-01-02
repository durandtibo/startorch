from __future__ import annotations

from functools import partial

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Var
from startorch.datasets.sequence import parentheses
from startorch.datasets.sequence.parentheses import (
    _infer_parentheses_tokens,
    _make_brackets,
    _make_dyck_tokens,
    parentheses_tokens,
)

####################################
#     Tests for _make_brackets     #
####################################


def test_make_brackets() -> None:
    # the arrangement is "))(" and its balanced rotation is "()"
    brackets = _make_brackets(torch.tensor([[0.5, 0.9, 0.1]]), torch.tensor([1]))
    assert objects_are_equal(brackets, torch.tensor([[1, -1]]))


def test_make_brackets_padding() -> None:
    brackets = _make_brackets(
        torch.rand(3, 9, generator=make_torch_generator(1)), torch.ones(3, dtype=torch.long)
    )
    assert objects_are_equal(brackets, torch.tensor([[1, -1, 0, 0, 0, 0, 0, 0]] * 3))


def test_make_brackets_uniform() -> None:
    keys = torch.rand(10000, 5, generator=make_torch_generator(1))
    brackets = _make_brackets(keys, torch.full((10000,), 2))
    # the two arrangements of 2 pairs are "()()" and "(())"
    assert 0.48 < (brackets[:, 1] == 1).float().mean().item() < 0.52


#######################################
#     Tests for _make_dyck_tokens     #
#######################################


def test_make_dyck_tokens() -> None:
    brackets = torch.tensor([[1, 1, -1, -1], [1, -1, 0, 0]])
    types = torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0]])
    assert objects_are_equal(
        _make_dyck_tokens(brackets, types, num_types=2, seq_len=5),
        (
            torch.tensor([[1, 2, 4, 3, 0], [2, 4, 0, 0, 0]]),
            torch.tensor([[3, 4, 3, 0, 0], [4, 0, 0, 0, 0]]),
        ),
    )


#######################################
#     Tests for parentheses_tokens     #
#######################################


def test_parentheses_tokens_apply_mask() -> None:
    op = partial(parentheses_tokens.apply, num_types=1, min_pairs=1)
    fraction = torch.tensor([[0.0] * 4, [0.9] * 4])
    output = op(torch.rand(2, 4, 2), torch.zeros(2, 4, dtype=torch.long), fraction)
    assert output[..., 2].sum(dim=1).tolist() == [2, 4]


#################################
#     Tests for parentheses     #
#################################


def test_parentheses_repr() -> None:
    assert repr(parentheses()) == "parentheses()"


@pytest.mark.parametrize("size", [(4, 2), (4, 7), (0, 6)])
def test_parentheses_sample_shape(size: tuple[int, int]) -> None:
    batch = parentheses().sample(size[0], sizes={"time": size[1]}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_parentheses_sample_balanced() -> None:
    inputs = parentheses().sample(100, sizes={"time": 10}, rng=1)["input"]
    opening = ((inputs >= 1) & (inputs <= 2)).sum(dim=1)
    assert objects_are_equal(opening, torch.full((100,), 5))


def test_parentheses_sample_last_target_is_blank() -> None:
    batch = parentheses().sample(100, sizes={"time": 10}, rng=1)
    assert not batch["target"][:, -1].any()


def test_parentheses_sample_variable_lengths() -> None:
    batch = parentheses(min_pairs=2).sample(100, sizes={"time": 8}, rng=1)
    assert objects_are_equal(batch["time_mask"], batch["input"] != 0)


@pytest.mark.parametrize(("min_pairs", "length", "required"), [(None, 1, 2), (3, 5, 6)])
def test_parentheses_sample_too_short(min_pairs: int | None, length: int, required: int) -> None:
    with pytest.raises(ValueError, match=rf"at least {required}"):
        parentheses(min_pairs=min_pairs).sample(2, sizes={"time": length})


@pytest.mark.parametrize("name", ["num_types", "min_pairs"])
def test_parentheses_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        parentheses(**{name: 0})


@pytest.mark.parametrize("name", ["num_types", "min_pairs"])
def test_parentheses_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        parentheses(**{name: 1.5})


###############################################
#     Tests for _infer_parentheses_tokens     #
###############################################


def test_infer_parentheses_tokens() -> None:
    assert _infer_parentheses_tokens(num_types=2) == Var("int", (3,), categories=5)
