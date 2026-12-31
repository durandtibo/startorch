from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.task import Parentheses
from startorch.example.task.parentheses import _make_brackets, _make_dyck_tokens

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
        {
            "input": torch.tensor([[1, 2, 4, 3, 0], [2, 4, 0, 0, 0]]),
            "target": torch.tensor([[3, 4, 3, 0, 0], [4, 0, 0, 0, 0]]),
        },
    )


#################################
#     Tests for Parentheses     #
#################################


def test_parentheses_repr() -> None:
    assert repr(Parentheses()) == "Parentheses(num_types=2, min_pairs=None)"


@pytest.mark.parametrize("size", [(4, 2), (4, 7), (0, 6)])
def test_parentheses_generate_shape(size: tuple[int, int]) -> None:
    batch = Parentheses().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_parentheses_generate_balanced() -> None:
    inputs = Parentheses().generate((100, 10), rng=make_torch_generator(1))["input"]
    opening = ((inputs >= 1) & (inputs <= 2)).sum(dim=1)
    assert objects_are_equal(opening, torch.full((100,), 5))


def test_parentheses_generate_last_target_is_blank() -> None:
    batch = Parentheses().generate((100, 10), rng=make_torch_generator(1))
    assert not batch["target"][:, -1].any()


def test_parentheses_generate_variable_lengths() -> None:
    batch = Parentheses(min_pairs=2).generate((100, 8), rng=make_torch_generator(1))
    assert objects_are_equal(batch["mask"], batch["input"] != 0)


@pytest.mark.parametrize(("min_pairs", "seq_len", "required"), [(None, 1, 2), (3, 5, 6)])
def test_parentheses_generate_too_short(min_pairs: int | None, seq_len: int, required: int) -> None:
    with pytest.raises(ValueError, match=rf"at least {required}"):
        Parentheses(min_pairs=min_pairs).generate((2, seq_len))


@pytest.mark.parametrize(("size", "match"), [((4,), "at least 2"), ((2, 4, 1), "at most 2")])
def test_parentheses_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Parentheses().generate(size)


@pytest.mark.parametrize("name", ["num_types", "min_pairs"])
def test_parentheses_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Parentheses(**{name: 0})


@pytest.mark.parametrize("name", ["num_types", "min_pairs"])
def test_parentheses_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Parentheses(**{name: 1.5})


def test_parentheses_keys() -> None:
    assert Parentheses().keys == (ct.INPUT, ct.TARGET)


def test_parentheses_keys_variable_length() -> None:
    assert Parentheses(min_pairs=1).keys == (ct.INPUT, ct.TARGET, ct.MASK)
