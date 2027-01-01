from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.laws import Integer

#############################
#     Tests for Integer     #
#############################


def test_integer_sample_values() -> None:
    values = Integer(2, 5).sample(1000, rng=1)
    assert objects_are_equal(values.unique(), torch.tensor([2, 3, 4]))


def test_integer_sample_large_bounds() -> None:
    assert objects_are_equal(Integer(2**53, 2**53 + 1).sample(2), torch.tensor([2**53, 2**53]))


def test_integer_sample_generated_bounds() -> None:
    assert Integer(Integer(3, 4), 5).sample(100, rng=1).max().item() == 4


def test_integer_infer() -> None:
    variables = {"low": Var("int"), "high": Var("int")}
    assert Integer(0, 2).infer(variables) == Var("int", categories=2)


def test_integer_cast() -> None:
    value = torch.tensor(1)
    assert Integer(0, 2).cast(value) is value


def test_integer_transform() -> None:
    values = Integer(0, 2).transform(torch.tensor([0.1, 0.9]), torch.tensor(2), torch.tensor(4))
    assert objects_are_equal(values, torch.tensor([2, 3]))


def test_integer_log_prob() -> None:
    value = Integer(0, 2).log_prob(torch.tensor(1), torch.tensor(0), torch.tensor(4))
    assert value.item() == pytest.approx(-1.3862944)


def test_integer_log_prob_high() -> None:
    value = Integer(0, 2).log_prob(torch.tensor(4), torch.tensor(0), torch.tensor(4))
    assert value.item() == pytest.approx(-math.inf)


def test_integer_non_integer_bound() -> None:
    with pytest.raises(ValueError, match=r"have to be integers"):
        Integer(0.5, 2)


def test_integer_empty_range() -> None:
    with pytest.raises(ValueError, match=r"lower than `high`"):
        Integer(2, 2)


def test_integer_too_wide() -> None:
    with pytest.raises(ValueError, match=r"at most 2"):
        Integer(0, 2**54)


@pytest.mark.parametrize(
    ("law", "categories"),
    [
        (Integer(2, 5), 5),
        (Integer(torch.tensor([0, 1]), torch.tensor([3, 4])), 4),
        (Integer(-1, 2), None),
        (Integer(0, Integer(1, 3)), None),
    ],
)
def test_integer_categories(law: Integer, categories: int | None) -> None:
    variables = {name: Var("int") for name in ("low", "high")}
    assert law.infer(variables).categories == categories
