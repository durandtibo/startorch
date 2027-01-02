from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.laws import StickBreaking
from startorch.laws.stick_breaking import _beta_parameters

###################################
#     Tests for StickBreaking     #
###################################


def test_stick_breaking_sums_to_one() -> None:
    values = StickBreaking(8, 2.0).sample(16, rng=1)
    assert objects_are_allclose(values.sum(dim=-1), torch.ones(16))


def test_stick_breaking_one_stick() -> None:
    assert StickBreaking(1).sample(3, rng=1).tolist() == [[1.0], [1.0], [1.0]]


def test_stick_breaking_log_prob() -> None:
    # with a concentration of 2, the first part follows Beta(1, 2), of density 2 * (1 - v)
    value = StickBreaking(2, 2.0).log_prob(
        torch.tensor([0.25, 0.75]), torch.tensor(2.0), torch.tensor(0.0)
    )
    assert value.item() == pytest.approx(math.log(1.5))


def test_stick_breaking_log_prob_not_weights() -> None:
    value = StickBreaking(2).log_prob(
        torch.tensor([0.5, 0.6]), torch.tensor(1.0), torch.tensor(0.0)
    )
    assert value.item() == -math.inf


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_sticks": 0}, r"num_sticks"),
        ({"num_sticks": 2, "discount": 1.0}, r"`discount` has to be lower than 1"),
        ({"num_sticks": 2, "concentration": 0.0}, r"`concentration` has to be greater"),
    ],
)
def test_stick_breaking_incorrect(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        StickBreaking(**kwargs)


######################################
#     Tests for _beta_parameters     #
######################################


def test_beta_parameters() -> None:
    first, second = _beta_parameters(torch.tensor(1.0), torch.tensor(0.5), 2)
    assert (first.tolist(), second.tolist()) == ([0.5, 0.5], [1.5, 2.0])
