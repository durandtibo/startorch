from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Geometric

###############################
#     Tests for Geometric     #
###############################


def test_geometric_mean() -> None:
    values = Geometric(prob=0.25).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(3.0, abs=0.1)


def test_geometric_certain_success() -> None:
    assert Geometric(prob=1.0).sample(4, rng=1).tolist() == [0, 0, 0, 0]


def test_geometric_log_prob() -> None:
    value = Geometric().log_prob(torch.tensor(2), torch.tensor(0.5))
    assert value.item() == pytest.approx(math.log(0.125))


@pytest.mark.parametrize("value", [-1.0, 0.5])
def test_geometric_log_prob_outside(value: float) -> None:
    assert Geometric().log_prob(torch.tensor(value), torch.tensor(0.5)).item() == -math.inf


def test_geometric_incorrect_prob() -> None:
    with pytest.raises(ValueError, match=r"`prob`"):
        Geometric(prob=0.0)
