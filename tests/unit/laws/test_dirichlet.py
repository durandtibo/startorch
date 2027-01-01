from __future__ import annotations

import pytest
import torch

from startorch.core import Var
from startorch.laws import Dirichlet

###############################
#     Tests for Dirichlet     #
###############################


def test_dirichlet_sample_sum() -> None:
    values = Dirichlet([1.0, 2.0, 3.0]).sample(10, rng=1)
    assert torch.allclose(values.sum(dim=1), torch.ones(10))


def test_dirichlet_sample_shape() -> None:
    assert Dirichlet([1.0, 1.0], shape=(4,)).sample(3).shape == (3, 4, 2)


def test_dirichlet_core_shape() -> None:
    assert Dirichlet([1.0]).core_shape({"concentration": Var("float", (4, 3))}) == (3,)


def test_dirichlet_log_prob() -> None:
    value = Dirichlet([1.0]).log_prob(torch.tensor([0.5, 0.5]), torch.tensor([1.0, 1.0]))
    assert value.item() == pytest.approx(0.0)


def test_dirichlet_incorrect_concentration() -> None:
    with pytest.raises(ValueError, match=r"`concentration`"):
        Dirichlet([0.0, 1.0])
