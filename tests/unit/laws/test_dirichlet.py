from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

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


@pytest.mark.parametrize("value", [[-1.0, 2.0], [0.5, 0.6], [0.2, 0.2]])
def test_dirichlet_log_prob_outside_support(value: list) -> None:
    out = Dirichlet([1.0, 1.0]).log_prob(torch.tensor([value]), torch.ones(1, 2))
    assert objects_are_equal(out, torch.tensor([-torch.inf]))


def test_dirichlet_log_prob_of_samples_with_small_concentration() -> None:
    samples = Dirichlet([2.0] * 100).sample(8, rng=1)
    out = Dirichlet([2.0] * 100).log_prob(samples, torch.full((8, 100), 2.0))
    assert torch.isfinite(out).all()
