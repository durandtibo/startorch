from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.laws import Empirical

###############################
#     Tests for Empirical     #
###############################


TABLE = [[1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]


def test_empirical_values_are_rows() -> None:
    values = Empirical(TABLE).sample(1000, rng=1)
    assert values.unique(dim=0).tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_empirical_frequency() -> None:
    values = Empirical(TABLE).sample(30000, rng=1)
    assert (values[:, 0] == 3.0).double().mean().item() == pytest.approx(2 / 3, abs=0.01)


def test_empirical_event_shape() -> None:
    assert Empirical(TABLE, shape=(4,)).sample(2, rng=1).shape == (2, 4, 2)


def test_empirical_log_prob() -> None:
    value = torch.tensor([[3.0, 4.0], [1.0, 4.0]])
    actual = Empirical(TABLE).log_prob(value, torch.tensor(TABLE))
    assert objects_are_allclose(actual, torch.tensor([-0.4054651, -torch.inf]))


def test_empirical_no_row() -> None:
    with pytest.raises(ValueError, match=r"at least 1 row"):
        Empirical(torch.zeros(0, 2)).sample(1)


def test_empirical_incorrect_ndim() -> None:
    with pytest.raises(ValueError, match=r"dimension"):
        Empirical([1.0, 2.0])
