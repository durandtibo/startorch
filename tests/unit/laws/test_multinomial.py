from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.core import Var
from startorch.laws import Multinomial

#################################
#     Tests for Multinomial     #
#################################


def test_multinomial_counts_sum_to_num_trials() -> None:
    values = Multinomial(7, [1.0, 2.0, 3.0]).sample(100, rng=1)
    assert values.sum(dim=1).tolist() == [7] * 100


def test_multinomial_mean() -> None:
    values = Multinomial(10, [1.0, 2.0, 2.0]).sample(20000, rng=1)
    assert objects_are_allclose(
        values.double().mean(dim=0), torch.tensor([2.0, 4.0, 4.0], dtype=torch.float64), atol=0.1
    )


def test_multinomial_zero_weights() -> None:
    assert Multinomial(5, [0.0, 1.0, 0.0]).sample(2, rng=1).tolist() == [[0, 5, 0], [0, 5, 0]]


def test_multinomial_one_category() -> None:
    assert Multinomial(5, [2.0]).sample(2, rng=1).tolist() == [[5], [5]]


def test_multinomial_log_prob() -> None:
    value = torch.tensor([[1, 1], [2, 1], [-1, 3]])
    actual = Multinomial(2, [1.0, 1.0]).log_prob(value, torch.tensor(2.0), torch.ones(2))
    # the probability of one of each is 1 / 2
    assert objects_are_allclose(actual, torch.tensor([-0.6931472, -torch.inf, -torch.inf]))


@pytest.mark.parametrize("weights", [[0.0, 0.0], [-1.0, 2.0]])
def test_multinomial_incorrect_weights(weights: list) -> None:
    with pytest.raises(ValueError, match=r"`weights`"):
        Multinomial(2, weights)


def test_multinomial_no_category() -> None:
    with pytest.raises(ValueError, match=r"at least 1 category|positive sum"):
        Multinomial(2, torch.ones(0))


def test_multinomial_core_shape() -> None:
    law = Multinomial(2, [1.0, 1.0])
    assert law.core_shape({"weights": Var("float", (2, 3))}) == (3,)


def test_multinomial_core_shape_no_category() -> None:
    with pytest.raises(ValueError, match=r"at least 1 category"):
        Multinomial(2, [1.0]).core_shape({"weights": Var("float", (0,))})
