from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.laws import BetaBinomial
from startorch.laws.beta_binomial import _log_beta

##################################
#     Tests for BetaBinomial     #
##################################


def probabilities(values: list) -> torch.Tensor:
    return (
        BetaBinomial()
        .log_prob(torch.tensor(values), torch.tensor(2.0), torch.tensor(1.0), torch.tensor(1.0))
        .exp()
    )


def test_beta_binomial_log_prob() -> None:
    # with alpha = beta = 1, all the counts have the same probability
    assert objects_are_allclose(
        probabilities([-1, 0, 1, 2, 3]),
        torch.tensor([0.0, 0.33333334, 0.33333334, 0.33333334, 0.0]),
    )


def test_beta_binomial_mean() -> None:
    values = BetaBinomial(10, 2.0, 3.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(4.0, abs=0.1)


def test_beta_binomial_values_are_counts() -> None:
    values = BetaBinomial(4, 0.5, 0.5).sample(1000, rng=1)
    assert values.unique().tolist() == [0, 1, 2, 3, 4]


def test_beta_binomial_incorrect_alpha() -> None:
    with pytest.raises(ValueError, match=r"`alpha`"):
        BetaBinomial(alpha=0.0)


def test_log_beta() -> None:
    # B(2, 3) = 1 / 12
    assert _log_beta(torch.tensor(2.0), torch.tensor(3.0)).item() == pytest.approx(-2.4849067)
