from __future__ import annotations

import math

import pytest
import torch

from startorch.core import Model
from startorch.laws import GaussianCopula, MultivariateNormal

####################################
#     Tests for GaussianCopula     #
####################################

CORRELATION = [[1.0, 0.8], [0.8, 1.0]]


def test_gaussian_copula_repr() -> None:
    assert repr(GaussianCopula(CORRELATION)).startswith("GaussianCopula(")


def test_gaussian_copula_uniform_marginals() -> None:
    values = GaussianCopula(CORRELATION).sample(20000, rng=1)
    assert torch.allclose(values.quantile(0.25, dim=0), torch.full((2,), 0.25), atol=0.02)


def test_gaussian_copula_dependence() -> None:
    values = GaussianCopula(CORRELATION).sample(20000, rng=1)
    # the Spearman correlation of a Gaussian copula is 6 / pi * asin(rho / 2)
    assert torch.corrcoef(values.T)[0, 1].item() == pytest.approx(0.7859, abs=0.02)


def test_gaussian_copula_log_prob_independent() -> None:
    value = GaussianCopula(CORRELATION).log_prob(torch.tensor([0.2, 0.7]), torch.eye(2))
    assert value.item() == pytest.approx(0.0)


def test_gaussian_copula_log_prob() -> None:
    value = torch.tensor([0.2, 0.7])
    normal = torch.special.ndtri(value)
    correlation = torch.tensor(CORRELATION)
    joint = torch.distributions.MultivariateNormal(torch.zeros(2), correlation).log_prob(normal)
    expected = joint - torch.distributions.Normal(0.0, 1.0).log_prob(normal).sum()
    output = GaussianCopula(CORRELATION).log_prob(value, correlation)
    assert output.item() == pytest.approx(expected.item(), abs=1e-5)


def test_gaussian_copula_log_prob_outside() -> None:
    value = GaussianCopula(CORRELATION).log_prob(torch.tensor([0.2, 1.5]), torch.eye(2))
    assert value.item() == pytest.approx(-math.inf)


@pytest.mark.parametrize(
    ("correlation", "message"),
    [
        ([[1.0, 0.5], [0.0, 1.0]], r"`correlation` has to be symmetric"),
        ([[2.0, 0.0], [0.0, 1.0]], r"`correlation` has to have a diagonal of ones"),
        ([[1.0, 2.0], [2.0, 1.0]], r"`correlation` has to be positive definite"),
    ],
)
def test_gaussian_copula_incorrect_correlation(correlation: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GaussianCopula(correlation)


def test_gaussian_copula_not_square() -> None:
    with pytest.raises(ValueError, match=r"`correlation` has to be a square matrix"):
        GaussianCopula(torch.ones(2, 3))


def test_gaussian_copula_not_square_variable() -> None:
    with pytest.raises(ValueError, match=r"`correlation` has to be a square matrix"):
        Model({"c": torch.ones(2, 3), "x": GaussianCopula("c")})


def test_gaussian_copula_shares_noise_of_multivariate_normal() -> None:
    copula = GaussianCopula(CORRELATION).sample(5, rng=1)
    normal = MultivariateNormal(torch.zeros(2), CORRELATION).sample(5, rng=1)
    assert torch.allclose(copula, torch.special.ndtr(normal))


def test_gaussian_copula_scalar_correlation() -> None:
    with pytest.raises(ValueError, match=r"`correlation` of GaussianCopula needs at least 2"):
        GaussianCopula(1.0)
