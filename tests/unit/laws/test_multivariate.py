from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Model, Var
from startorch.laws import MultivariateNormal
from startorch.laws.multivariate import _factorize

COVARIANCE = [[2.0, 1.0], [1.0, 2.0]]


########################################
#     Tests for MultivariateNormal     #
########################################


def test_multivariate_normal_sample_covariance() -> None:
    values = MultivariateNormal([0.0, 0.0], COVARIANCE).sample(20000, rng=1)
    assert torch.allclose(torch.cov(values.T), torch.tensor(COVARIANCE), atol=0.1)


def test_multivariate_normal_sample_shape() -> None:
    model = Model(
        {"c": torch.tensor(COVARIANCE), "x": MultivariateNormal([1.0, 2.0], "c", shape=(3,))}
    )
    assert model.sample(4, rng=1)["x"].shape == (4, 3, 2)


def test_multivariate_normal_core_shape() -> None:
    law = MultivariateNormal([0.0], [[1.0]])
    variables = {"mean": Var("float", (3,)), "covariance": Var("float", (3, 3))}
    assert law.core_shape(variables) == (3,)


def test_multivariate_normal_incorrect_sizes() -> None:
    law = MultivariateNormal([0.0], [[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match=r"of size \(1, 1\)"):
        Model({"x": law})


def test_multivariate_normal_not_symmetric() -> None:
    with pytest.raises(ValueError, match=r"symmetric"):
        MultivariateNormal([0.0, 0.0], [[1.0, 0.5], [0.0, 1.0]])


def test_multivariate_normal_not_positive_definite() -> None:
    with pytest.raises(ValueError, match=r"positive definite"):
        MultivariateNormal([0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]])


def test_multivariate_normal_log_prob() -> None:
    value = MultivariateNormal([0.0], [[1.0]]).log_prob(
        torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([[1.0]])
    )
    assert value.item() == pytest.approx(-0.9189385)


################################
#     Tests for _factorize     #
################################


def test_factorize_repeated_matrix() -> None:
    factor, _ = _factorize(torch.eye(2).expand(3, 2, 2))
    assert objects_are_equal(factor, torch.eye(2, dtype=torch.float64).expand(3, 2, 2))


def test_factorize_info() -> None:
    assert _factorize(-torch.eye(2))[1].item() == 1
