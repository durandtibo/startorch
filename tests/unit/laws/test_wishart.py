from __future__ import annotations

import math

import pytest
import torch

from startorch import Model
from startorch.core.keys import Keys
from startorch.laws import InverseWishart, Uniform, Wishart
from startorch.laws.wishart import _bartlett, _factorize, _half_log_det, _symmetrize

#############################
#     Tests for Wishart     #
#############################


EYE = [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize("law", [Wishart, InverseWishart])
def test_wishart_positive_definite(law: type) -> None:
    values = law(3.0, EYE).sample(64, rng=1)
    assert torch.all(torch.linalg.cholesky_ex(values)[1] == 0)


@pytest.mark.parametrize("law", [Wishart, InverseWishart])
def test_wishart_symmetric(law: type) -> None:
    values = law(3.0, EYE).sample(8, rng=1)
    assert torch.equal(values, values.mT)


def test_wishart_log_prob() -> None:
    value = Wishart(3.0, EYE).log_prob(torch.eye(2), torch.tensor(3.0), torch.eye(2))
    expected = torch.distributions.Wishart(
        torch.tensor(3.0), covariance_matrix=torch.eye(2)
    ).log_prob(torch.eye(2))
    assert value.item() == pytest.approx(expected.item())


def test_inverse_wishart_log_prob() -> None:
    # with one dimension, it is the inverse gamma law of shape df / 2 and scale scale_matrix / 2
    value = InverseWishart(3.0, [[2.0]]).log_prob(
        torch.tensor([[0.5]]), torch.tensor(3.0), torch.tensor([[2.0]])
    )
    expected = torch.distributions.InverseGamma(1.5, 1.0).log_prob(torch.tensor(0.5))
    assert value.item() == pytest.approx(expected.item(), abs=1e-5)


@pytest.mark.parametrize("law", [Wishart, InverseWishart])
def test_wishart_log_prob_not_positive_definite(law: type) -> None:
    value = law(3.0, EYE).log_prob(-torch.eye(2), torch.tensor(3.0), torch.eye(2))
    assert value.item() == -math.inf


@pytest.mark.parametrize("law", [Wishart, InverseWishart])
def test_wishart_incorrect_df(law: type) -> None:
    with pytest.raises(ValueError, match=r"`df` has to be greater than 1"):
        law(1.0, EYE)


@pytest.mark.parametrize("law", [Wishart, InverseWishart])
def test_wishart_not_square(law: type) -> None:
    with pytest.raises(ValueError, match=r"square"):
        law(3.0, [[1.0, 0.0]]).sample(1, rng=1)


@pytest.mark.parametrize("law", [Wishart, InverseWishart])
def test_wishart_variable_not_square(law: type) -> None:
    variables = {"s": Uniform(shape=(1, 2)), "x": law(3.0, "s")}
    with pytest.raises(ValueError, match=r"square"):
        Model(variables)


################################
#     Tests for _bartlett      #
################################


def test_bartlett_lower_triangular() -> None:
    values = _bartlett((4, 3, 3), torch.full((4,), 5.0), Keys((1, 2), torch.arange(4)))
    assert torch.equal(values, values.tril())


##################################
#     Tests for _symmetrize      #
##################################


def test_symmetrize() -> None:
    assert _symmetrize(torch.tensor([[1.0, 2.0], [0.0, 1.0]])).tolist() == [[1.0, 1.0], [1.0, 1.0]]


##################################
#     Tests for _factorize       #
##################################


def test_factorize() -> None:
    inside, factor = _factorize(torch.stack([4.0 * torch.eye(2), -torch.eye(2)]))
    assert (inside.tolist(), factor.tolist()) == (
        [True, False],
        [[[2.0, 0.0], [0.0, 2.0]], [[1.0, 0.0], [0.0, 1.0]]],
    )


#####################################
#     Tests for _half_log_det       #
#####################################


def test_half_log_det() -> None:
    assert _half_log_det(2.0 * torch.eye(2)).item() == pytest.approx(1.3862943611198906)
