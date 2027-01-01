r"""Check the quality of the keyed noise and of the samplers.

The samplers are compared with ``torch.distributions``, whose values
have the same laws.
"""

from __future__ import annotations

import math

import pytest
import torch

from startorch import laws
from startorch.core import Stream
from startorch.core.keys import Keys

NUM = 200_000
# the critical value of the Kolmogorov-Smirnov distance of two samples of
# ``NUM`` values, at the level 1e-4
KS_BOUND = 2.23 * math.sqrt(2 / NUM)


def keys(seed: int = 1, name: str = "a", num_examples: int = 1000, start: int = 0) -> Keys:
    indices = torch.arange(start, start + num_examples)
    return Keys(Stream(seed).child(name).key(), indices)


def uniform(**kwargs: object) -> torch.Tensor:
    return keys(**kwargs).uniform((1000, 200), dtype=torch.float64)


def correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    return torch.corrcoef(torch.stack((first.flatten(), second.flatten())))[0, 1].item()


def ks_distance(first: torch.Tensor, second: torch.Tensor) -> float:
    first, second = first.double().sort().values, second.double().sort().values
    points = torch.cat((first, second))
    gaps = torch.searchsorted(first, points, right=True) / len(first) - torch.searchsorted(
        second, points, right=True
    ) / len(second)
    return gaps.abs().max().item()


###################################
#     Tests for the noise         #
###################################


@pytest.mark.parametrize(("moment", "expected"), [(1, 1 / 2), (2, 1 / 3), (3, 1 / 4), (4, 1 / 5)])
def test_uniform_moments(moment: int, expected: float) -> None:
    assert uniform().pow(moment).mean().item() == pytest.approx(expected, abs=0.003)


@pytest.mark.parametrize(("moment", "expected"), [(1, 0.0), (2, 1.0), (3, 0.0), (4, 3.0)])
def test_normal_moments(moment: int, expected: float) -> None:
    values = keys().normal((1000, 200), dtype=torch.float64)
    assert values.pow(moment).mean().item() == pytest.approx(expected, abs=0.05)


def test_uniform_equidistribution() -> None:
    counts = torch.bincount((uniform().flatten() * 256).long(), minlength=256).double()
    expected = NUM / 256
    chi2 = ((counts - expected) ** 2 / expected).sum().item()
    # the mean of the statistic is 255 and its standard deviation 22.6
    assert chi2 < 255 + 4 * 22.6


@pytest.mark.parametrize("other", [{"seed": 2}, {"name": "b"}, {"start": 1}, {"start": 1000}])
def test_uniform_correlation_between_addresses(other: dict) -> None:
    assert abs(correlation(uniform(), uniform(**other))) < 0.01


@pytest.mark.parametrize("lag", [1, 2, 3, 4, 5, 8])
def test_uniform_correlation_between_steps(lag: int) -> None:
    values = uniform()
    assert abs(correlation(values[:, :-lag], values[:, lag:])) < 0.01


def test_uniform_correlation_between_examples() -> None:
    values = uniform()
    assert abs(correlation(values[:-1], values[1:])) < 0.01


def test_uniform_bits_are_balanced() -> None:
    integers = (uniform() * 2.0**53).long()
    frequencies = torch.stack([((integers >> bit) & 1).double().mean() for bit in range(53)])
    assert torch.all((frequencies - 0.5).abs() < 0.006)


#######################################
#     Tests for the samplers          #
#######################################

D = torch.distributions

SAMPLERS = {
    "gamma-small": (laws.Gamma(0.3, 2.0), D.Gamma(0.3, 2.0)),
    "gamma-large": (laws.Gamma(7.5, 0.5), D.Gamma(7.5, 0.5)),
    "inverse-gamma": (laws.InverseGamma(3.0, 2.0), D.InverseGamma(3.0, 2.0)),
    "beta": (laws.Beta(0.5, 2.5), D.Beta(0.5, 2.5)),
    "student-t": (laws.StudentT(4.0), D.StudentT(4.0)),
    "poisson-small": (laws.Poisson(3.5), D.Poisson(3.5)),
    "poisson-large": (laws.Poisson(80.0), D.Poisson(80.0)),
    "binomial-small": (laws.Binomial(30, 0.1), D.Binomial(30, 0.1)),
    "binomial-large": (laws.Binomial(400, 0.7), D.Binomial(400, 0.7)),
    "negative-binomial": (laws.NegativeBinomial(4.0, 0.3), D.NegativeBinomial(4.0, 0.7)),
    "normal": (laws.Normal(), D.Normal(0.0, 1.0)),
    "exponential": (laws.Exponential(2.0), D.Exponential(2.0)),
    "cauchy": (laws.Cauchy(), D.Cauchy(0.0, 1.0)),
    "laplace": (laws.Laplace(), D.Laplace(0.0, 1.0)),
    "von-mises": (laws.VonMises(0.5, 2.0), D.VonMises(0.5, 2.0)),
    "gumbel": (laws.Gumbel(1.0, 2.0), D.Gumbel(1.0, 2.0)),
    "logistic": (
        laws.Logistic(1.0, 2.0),
        D.TransformedDistribution(
            D.Uniform(0.0, 1.0),
            [D.SigmoidTransform().inv, D.AffineTransform(1.0, 2.0)],
        ),
    ),
}


@pytest.mark.parametrize("name", SAMPLERS)
def test_sampler_has_the_law(name: str) -> None:
    law, reference = SAMPLERS[name]
    torch.manual_seed(1)
    expected = reference.sample((NUM,))
    values = law.sample(NUM, rng=1)
    if name == "von-mises":
        # the values of torch are in the interval around the location
        expected = torch.remainder(expected + math.pi, 2 * math.pi) - math.pi
    assert ks_distance(values, expected) < KS_BOUND


def test_dirichlet_has_the_law() -> None:
    concentration = torch.tensor([0.5, 1.0, 3.0])
    torch.manual_seed(1)
    expected = D.Dirichlet(concentration).sample((NUM,))
    values = laws.Dirichlet(concentration).sample(NUM, rng=1)
    assert max(ks_distance(values[:, i], expected[:, i]) for i in range(3)) < KS_BOUND
