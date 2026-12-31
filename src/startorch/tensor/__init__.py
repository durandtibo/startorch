r"""Contain tensor generators."""

from __future__ import annotations

__all__ = [
    "AsinhUniform",
    "Bernoulli",
    "Beta",
    "Binomial",
    "Cauchy",
    "Dirichlet",
    "Exponential",
    "Eye",
    "Gamma",
    "HalfCauchy",
    "HalfNormal",
    "Integer",
    "Laplace",
    "LogNormal",
    "LogUniform",
    "LowRank",
    "Multinomial",
    "MultivariateNormal",
    "NegativeBinomial",
    "Normal",
    "Pareto",
    "Permutation",
    "Poisson",
    "Shaped",
    "StudentT",
    "Uniform",
    "Weibull",
]

from startorch.tensor.bernoulli import Bernoulli, Binomial, NegativeBinomial
from startorch.tensor.beta import Beta
from startorch.tensor.categorical import Multinomial
from startorch.tensor.cauchy import Cauchy, HalfCauchy
from startorch.tensor.exponential import Exponential
from startorch.tensor.gamma import Gamma
from startorch.tensor.laplace import Laplace
from startorch.tensor.matrix import Eye, Permutation
from startorch.tensor.multivariate import Dirichlet, LowRank, MultivariateNormal
from startorch.tensor.normal import HalfNormal, LogNormal, Normal
from startorch.tensor.pareto import Pareto
from startorch.tensor.poisson import Poisson
from startorch.tensor.shaped import Shaped
from startorch.tensor.student_t import StudentT
from startorch.tensor.uniform import AsinhUniform, Integer, LogUniform, Uniform
from startorch.tensor.weibull import Weibull
