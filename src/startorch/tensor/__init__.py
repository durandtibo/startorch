r"""Contain tensor generators."""

from __future__ import annotations

__all__ = [
    "Add",
    "AsinhUniform",
    "Cauchy",
    "Choice",
    "Div",
    "Exponential",
    "Eye",
    "Fmod",
    "Full",
    "HalfCauchy",
    "HalfNormal",
    "Integer",
    "LogNormal",
    "LogUniform",
    "Mul",
    "Multinomial",
    "Normal",
    "Permutation",
    "Poisson",
    "Shaped",
    "Sub",
    "TensorGenerator",
    "Transform",
    "Uniform",
]

from startorch.tensor.base import Full, TensorGenerator
from startorch.tensor.categorical import Multinomial
from startorch.tensor.cauchy import Cauchy, HalfCauchy
from startorch.tensor.choice import Choice
from startorch.tensor.exponential import Exponential
from startorch.tensor.math import Add, Div, Fmod, Mul, Sub
from startorch.tensor.matrix import Eye, Permutation
from startorch.tensor.normal import HalfNormal, LogNormal, Normal
from startorch.tensor.poisson import Poisson
from startorch.tensor.shaped import Shaped
from startorch.tensor.transform import Transform
from startorch.tensor.uniform import AsinhUniform, Integer, LogUniform, Uniform
