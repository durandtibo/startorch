r"""Contain the generators that need a time axis.

A sequence generator is a tensor generator called with a size
``(batch_size, seq_len, *)``.
"""

from __future__ import annotations

__all__ = [
    "Arange",
    "AutoRegressive",
    "Cat",
    "Constant",
    "Cumsum",
    "Linear",
    "Markov",
    "Periodic",
    "SequenceGenerator",
    "SineWave",
    "Sort",
    "Vanilla",
    "Wiener",
    "make_exponential_constant_time_diff",
    "make_exponential_time_diff",
    "make_poisson_constant_time_diff",
    "make_poisson_time_diff",
    "make_uniform_constant_time_diff",
    "make_uniform_time",
    "make_uniform_time_diff",
]

from startorch.sequence.ar import AutoRegressive
from startorch.sequence.base import SequenceGenerator
from startorch.sequence.constant import Constant
from startorch.sequence.cumsum import Cumsum
from startorch.sequence.joining import Cat
from startorch.sequence.linear import Linear
from startorch.sequence.markov import Markov
from startorch.sequence.periodic import Periodic
from startorch.sequence.range import Arange
from startorch.sequence.sort import Sort
from startorch.sequence.time import (
    make_exponential_constant_time_diff,
    make_exponential_time_diff,
    make_poisson_constant_time_diff,
    make_poisson_time_diff,
    make_uniform_constant_time_diff,
    make_uniform_time,
    make_uniform_time_diff,
)
from startorch.sequence.vanilla import Vanilla
from startorch.sequence.wave import SineWave
from startorch.sequence.wiener import Wiener
