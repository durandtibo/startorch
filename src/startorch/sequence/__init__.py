r"""Contain the generators that need a time axis.

A sequence generator is a tensor generator called with a size
``(batch_size, seq_len, *)``.
"""

from __future__ import annotations

__all__ = [
    "Arange",
    "Arma",
    "AutoRegressive",
    "Cat",
    "ColoredNoise",
    "Constant",
    "Cumsum",
    "Garch",
    "HawkesProcess",
    "LogisticMap",
    "Markov",
    "OrnsteinUhlenbeck",
    "Periodic",
    "PoissonProcess",
    "SequenceGenerator",
    "Sort",
    "Wiener",
]

from startorch.sequence.ar import AutoRegressive
from startorch.sequence.arma import Arma
from startorch.sequence.base import SequenceGenerator
from startorch.sequence.chaos import LogisticMap
from startorch.sequence.colored import ColoredNoise
from startorch.sequence.constant import Constant
from startorch.sequence.cumsum import Cumsum
from startorch.sequence.joining import Cat
from startorch.sequence.markov import Markov
from startorch.sequence.ou import OrnsteinUhlenbeck
from startorch.sequence.periodic import Periodic
from startorch.sequence.process import HawkesProcess, PoissonProcess
from startorch.sequence.range import Arange
from startorch.sequence.sort import Sort
from startorch.sequence.volatility import Garch
from startorch.sequence.wiener import Wiener
