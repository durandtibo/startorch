r"""Contain the datasets of random graphs and of processes on them."""

from __future__ import annotations

__all__ = [
    "ErdosRenyi",
    "NetworkDiffusion",
    "NetworkSCM",
    "NetworkSIR",
    "PreferentialAttachment",
    "StochasticBlockModel",
]

from startorch.datasets.graphs.dynamics import NetworkDiffusion, NetworkSCM, NetworkSIR
from startorch.datasets.graphs.models import (
    ErdosRenyi,
    PreferentialAttachment,
    StochasticBlockModel,
)
