r"""Contain the datasets of random graphs and of processes on them."""

from __future__ import annotations

__all__ = [
    "erdos_renyi",
    "network_diffusion",
    "network_scm",
    "network_sir",
    "preferential_attachment",
    "stochastic_block_model",
]

from startorch.datasets.graphs.dynamics import network_diffusion, network_scm, network_sir
from startorch.datasets.graphs.models import (
    erdos_renyi,
    preferential_attachment,
    stochastic_block_model,
)
