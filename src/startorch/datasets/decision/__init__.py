r"""Contain the datasets of decision problems, as trajectories with
their optimal actions."""

from __future__ import annotations

__all__ = [
    "bandit",
    "contextual_bandit",
    "grid_world",
    "matrix_game",
    "partially_observed_mdp",
    "random_mdp",
]

from startorch.datasets.decision.models import bandit, grid_world, random_mdp
from startorch.datasets.decision.tasks import (
    contextual_bandit,
    matrix_game,
    partially_observed_mdp,
)
