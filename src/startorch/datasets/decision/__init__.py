r"""Contain the datasets of decision problems, as trajectories with
their optimal actions."""

from __future__ import annotations

__all__ = ["bandit", "grid_world", "random_mdp"]

from startorch.datasets.decision.models import bandit, grid_world, random_mdp
