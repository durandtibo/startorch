r"""Contain the queries of the models: densities, posteriors and
conditioning."""

from __future__ import annotations

__all__ = ["ModelQueries", "condition", "log_prob", "posterior", "resample"]

from startorch.queries.condition import condition
from startorch.queries.density import log_prob, resample
from startorch.queries.model import ModelQueries
from startorch.queries.posterior import posterior
