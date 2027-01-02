r"""Contain the queries of the models: densities, posteriors,
conditioning and the scores of an oracle."""

from __future__ import annotations

__all__ = [
    "KalmanEstimate",
    "ModelQueries",
    "bayes_accuracy",
    "condition",
    "effect",
    "filter_states",
    "kalman_filter",
    "log_prob",
    "oracle_crps",
    "oracle_log_score",
    "particle_filter",
    "posterior",
    "resample",
]

from startorch.queries.chain import filter_states
from startorch.queries.condition import condition
from startorch.queries.density import log_prob, resample
from startorch.queries.effects import effect
from startorch.queries.kalman import KalmanEstimate, kalman_filter
from startorch.queries.model import ModelQueries
from startorch.queries.particle import particle_filter
from startorch.queries.posterior import posterior
from startorch.queries.scores import bayes_accuracy, oracle_crps, oracle_log_score
