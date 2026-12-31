r"""Contain the priors, the distributions over models.

A prior samples a model, for in-context learning, meta-learning and the
pre-training of foundation models. To sample the variants of a
configuration of your own, see ``startorch.core.sample_recipe``.
"""

from __future__ import annotations

__all__ = ["CausalGraphPrior", "Prior", "TimeSeriesPrior"]

from startorch.priors.base import Prior
from startorch.priors.causal import CausalGraphPrior
from startorch.priors.timeseries import TimeSeriesPrior
