r"""Contain the datasets of causal inference."""

from __future__ import annotations

__all__ = [
    "biased_classification",
    "causal_queries",
    "instrumental_variable",
    "mediation",
    "staggered_adoption",
    "temporal_causal_graph",
    "treatment_effect",
]

from startorch.datasets.causal.fairness import biased_classification
from startorch.datasets.causal.instrument import instrumental_variable
from startorch.datasets.causal.mediation import mediation
from startorch.datasets.causal.panel import staggered_adoption
from startorch.datasets.causal.queries import causal_queries
from startorch.datasets.causal.temporal import temporal_causal_graph
from startorch.datasets.causal.treatment import treatment_effect
