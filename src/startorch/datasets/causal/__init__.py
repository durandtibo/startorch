r"""Contain the datasets of causal inference."""

from __future__ import annotations

__all__ = [
    "biased_classification",
    "instrumental_variable",
    "mediation",
    "staggered_adoption",
    "treatment_effect",
]

from startorch.datasets.causal.fairness import biased_classification
from startorch.datasets.causal.instrument import instrumental_variable
from startorch.datasets.causal.mediation import mediation
from startorch.datasets.causal.panel import staggered_adoption
from startorch.datasets.causal.treatment import treatment_effect
