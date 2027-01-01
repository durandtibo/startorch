r"""Contain the datasets of causal inference."""

from __future__ import annotations

__all__ = [
    "BiasedClassification",
    "InstrumentalVariable",
    "Mediation",
    "StaggeredAdoption",
    "TreatmentEffect",
]

from startorch.datasets.causal.fairness import BiasedClassification
from startorch.datasets.causal.instrument import InstrumentalVariable
from startorch.datasets.causal.mediation import Mediation
from startorch.datasets.causal.panel import StaggeredAdoption
from startorch.datasets.causal.treatment import TreatmentEffect
