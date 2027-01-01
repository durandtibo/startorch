r"""Contain the datasets of causal inference."""

from __future__ import annotations

__all__ = [
    "BiasedClassification",
    "InstrumentalVariable",
    "TreatmentEffect",
]

from startorch.datasets.causal.fairness import BiasedClassification
from startorch.datasets.causal.instrument import InstrumentalVariable
from startorch.datasets.causal.treatment import TreatmentEffect
