r"""Contain the datasets of reasoning tasks: problems on graphs, boolean
circuits and boolean formulas, with their solutions."""

from __future__ import annotations

__all__ = [
    "boolean_circuit",
    "graph_connectivity",
    "k_sat",
    "shortest_path",
    "topological_order",
]

from startorch.datasets.reasoning.circuits import boolean_circuit
from startorch.datasets.reasoning.graphs import (
    graph_connectivity,
    shortest_path,
    topological_order,
)
from startorch.datasets.reasoning.sat import k_sat
