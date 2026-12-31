r"""Contain the combinators of generators: they work on any generator,
of tensors or of batches."""

from __future__ import annotations

__all__ = [
    "Choice",
    "Graph",
    "Map",
    "Merge",
    "Node",
    "Periodic",
    "Transform",
    "Union",
    "Vanilla",
    "VariableLength",
]

from startorch.compose.choice import Choice
from startorch.compose.graph import Graph, Node
from startorch.compose.map import Map
from startorch.compose.merge import Merge
from startorch.compose.periodic import Periodic
from startorch.compose.transform import Transform
from startorch.compose.union import Union
from startorch.compose.vanilla import Vanilla
from startorch.compose.variable import VariableLength
