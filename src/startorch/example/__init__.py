r"""Contain the example generators: they create batches of examples as
dictionaries of tensors.

``Graph`` creates the keys of a batch from a graph of variables. The
datasets are in the sub-packages ``tabular``, ``task`` and
``timeseries``.
"""

from __future__ import annotations

__all__ = ["Graph", "Node", "tabular", "task", "timeseries"]

from startorch.example import tabular, task, timeseries
from startorch.example.graph import Graph, Node
