r"""Contain the example generators: they create batches of examples as
dictionaries of tensors.

The datasets are in the sub-packages ``tabular``, ``task`` and
``timeseries``.
"""

from __future__ import annotations

__all__ = ["tabular", "task", "timeseries"]

from startorch.example import tabular, task, timeseries
