r"""Contain the generators of time series datasets."""

from __future__ import annotations

__all__ = [
    "ChangePoints",
    "Lorenz",
    "VectorAutoRegressive",
]

from startorch.example.timeseries.change_points import ChangePoints
from startorch.example.timeseries.lorenz import Lorenz
from startorch.example.timeseries.var import VectorAutoRegressive
