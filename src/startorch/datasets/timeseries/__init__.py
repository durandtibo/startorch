r"""Contain the time series datasets."""

from __future__ import annotations

__all__ = [
    "SIR",
    "ChangePoints",
    "LinearGaussianStateSpace",
    "Lorenz",
    "LotkaVolterra",
    "RegimeSwitching",
    "VectorAutoRegressive",
]

from startorch.datasets.timeseries.change_points import ChangePoints
from startorch.datasets.timeseries.lorenz import Lorenz
from startorch.datasets.timeseries.population import SIR, LotkaVolterra
from startorch.datasets.timeseries.regime import RegimeSwitching
from startorch.datasets.timeseries.state_space import LinearGaussianStateSpace
from startorch.datasets.timeseries.var import VectorAutoRegressive
