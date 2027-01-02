r"""Contain the time series datasets."""

from __future__ import annotations

__all__ = [
    "change_points",
    "double_pendulum",
    "inventory",
    "irregular_series",
    "linear_gaussian_state_space",
    "lorenz",
    "lotka_volterra",
    "mackey_glass",
    "queue",
    "regime_switching",
    "retail_demand",
    "sir",
    "time_series_anomalies",
    "vector_auto_regressive",
]

from startorch.datasets.timeseries.anomalies import time_series_anomalies
from startorch.datasets.timeseries.change_points import change_points
from startorch.datasets.timeseries.irregular import irregular_series
from startorch.datasets.timeseries.lorenz import lorenz
from startorch.datasets.timeseries.mackey_glass import mackey_glass
from startorch.datasets.timeseries.operations import inventory, queue
from startorch.datasets.timeseries.pendulum import double_pendulum
from startorch.datasets.timeseries.population import lotka_volterra, sir
from startorch.datasets.timeseries.regime import regime_switching
from startorch.datasets.timeseries.retail import retail_demand
from startorch.datasets.timeseries.state_space import linear_gaussian_state_space
from startorch.datasets.timeseries.var import vector_auto_regressive
