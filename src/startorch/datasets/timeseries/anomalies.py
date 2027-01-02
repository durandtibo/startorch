r"""Contain the dataset of time series with labelled anomalies."""

from __future__ import annotations

__all__ = ["AnomalyLabels", "InjectAnomalies", "TimeSeriesAnomalies"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_ge, validate_int, validate_range
from typing_extensions import override

from startorch import constants as ct
from startorch.core.op import Op
from startorch.core.var import Var
from startorch.datasets.base import DatasetModel
from startorch.laws import Bernoulli, Integer, Uniform
from startorch.processes import Arma

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# the labels of the steps, 0 is normal
_SPIKE, _SHIFT, _DRIFT, _STUCK = 1, 2, 3, 4


class AnomalyLabels(Op):
    r"""Implement the operation that labels the steps of one anomaly per
    series.

    The inputs are the series, whose number of steps is used, then,
    repeated over time, the kind of the anomaly of each series, in
    ``[0, 4]``, and a value in ``[0, 1)`` that gives its first step. A spike
    (1) is one step, a level shift (2) and a drift (3) last until the
    end, and a stuck sensor (4) lasts ``duration`` steps. 0 means no
    anomaly.

    Args:
        duration: The number of steps of a stuck sensor.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.anomalies import AnomalyLabels
    >>> kind, position = torch.full((1, 4), 4), torch.full((1, 4), 0.5)
    >>> AnomalyLabels(duration=2).apply(torch.zeros(1, 4), kind, position)
    tensor([[0, 0, 4, 4]])

    ```
    """

    num_inputs: ClassVar[int | None] = 3

    def __init__(self, *, duration: int) -> None:
        super().__init__()
        self._duration = duration

    @property
    @override
    def axis(self) -> str | None:
        return "time"

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        _, kind, position = inputs
        length = kind.shape[1]
        steps = torch.arange(length, device=kind.device)
        start = (position * length).long()
        end = torch.where(kind == _SPIKE, start + 1, length)
        end = torch.where(kind == _STUCK, start + self._duration, end)
        return torch.where((steps >= start) & (steps < end), kind.long(), 0)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("int", (), categories=5)


class InjectAnomalies(Op):
    r"""Implement the operation that adds the anomalies to series.

    The inputs are the clean series, the labels of the steps, see
    ``AnomalyLabels``, and, repeated over time, a value in ``[0, 1)``
    whose side of 0.5 gives the direction of the anomaly.

    Args:
        magnitude: The size of a spike and of a level shift, and the
            change of a drift after ``duration`` steps.
        duration: The number of steps of the change of ``magnitude`` of a
            drift.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.anomalies import InjectAnomalies
    >>> InjectAnomalies(magnitude=5.0, duration=2).apply(
    ...     torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([[0, 2, 2]]), torch.ones(1, 3)
    ... )
    tensor([[1., 7., 8.]])

    ```
    """

    num_inputs: ClassVar[int | None] = 3

    def __init__(self, *, magnitude: float, duration: int) -> None:
        super().__init__()
        self._magnitude = magnitude
        self._duration = duration

    @property
    @override
    def axis(self) -> str | None:
        return "time"

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        values, labels, side = inputs
        if not values.shape[1]:
            return values.clone()
        change = torch.where(side < 0.5, -self._magnitude, self._magnitude).to(values.dtype)
        jump = (labels == _SPIKE) | (labels == _SHIFT)
        drift = labels == _DRIFT
        ramp = drift.cumsum(dim=1).to(values.dtype) / self._duration
        output = values + change * (jump.to(values.dtype) + ramp * drift)
        # a stuck sensor repeats the value of its first step
        stuck = labels == _STUCK
        first = stuck.long().argmax(dim=1, keepdim=True)
        return torch.where(stuck, values.gather(1, first), output)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float")


class TimeSeriesAnomalies(DatasetModel):
    r"""Implement time series with labelled anomalies.

    A series is an AR(1) process. With the probability ``rate``, it has
    one anomaly, of a uniform kind: a spike (1), a level shift (2), a
    drift (3) or a stuck sensor (4), that starts at a uniform step. The
    batch has the keys ``value`` and ``target``, the label of each step,
    0 for the normal steps.

    Args:
        rate: The probability that a series has an anomaly, in
            ``[0, 1]``.
        magnitude: The size of the anomalies, finite and non-negative.
        duration: The number of steps of a stuck sensor, and of the
            change of ``magnitude`` of a drift, at least 1.
        coefficient: The coefficient of the AR(1) process, in
            ``[-1, 1]``.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import TimeSeriesAnomalies
    >>> TimeSeriesAnomalies().sample(2, sizes={"time": 50}, rng=1)["target"].shape
    torch.Size([2, 50])

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.VALUE: "input", ct.TARGET: "target"}

    def __init__(
        self,
        *,
        rate: float = 0.5,
        magnitude: float = 5.0,
        duration: int = 10,
        coefficient: float = 0.8,
    ) -> None:
        validate_finite(rate, name="rate")
        validate_range(rate, 0.0, 1.0, name="rate")
        validate_finite(magnitude, name="magnitude")
        validate_ge(magnitude, 0, name="magnitude")
        validate_int(duration, name="duration")
        validate_ge(duration, 1, name="duration")
        validate_finite(coefficient, name="coefficient")
        validate_range(coefficient, -1.0, 1.0, name="coefficient")
        super().__init__(
            rate=float(rate),
            magnitude=float(magnitude),
            duration=int(duration),
            coefficient=float(coefficient),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        duration = self._args["duration"]
        inject = InjectAnomalies(magnitude=self._args["magnitude"], duration=duration)
        variables = {
            "clean": Arma(ar=[self._args["coefficient"]]),
            "kind": Bernoulli(self._args["rate"]) * (1 + Integer(0, 4)),
            "position": Uniform(),
            "side": Uniform(),
            ct.TARGET: AnomalyLabels(duration=duration)("clean", "kind", "position"),
            ct.VALUE: inject("clean", ct.TARGET, "side"),
        }
        return variables, [ct.VALUE, ct.TARGET]
