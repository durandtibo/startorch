r"""Contain the Mackey-Glass delay differential equation."""

from __future__ import annotations

__all__ = ["MackeyGlass"]

from typing import TYPE_CHECKING, ClassVar

from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Uniform
from startorch.ops import Select
from startorch.processes import Scan, lags, prev
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class MackeyGlass(DatasetModel):
    r"""Implement the Mackey-Glass series, a chaotic delay differential
    equation and a usual benchmark of forecasting.

    ``dx/dt = beta x(t - tau) / (1 + x(t - tau) ** exponent) - gamma x(t)``
    is integrated with the Euler method of time step ``dt``. The values
    before the start are constant, uniform in ``[0.5, 1.5)`` for each
    series, and the first ``warmup`` steps are discarded. The key
    ``value`` has the shape ``(num_examples, length)``.

    Args:
        beta: The production rate, greater than 0.
        gamma: The decay rate, greater than 0.
        exponent: The exponent, greater than 0.
        tau: The delay in time, at least ``dt``. It is rounded to a
            whole number of steps. The series is chaotic above 16.8 with
            the other default values.
        dt: The time between two steps, greater than 0.
        warmup: The number of steps computed and discarded before the
            output.
        noise_std: The standard deviation of the observation noise.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not valid, or at sampling if the
            values diverge.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import MackeyGlass
    >>> MackeyGlass().sample(2, sizes={"time": 5}, rng=1)["value"].shape
    torch.Size([2, 5])

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.VALUE: "target"}

    def __init__(
        self,
        *,
        beta: float = 0.2,
        gamma: float = 0.1,
        exponent: float = 10.0,
        tau: float = 17.0,
        dt: float = 1.0,
        warmup: int = 500,
        noise_std: float = 0.0,
    ) -> None:
        args = {"beta": beta, "gamma": gamma, "exponent": exponent, "tau": tau, "dt": dt}
        for name, value in args.items():
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        validate_ge(tau, dt, name="tau")
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        super().__init__(
            **{name: float(value) for name, value in args.items()},
            warmup=int(warmup),
            noise_std=validate_noise_std(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        beta, gamma, dt = self._args["beta"], self._args["gamma"], self._args["dt"]
        delay = round(self._args["tau"] / dt)
        # the oldest of the last ``delay`` values
        delayed = Select(delay - 1)(lags("x", delay))
        production = beta * delayed / (1.0 + delayed ** self._args["exponent"])
        variables = {
            "start": Uniform(0.5, 1.5),
            "series": Scan(
                init={"x": Ref("start")},
                step={"x": prev("x") + dt * (production - gamma * prev("x"))},
                output="x",
                warmup=self._args["warmup"],
            ),
            ct.VALUE: add_noise(Ref("series"), self._args["noise_std"]),
        }
        return variables, [ct.VALUE]
