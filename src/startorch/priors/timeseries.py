r"""Contain the prior over time series."""

from __future__ import annotations

__all__ = ["TimeSeriesPrior"]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch.core.expr import Ref
from startorch.core.model import Model
from startorch.core.stream import Stream
from startorch.laws import Normal
from startorch.ops import SineWave
from startorch.priors.base import Prior
from startorch.priors.utils import draw_int, draw_uniform, validate_bounds
from startorch.processes import Arange, AutoRegressive

if TYPE_CHECKING:
    from collections.abc import Sequence

# the sum of the absolute values of the coefficients of the recurrence,
# which is stationary if it is lower than 1
_MAX_PERSISTENCE = 0.9


class TimeSeriesPrior(Prior):
    r"""Implement a prior over univariate time series: a linear trend, a
    seasonality, an autoregressive recurrence and an observation noise.

    A task returns ``'value'``, their sum, and has the latent variables
    ``'trend'``, ``'season'`` and ``'recurrence'``.

    Args:
        max_order: The maximum order of the recurrence, at least 1.
        period: The bounds of the period of the seasonality, in steps.
        amplitude: The bounds of the amplitude of the seasonality.
        trend_std: The standard deviation of the slope of the trend.
        noise_std: The bounds of the standard deviations of the noises of
            the recurrence and of the observation, greater than 0.

    Raises:
        TypeError: if an argument has an incorrect type.
        ValueError: if bounds are not valid, ``max_order`` is lower than
            1 or ``trend_std`` is negative or not finite.

    Example usage:

    ```pycon

    >>> from startorch.priors import TimeSeriesPrior
    >>> task = TimeSeriesPrior().sample(seed=12)
    >>> sorted(task.sample(4, sizes={"time": 32}, rng=0, keep="all"))
    ['recurrence', 'season', 'trend', 'value']

    ```
    """

    def __init__(
        self,
        *,
        max_order: int = 2,
        period: Sequence[float] = (4.0, 64.0),
        amplitude: Sequence[float] = (0.0, 2.0),
        trend_std: float = 0.01,
        noise_std: Sequence[float] = (0.05, 0.5),
    ) -> None:
        super().__init__()
        validate_int(max_order, name="max_order")
        validate_ge(max_order, 1, name="max_order")
        validate_finite(trend_std, name="trend_std")
        validate_ge(trend_std, 0, name="trend_std")
        self._max_order = int(max_order)
        self._period = validate_bounds(period, low=1.0, name="period")
        self._amplitude = validate_bounds(amplitude, low=0.0, name="amplitude")
        self._trend_std = float(trend_std)
        self._noise_std = validate_bounds(noise_std, low=0.0, name="noise_std")
        validate_gt(self._noise_std[0], 0, name="noise_std")

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "max_order": self._max_order,
            "period": self._period,
            "amplitude": self._amplitude,
            "trend_std": self._trend_std,
            "noise_std": self._noise_std,
        }

    @override
    def sample(self, *, seed: int) -> Model:
        generator = Stream(seed).child("prior").torch("cpu")
        slope = self._trend_std * torch.randn((), generator=generator, device="cpu").item()
        order = draw_int(1, self._max_order, generator)
        weights = [draw_uniform(-1.0, 1.0, generator) for _ in range(order)]
        scale = _MAX_PERSISTENCE / max(1.0, sum(abs(weight) for weight in weights))
        variables = {
            "trend": Arange() * slope,
            "season": SineWave()(
                Arange(),
                1.0 / draw_uniform(*self._period, generator),
                draw_uniform(-3.141592653589793, 3.141592653589793, generator),
                draw_uniform(*self._amplitude, generator),
            ),
            "recurrence": AutoRegressive(
                [weight * scale for weight in weights],
                noise=Normal(std=draw_uniform(*self._noise_std, generator)),
            ),
            "value": Normal(
                mean=Ref("trend") + Ref("season") + Ref("recurrence"),
                std=draw_uniform(*self._noise_std, generator),
            ),
        }
        return Model(variables, outputs=["value"])
