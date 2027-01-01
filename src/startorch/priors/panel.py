r"""Contain the prior over hierarchical panels of time series."""

from __future__ import annotations

__all__ = ["HierarchicalPanelPrior"]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_gt
from typing_extensions import override

from startorch.core.expr import Constant, Ref
from startorch.core.model import Model
from startorch.core.stream import Stream
from startorch.laws import Normal
from startorch.ops import Cumsum
from startorch.priors.base import Prior
from startorch.priors.utils import (
    draw_int,
    draw_uniform,
    validate_bounds,
    validate_int_bounds,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class HierarchicalPanelPrior(Prior):
    r"""Implement a prior over panels of related time series: each series
    has a level and a slope drawn around the ones of its panel.

    The value of the series ``i`` at the step ``t`` is
    ``level[i] + slope[i] * t`` plus a noise, and each example is one
    panel. A task returns ``'value'``, of shape
    ``(num_examples, time, num_series)``, and has the latent variables
    ``'panel_level'``, ``'panel_slope'``, ``'level'`` and ``'slope'``.

    Args:
        num_series: The bounds of the number of series of a panel.
        level_spread: The bounds of the standard deviation of the levels
            inside a panel, greater than 0.
        slope_std: The standard deviation of the slope of a panel and of
            the slopes around it, greater than 0.
        noise_std: The bounds of the standard deviation of the noise,
            greater than 0.

    Raises:
        TypeError: if an argument has an incorrect type.
        ValueError: if bounds are not valid or ``slope_std`` is not
            greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.priors import HierarchicalPanelPrior
    >>> task = HierarchicalPanelPrior(num_series=(3, 3)).sample(seed=1)
    >>> task.sample(4, sizes={"time": 10}, rng=1)["value"].shape
    torch.Size([4, 10, 3])

    ```
    """

    def __init__(
        self,
        *,
        num_series: Sequence[int] = (2, 20),
        level_spread: Sequence[float] = (0.1, 1.0),
        slope_std: float = 0.05,
        noise_std: Sequence[float] = (0.05, 0.5),
    ) -> None:
        super().__init__()
        self._num_series = validate_int_bounds(num_series, low=1, name="num_series")
        validate_gt(slope_std, 0, name="slope_std")
        self._slope_std = float(slope_std)
        self._level_spread = validate_bounds(level_spread, low=0.0, name="level_spread")
        validate_gt(self._level_spread[0], 0, name="level_spread")
        self._noise_std = validate_bounds(noise_std, low=0.0, name="noise_std")
        validate_gt(self._noise_std[0], 0, name="noise_std")

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "num_series": self._num_series,
            "level_spread": self._level_spread,
            "slope_std": self._slope_std,
            "noise_std": self._noise_std,
        }

    @override
    def sample(self, *, seed: int) -> Model:
        generator = Stream(seed).child("prior").torch("cpu")
        num_series = draw_int(*self._num_series, generator)
        spread = draw_uniform(*self._level_spread, generator)
        # the index of the step, from 0, broadcast over the series
        step = Cumsum()(Constant(torch.ones(1, device="cpu"), axes="time")) - 1
        variables = {
            "panel_level": Normal(),
            "panel_slope": Normal(std=self._slope_std),
            "level": Normal(mean=Ref("panel_level"), std=spread, shape=(num_series,)),
            "slope": Normal(mean=Ref("panel_slope"), std=self._slope_std, shape=(num_series,)),
            "value": Normal(
                mean=Ref("level") + Ref("slope") * step,
                std=draw_uniform(*self._noise_std, generator),
                shape=(num_series,),
            ),
        }
        return Model(variables, outputs=["value"])
