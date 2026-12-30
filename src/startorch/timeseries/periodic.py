r"""Implement a time series generator to generate periodic time series
from a regular time series generator."""

from __future__ import annotations

__all__ = ["PeriodicTimeSeriesGenerator"]

import math
from typing import TYPE_CHECKING

from batchtensor.nested import repeat_along_seq, slice_along_seq

from startorch.tensor.base import (
    TensorGenerator,
)
from startorch.timeseries.base import (
    BaseTimeSeriesGenerator,
)
from startorch.utils.validation import check_integer_ge

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch


class PeriodicTimeSeriesGenerator(BaseTimeSeriesGenerator):
    r"""Implement a time series generator to generate periodic time
    series from a regular time series generator.

    Args:
        timeseries: A time series generator or its
            configuration that is used to generate the periodic
            pattern.
        period: The period length sampler or its
            configuration. This sampler is used to sample the period
            length at each batch.

    Example usage:

    ```pycon

    >>> from startorch.timeseries import Periodic, SequenceTimeSeries
    >>> from startorch.tensor import Uniform
    >>> from startorch.tensor import Integer
    >>> generator = Periodic(
    ...     SequenceTimeSeries({"value": Uniform(), "time": Uniform()}),
    ...     period=Integer(2, 5),
    ... )
    >>> generator
    PeriodicTimeSeriesGenerator(
      (timeseries): SequenceTimeSeriesGenerator(
          (generators): {
              (value): Uniform(low=0.0, high=1.0)
              (time): Uniform(low=0.0, high=1.0)
            }
        )
      (period): Integer(low=2, high=5)
    )
    >>> generator.generate(seq_len=10, batch_size=2)
    {'value': tensor([[...]]), 'time': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        timeseries: BaseTimeSeriesGenerator | dict,
        period: TensorGenerator | dict,
    ) -> None:
        super().__init__()
        self._timeseries = BaseTimeSeriesGenerator.resolve(timeseries)
        self._period = TensorGenerator.resolve(period)

    def generate(
        self, seq_len: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        r"""Generate a batch of periodic time series.

        Args:
            seq_len: The sequence length.
            batch_size: The batch size.
            rng: An optional random number generator.

        Returns:
            A batch of time series, where each value has shape ``(batch_size, seq_len, *)``.

        Raises:
            RuntimeError: if the sampled period is lower than 1.
        """
        period = int(self._period.generate((1,), rng=rng).item())
        check_integer_ge(period, low=1, name="period")
        data = self._timeseries.generate(seq_len=period, batch_size=batch_size, rng=rng)
        data = repeat_along_seq(data, math.ceil(seq_len / period))
        return slice_along_seq(data, stop=seq_len)
