r"""Contain a periodic time series generator that generates periodic
time series by using a ``BaseTimeSeriesGenerator`` object and repeating
the generated time series."""

from __future__ import annotations

__all__ = ["RepeatPeriodicTimeSeriesGenerator"]

import math
from typing import TYPE_CHECKING

from batchtensor.nested import repeat_along_seq, slice_along_seq
from coola.formatting.structure import str_indent, str_mapping

from startorch.periodic.timeseries import BasePeriodicTimeSeriesGenerator
from startorch.timeseries import BaseTimeSeriesGenerator, setup_timeseries_generator
from startorch.utils.validation import check_integer_ge

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch


class RepeatPeriodicTimeSeriesGenerator(BasePeriodicTimeSeriesGenerator):
    r"""Implement a class to generate periodic sequences by using a
    ``BaseTimeSeriesGenerator`` object and repeating the generated
    sequence.

    Args:
        generator: A sequence generator or its configuration.

    Example usage:

    ```pycon

    >>> from startorch.periodic.timeseries import Repeat
    >>> from startorch.timeseries import SequenceTimeSeriesGenerator
    >>> from startorch.sequence import RandUniform
    >>> generator = Repeat(
    ...     SequenceTimeSeriesGenerator({"value": RandUniform(), "time": RandUniform()})
    ... )
    >>> generator
    RepeatPeriodicTimeSeriesGenerator(
      (generator): SequenceTimeSeriesGenerator(
          (value): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
          (time): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
        )
    )
    >>> generator.generate(seq_len=12, period=4, batch_size=4)
    {'value': tensor([[...]]), 'time': tensor([[...]])}

    ```
    """

    def __init__(self, generator: BaseTimeSeriesGenerator | dict) -> None:
        super().__init__()
        self._generator = setup_timeseries_generator(generator)

    def __repr__(self) -> str:
        args = str_indent(str_mapping({"generator": self._generator}))
        return f"{self.__class__.__qualname__}(\n  {args}\n)"

    def generate(
        self, seq_len: int, period: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        r"""Generate a batch of periodic time series.

        Args:
            seq_len: The sequence length.
            period: The period.
            batch_size: The batch size.
            rng: An optional random number generator.

        Returns:
            A batch of time series, where each value has shape ``(batch_size, seq_len, *)``.

        Raises:
            RuntimeError: if the period is lower than 1.
        """
        check_integer_ge(period, low=1, name="period")
        data = self._generator.generate(seq_len=period, batch_size=batch_size, rng=rng)
        data = repeat_along_seq(data, math.ceil(seq_len / period))
        return slice_along_seq(data, stop=seq_len)
