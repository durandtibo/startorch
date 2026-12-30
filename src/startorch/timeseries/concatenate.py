r"""Contain the implementation of time series generator that
concatenates the outputs of multiple time series generators."""

from __future__ import annotations

__all__ = ["ConcatenateTimeSeriesGenerator"]

from typing import TYPE_CHECKING

from startorch.timeseries.base import (
    BaseTimeSeriesGenerator,
)

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    import torch


class ConcatenateTimeSeriesGenerator(BaseTimeSeriesGenerator):
    r"""Implement a time series generator that concatenates the outputs
    of multiple time series generators.

    Note that the last value is used if there are duplicated keys.

    Args:
        generators: The time series generators or their configurations.

    TimeSeries usage:

    ```pycon

    >>> from startorch.timeseries import SequenceTimeSeriesGenerator, Concatenate
    >>> from startorch.sequence import RandInt, RandUniform
    >>> generator = Concatenate(
    ...     [
    ...         SequenceTimeSeriesGenerator(
    ...             generators={"value": RandUniform(), "time": RandUniform()},
    ...         ),
    ...         SequenceTimeSeriesGenerator(generators={"label": RandInt(0, 10)}),
    ...     ]
    ... )
    >>> generator
    ConcatenateTimeSeriesGenerator(
      (generators): (
          (0): SequenceTimeSeriesGenerator(
              (generators): {
                  (value): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
                  (time): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
                }
            )
          (1): SequenceTimeSeriesGenerator(
              (generators): {
                  (label): RandIntSequenceGenerator(low=0, high=10, feature_size=())
                }
            )
        )
    )
    >>> generator.generate(seq_len=10, batch_size=5)
    {'value': tensor([[...]]), 'time': tensor([[...]]), 'label': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        generators: Sequence[BaseTimeSeriesGenerator | dict],
    ) -> None:
        super().__init__()
        self._generators = [BaseTimeSeriesGenerator.resolve(generator) for generator in generators]

    def generate(
        self, seq_len: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        out = {}
        for generator in self._generators:
            out |= generator.generate(seq_len=seq_len, batch_size=batch_size, rng=rng)
        return out
