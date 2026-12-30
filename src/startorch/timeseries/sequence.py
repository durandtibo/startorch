r"""Contain the implementation of a time series generator that generates
time series with tensor generators."""

from __future__ import annotations

__all__ = ["SequenceTimeSeriesGenerator"]


from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator
from startorch.timeseries.base import BaseTimeSeriesGenerator

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping

    import torch


class SequenceTimeSeriesGenerator(BaseTimeSeriesGenerator):
    r"""Implement a time series generator that generates time series with
    tensor generators.

    Args:
        generators: The tensor generators or their
            configurations. Each one is called with the size
            ``(batch_size, seq_len, 1)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor import Uniform
    >>> from startorch.timeseries import SequenceTimeSeries
    >>> generator = SequenceTimeSeries({"value": Uniform(), "time": Uniform()})
    >>> generator
    SequenceTimeSeriesGenerator(
      (generators): {
          (value): Uniform(low=0.0, high=1.0)
          (time): Uniform(low=0.0, high=1.0)
        }
    )
    >>> generator.generate(seq_len=12, batch_size=4)
    {'value': tensor([[...]]), 'time': tensor([[...]])}

    ```
    """

    def __init__(self, generators: Mapping[str, TensorGenerator | dict]) -> None:
        super().__init__()
        self._generators = {
            key: TensorGenerator.resolve(generator) for key, generator in generators.items()
        }

    def generate(
        self, seq_len: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        return {
            key: generator.generate((batch_size, seq_len, 1), rng=rng)
            for key, generator in self._generators.items()
        }
