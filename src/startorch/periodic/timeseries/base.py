r"""Contain the base class to implement a periodic time series
generator."""

from __future__ import annotations

__all__ = [
    "BasePeriodicTimeSeriesGenerator",
]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch


class BasePeriodicTimeSeriesGenerator(Configurable):
    r"""Define the base class to generate periodic time series.

    A child class has to implement the ``generate`` method.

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
          (generators): {
              (value): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
              (time): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
            }
        )
    )
    >>> generator.generate(seq_len=12, period=4, batch_size=4)
    {'value': tensor([[...]]), 'time': tensor([[...]])}

    ```
    """

    @abstractmethod
    def generate(
        self, seq_len: int, period: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        r"""Generate a batch of periodic time series.

        All the time series in the batch have the same length.

        Args:
            seq_len: The sequence length.
            period: The period.
            batch_size: The batch size.
            rng: An optional random number generator.

        Returns:
            A batch of periodic time series.

        Example usage:

        ```pycon
        >>> from startorch.periodic.timeseries import Repeat
        >>> from startorch.timeseries import SequenceTimeSeriesGenerator
        >>> from startorch.sequence import RandUniform
        >>> generator = Repeat(
        ...     SequenceTimeSeriesGenerator({"value": RandUniform(), "time": RandUniform()})
        ... )
        >>> generator.generate(seq_len=12, period=4, batch_size=4)
        {'value': tensor([[...]]), 'time': tensor([[...]])}

        ```
        """
