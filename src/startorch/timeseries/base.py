r"""Contain the base class to implement a time series generator."""

from __future__ import annotations

__all__ = [
    "BaseTimeSeriesGenerator",
]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch


class BaseTimeSeriesGenerator(Configurable):
    r"""Define the base class to implement a time series generator.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.sequence import RandUniform
    >>> from startorch.timeseries import SequenceTimeSeriesGenerator
    >>> generator = SequenceTimeSeriesGenerator({"value": RandUniform(), "time": RandUniform()})
    >>> generator
    SequenceTimeSeriesGenerator(
      (generators): {
          (value): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
          (time): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
        }
    )
    >>> generator.generate(seq_len=12, batch_size=4)
    {'value': tensor([[...]]), 'time': tensor([[...]])}

    ```
    """

    @abstractmethod
    def generate(
        self, seq_len: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        r"""Generate a time series.

        Args:
            seq_len: The sequence length.
            batch_size: The batch size.
            rng: An optional random number generator.

        Returns:
            A batch of time series.

        Example usage:

        ```pycon
        >>> import torch
        >>> from startorch.sequence import RandUniform
        >>> from startorch.timeseries import SequenceTimeSeriesGenerator
        >>> generator = SequenceTimeSeriesGenerator({"value": RandUniform(), "time": RandUniform()})
        >>> generator.generate(seq_len=12, batch_size=4)
        {'value': tensor([[...]]), 'time': tensor([[...]])}

        ```
        """
