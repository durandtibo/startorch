r"""Contain the base class to implement a periodic sequence
generator."""

from __future__ import annotations

__all__ = [
    "BasePeriodicSequenceGenerator",
]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    import torch


class BasePeriodicSequenceGenerator(Configurable):
    r"""Define the base class to generate periodic sequences.

    A child class has to implement the ``generate`` method.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.periodic.sequence import Repeat
    >>> from startorch.sequence import RandUniform
    >>> generator = Repeat(RandUniform())
    >>> generator
    RepeatPeriodicSequenceGenerator(
      (generator): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
    )
    >>> generator.generate(seq_len=12, period=4, batch_size=4)
    tensor([[...]])

    ```
    """

    @abstractmethod
    def generate(
        self, seq_len: int, period: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        r"""Generate a batch of periodic sequences.

        All the sequences in the batch have the same length.

        Args:
            seq_len: The sequence length.
            period: The period.
            batch_size: The batch size.
            rng: An optional random number generator.

        Returns:
            A batch of sequences represented as a tensor of shape
                ``(batch_size, sequence_length, *)`` where `*` means
                any number of dimensions.

        Example usage:

        ```pycon
        >>> import torch
        >>> from startorch.periodic.sequence import Repeat
        >>> from startorch.sequence import RandUniform
        >>> generator = Repeat(RandUniform())
        >>> generator.generate(seq_len=12, period=4, batch_size=4)
        tensor([[...]])

        ```
        """
