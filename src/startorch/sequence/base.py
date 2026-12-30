r"""Contain the base class to implement a sequence generator."""

from __future__ import annotations

__all__ = [
    "BaseSequenceGenerator",
]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    import torch


class BaseSequenceGenerator(Configurable):
    r"""Define the base class to generate sequences.

    A child class has to implement the ``generate`` method.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.sequence import RandUniform
    >>> generator = RandUniform()
    >>> generator
    RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
    >>> generator.generate(seq_len=12, batch_size=4)
    tensor([[...]])

    ```
    """

    @abstractmethod
    def generate(
        self, seq_len: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        r"""Generate a batch of sequences.

        All the sequences in the batch must have the same length.

        Args:
            seq_len: The sequence length.
            batch_size: The batch size.
            rng: An optional random number generator.

        Returns:
            A batch of sequences. The data in the batch are
                represented as a ``torch.Tensor`` of shape
                ``(batch_size, sequence_length, *)`` where `*` means
                any number of dimensions.

        Example usage:

        ```pycon
        >>> import torch
        >>> from startorch.sequence import RandUniform
        >>> generator = RandUniform()
        >>> generator.generate(seq_len=12, batch_size=4)
        tensor([[...]])

        ```
        """
