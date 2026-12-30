r"""Contain the implementation of sequence generators that generates
periodic sequences."""

from __future__ import annotations

__all__ = ["PeriodicSequenceGenerator"]

import math
from typing import TYPE_CHECKING

from batchtensor.tensor import repeat_along_seq, slice_along_seq

from startorch.periodic.sequence.base import BasePeriodicSequenceGenerator
from startorch.sequence.base import (
    BaseSequenceGenerator,
)
from startorch.tensor.base import (
    BaseTensorGenerator,
)
from startorch.utils.validation import check_integer_ge

if TYPE_CHECKING:
    import torch


class PeriodicSequenceGenerator(BaseSequenceGenerator):
    r"""Implement a sequence generator to generate periodic sequence from
    a regular sequence generator.

    Args:
        sequence: A sequence generator or its configuration
            that is used to generate the periodic pattern.
        period: The period length sampler or its
            configuration. This sampler is used to sample the period
            length at each batch.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Periodic, RandUniform
    >>> from startorch.tensor import RandInt
    >>> generator = Periodic(sequence=RandUniform(), period=RandInt(2, 5))
    >>> generator
    PeriodicSequenceGenerator(
      (sequence): RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))
      (period): RandIntTensorGenerator(low=2, high=5)
    )
    >>> generator.generate(seq_len=10, batch_size=2)
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        sequence: BaseSequenceGenerator | BasePeriodicSequenceGenerator | dict,
        period: BaseTensorGenerator | dict,
    ) -> None:
        super().__init__()
        self._sequence = (
            sequence
            if isinstance(sequence, BasePeriodicSequenceGenerator)
            else BaseSequenceGenerator.resolve(sequence)
        )
        self._period = BaseTensorGenerator.resolve(period)

    def generate(
        self, seq_len: int, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        r"""Generate a batch of periodic sequences.

        Args:
            seq_len: The sequence length.
            batch_size: The batch size.
            rng: An optional random number generator.

        Returns:
            A batch of sequences of shape ``(batch_size, seq_len, *)``.

        Raises:
            RuntimeError: if the sampled period is lower than 1.
        """
        period = int(self._period.generate((1,), rng=rng).item())
        check_integer_ge(period, low=1, name="period")
        if isinstance(self._sequence, BasePeriodicSequenceGenerator):
            return self._sequence.generate(
                seq_len=seq_len, period=period, batch_size=batch_size, rng=rng
            )
        sequence = self._sequence.generate(seq_len=period, batch_size=batch_size, rng=rng)
        sequence = repeat_along_seq(sequence, math.ceil(seq_len / period))
        return slice_along_seq(sequence, stop=seq_len)
