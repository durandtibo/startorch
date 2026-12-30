r"""Contain the generator of periodic sequences."""

from __future__ import annotations

__all__ = ["Periodic"]

import math
from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator, check_constant
from startorch.utils.validation import check_positive, check_sequence_size

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Periodic(TensorGenerator):
    r"""Implement a sequence generator that repeats over time one period
    of a generator.

    The period is drawn once per call and shared by the whole batch.

    Args:
        generator: A tensor generator, or its configuration, that
            creates one period: it is called with the size
            ``(batch_size, period, *)``.
        period: The period: an integer, a tensor generator or its
            configuration.

    Raises:
        ValueError: if the period is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Periodic
    >>> from startorch.tensor import Uniform
    >>> generator = Periodic(Uniform(), period=3)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        generator: TensorGenerator | dict | float,
        period: TensorGenerator | dict | int,
    ) -> None:
        super().__init__()
        self._generator = TensorGenerator.resolve(generator)
        self._period = TensorGenerator.resolve(period)
        check_constant(self._period, check_positive, "period")

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        check_sequence_size(size)
        period = self._period.generate((1,), rng=rng).long()
        check_positive(period, "period")
        period = int(period.item())
        values = self._generator.generate((size[0], period, *size[2:]), rng=rng)
        repeats = (1, math.ceil(size[1] / period), *(1,) * (len(size) - 2))
        return values.repeat(repeats)[:, : size[1]]
