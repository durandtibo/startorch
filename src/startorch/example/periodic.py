r"""Contain the example generator of periodic time series."""

from __future__ import annotations

__all__ = ["Periodic"]

import math
from typing import TYPE_CHECKING

from batchtensor.nested import repeat_along_seq, slice_along_seq

from startorch.example.base import ExampleGenerator
from startorch.tensor.base import TensorGenerator, check_constant
from startorch.utils.validation import check_positive, check_sequence_size

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Periodic(ExampleGenerator):
    r"""Implement an example generator that repeats over time one period of
    a time series.

    The period is drawn once per call and shared by the whole batch.

    Args:
        generator: A time series generator or its configuration.
        period: The period: an integer, a tensor generator or its
            configuration.

    Raises:
        ValueError: if the period is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.example import Fields, Periodic
    >>> from startorch.tensor import Uniform
    >>> generator = Periodic(Fields({"value": Uniform()}), period=3)
    >>> generator.generate((2, 7))
    {'value': tensor([[...]])}

    ```
    """

    def __init__(
        self, generator: ExampleGenerator | dict, period: TensorGenerator | dict | int
    ) -> None:
        super().__init__()
        self._generator = ExampleGenerator.resolve(generator)
        self._period = TensorGenerator.resolve(period)
        check_constant(self._period, check_positive, "period")

    def generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        check_sequence_size(size)
        period = self._period.generate((1,), rng=rng).long()
        check_positive(period, "period")
        period = int(period.item())
        data = self._generator.generate((size[0], period, *size[2:]), rng=rng)
        data = repeat_along_seq(data, math.ceil(size[1] / period))
        return slice_along_seq(data, stop=size[1])
