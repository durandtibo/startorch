r"""Contain the generator of periodic time series."""

from __future__ import annotations

__all__ = ["Periodic"]

from typing import TYPE_CHECKING

from typing_extensions import override

from startorch import constants as ct
from startorch.core.domain import resolve
from startorch.core.field import add_time
from startorch.core.generator import Generator
from startorch.tensor.base import sample_int
from startorch.utils.data import map_data
from startorch.utils.domain import POSITIVE_INTEGER
from startorch.utils.periodic import repeat_to_length

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Data, Size


class Periodic(Generator):
    r"""Implement a generator that repeats over time one period of a time
    series.

    The period is drawn once per call and shared by the whole batch.

    A batch with a padding ``mask`` cannot be repeated: the repetition
    would put real steps after padding steps.

    ``generate`` needs a ``size`` with at least 2 dimensions.

    Args:
        generator: A time series generator of tensors or of batches, its
            configuration or a number.
        period: The period: an integer, a tensor generator or its
            configuration.

    Raises:
        TypeError: if ``generator`` is not a generator or ``period`` does
            not give a tensor generator.
        ValueError: if the period is not an integer or is lower than 1,
            or if the batch of ``generator`` has a ``mask``.

    Example usage:

    ```pycon

    >>> from startorch.compose import Periodic
    >>> from startorch.example import Graph
    >>> from startorch.tensor import Uniform
    >>> Periodic(Uniform(), period=3).generate((2, 7)).shape
    torch.Size([2, 7])
    >>> Periodic(Graph({"value": Uniform()}), period=3).generate((2, 7))
    {'value': tensor([[...]])}

    ```
    """

    min_ndim = 2

    def __init__(self, generator: Generator | dict | float, period: Generator | dict | int) -> None:
        super().__init__()
        self._generator = Generator.resolve(generator)
        self._period = resolve(period, "period", POSITIVE_INTEGER)
        if self._generator.keys is not None and ct.MASK in self._generator.keys:
            msg = f"A batch with a padding mask cannot be repeated (it has the key {ct.MASK!r})"
            raise ValueError(msg)
        self.spec = add_time(self._generator.spec, "Periodic")

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> Data:
        period = sample_int(
            self._period, stream.child("period"), name="period", domain=POSITIVE_INTEGER
        )
        data = self._generator.generate(
            (size[0], period, *size[2:]), rng=stream.child("generator"), device=device
        )
        return map_data(lambda value: repeat_to_length(value, size[1]), data)
