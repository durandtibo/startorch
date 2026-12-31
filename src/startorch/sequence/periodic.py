r"""Contain the generator of periodic sequences."""

from __future__ import annotations

__all__ = ["Periodic"]

from typing import TYPE_CHECKING

from startorch.core.rng import split
from startorch.sequence.base import SequenceGenerator
from startorch.tensor.base import TensorGenerator, resolve_int, sample_int
from startorch.utils.periodic import repeat_to_length

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Periodic(SequenceGenerator):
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
        TypeError: if ``generator`` or ``period`` does not give a tensor
            generator.
        ValueError: if the period is not an integer or is lower than 1.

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
        self._period = resolve_int(period, "period", low=1)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        streams = split(rng, ["period", "generator"])
        period = sample_int(self._period, streams["period"], name="period", low=1)
        values = self._generator.generate((size[0], period, *size[2:]), rng=streams["generator"])
        return repeat_to_length(values, size[1])
