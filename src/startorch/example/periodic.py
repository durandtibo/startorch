r"""Contain the example generator of periodic time series."""

from __future__ import annotations

__all__ = ["Periodic"]

from typing import TYPE_CHECKING

from startorch import constants as ct
from startorch.core.generator import Generator, generate_batch
from startorch.core.rng import split
from startorch.tensor.base import resolve_int, sample_int
from startorch.utils.periodic import repeat_to_length

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Periodic(Generator):
    r"""Implement an example generator that repeats over time one period of
    a time series.

    The period is drawn once per call and shared by the whole batch.
    A batch with a padding ``mask`` cannot be repeated: the repetition
    would put real steps after padding steps.

    ``generate`` needs a ``size`` with at least 2 dimensions.

    Args:
        generator: A time series generator or its configuration.
        period: The period: an integer, a tensor generator or its
            configuration.

    Raises:
        TypeError: if ``generator`` is not an example generator or
            ``period`` does not give a tensor generator.
        ValueError: if the period is not an integer or is lower than 1,
            or if the batch of ``generator`` has a ``mask``.

    Example usage:

    ```pycon

    >>> from startorch.example import Fields, Periodic
    >>> from startorch.tensor import Uniform
    >>> generator = Periodic(Fields({"value": Uniform()}), period=3)
    >>> generator.generate((2, 7))
    {'value': tensor([[...]])}

    ```
    """

    min_ndim = 2

    def __init__(self, generator: Generator | dict, period: Generator | dict | int) -> None:
        super().__init__()
        self._generator = Generator.resolve_batch(generator)
        self._period = resolve_int(period, "period", low=1)
        self.keys = self._generator.keys or ()
        if ct.MASK in self.keys:
            msg = f"A batch with a padding mask cannot be repeated (it has the key {ct.MASK!r})"
            raise ValueError(msg)

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        streams = split(rng, ["period", "generator"])
        period = sample_int(self._period, streams["period"], name="period", low=1)
        data = generate_batch(
            self._generator, (size[0], period, *size[2:]), rng=streams["generator"]
        )
        return {key: repeat_to_length(value, size[1]) for key, value in data.items()}
