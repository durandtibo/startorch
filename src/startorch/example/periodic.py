r"""Contain the example generator of periodic time series."""

from __future__ import annotations

from functools import partial

__all__ = ["Periodic"]

from typing import TYPE_CHECKING, ClassVar

from startorch.example.base import ExampleGenerator
from startorch.tensor.base import TensorGenerator, sample_int, validate_constant
from startorch.utils.periodic import repeat_to_length
from startorch.utils.validation import validate_integer

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Periodic(ExampleGenerator):
    r"""Implement an example generator that repeats over time one period of
    a time series.

    The period is drawn once per call and shared by the whole batch.

    ``generate`` needs a ``size`` with at least 2 dimensions.

    Args:
        generator: A time series generator or its configuration.
        period: The period: an integer, a tensor generator or its
            configuration.

    Raises:
        ValueError: if the period is not an integer or is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.example import Fields, Periodic
    >>> from startorch.tensor import Uniform
    >>> generator = Periodic(Fields({"value": Uniform()}), period=3)
    >>> generator.generate((2, 7))
    {'value': tensor([[...]])}

    ```
    """

    _min_ndim: ClassVar[int] = 2

    def __init__(
        self, generator: ExampleGenerator | dict, period: TensorGenerator | dict | int
    ) -> None:
        super().__init__()
        self._generator = ExampleGenerator.resolve(generator)
        self._period = TensorGenerator.resolve(period)
        validate_constant(self._period, partial(validate_integer, low=1), "period")

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        period = sample_int(self._period, rng, name="period", low=1)
        data = self._generator.generate((size[0], period, *size[2:]), rng=rng)
        return {key: repeat_to_length(value, size[1]) for key, value in data.items()}
