r"""Contain the tensor generator of the Exponential distribution."""

from __future__ import annotations

__all__ = ["Exponential"]

from typing import TYPE_CHECKING

from startorch.random import exponential
from startorch.tensor.base import TensorGenerator, resolve_bounds, resolve_parameter, sample_float

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Exponential(TensorGenerator):
    r"""Implement a tensor generator that samples values from an Exponential distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        rate: The rate, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        ValueError: if ``rate`` is not finite or not greater than 0, or if the
            bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Exponential
    >>> generator = Exponential(rate=1.0, max_value=5.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        rate: TensorGenerator | dict | float = 1.0,
        *,
        min_value: TensorGenerator | dict | float | None = None,
        max_value: TensorGenerator | dict | float | None = None,
    ) -> None:
        super().__init__()
        self._rate = resolve_parameter(rate, "rate", positive=True)
        self._min_value, self._max_value = resolve_bounds(min_value, max_value)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        rate = sample_float(self._rate, size, rng)
        return exponential(
            rate,
            min_value=sample_float(self._min_value, size, rng),
            max_value=sample_float(self._max_value, size, rng),
            rng=rng,
        )
