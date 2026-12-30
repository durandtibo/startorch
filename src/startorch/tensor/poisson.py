r"""Contain the tensor generator of the Poisson distribution."""

from __future__ import annotations

__all__ = ["Poisson"]

from typing import TYPE_CHECKING

from startorch.random import poisson
from startorch.tensor.base import TensorGenerator, sample_float, validate_constant
from startorch.utils.validation import validate_all_finite, validate_positive

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Poisson(TensorGenerator):
    r"""Implement a tensor generator that samples values from a Poisson
    distribution.

    Args:
        rate: The rate, greater than 0. It is a number, a tensor
            generator or the configuration of a tensor generator.

    Raises:
        ValueError: if ``rate`` is not finite or not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Poisson
    >>> generator = Poisson(rate=2.0)
    >>> generator
    Poisson(
      (rate): 2.0
    )
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(self, rate: TensorGenerator | dict | float = 1.0) -> None:
        super().__init__()
        self._rate = TensorGenerator.resolve(rate)
        validate_constant(self._rate, validate_positive, "rate")
        validate_constant(self._rate, validate_all_finite, "rate")

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        return poisson(sample_float(self._rate, size, rng), rng=rng)
