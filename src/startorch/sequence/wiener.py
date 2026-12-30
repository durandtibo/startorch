r"""Contain the generator of Wiener processes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge

__all__ = ["Wiener"]

import math

import torch

from startorch.tensor.base import TensorGenerator
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import validate_sequence_size

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class Wiener(TensorGenerator):
    r"""Implement a sequence generator of Wiener processes.

    Each feature is an independent process that starts at 0.

    Args:
        step_size: The variance of each increment.

    Raises:
        ValueError: if ``step_size`` is negative or not finite.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Wiener
    >>> generator = Wiener()
    >>> generator
    Wiener(
      (step_size): 1.0
    )
    >>> generator.generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """

    def __init__(self, step_size: float = 1.0) -> None:
        super().__init__()
        validate_finite(step_size, name="step_size")
        validate_ge(step_size, 0, name="step_size")
        self._step_size = float(step_size)

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        validate_sequence_size(size)
        increments = torch.randn(size, generator=rng, device=get_generator_device(rng))
        increments = increments.mul(math.sqrt(self._step_size))
        increments[:, :1] = 0
        return increments.cumsum(dim=1)
