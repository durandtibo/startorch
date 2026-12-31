r"""Contain the generator of Wiener processes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge

__all__ = ["Wiener"]

import torch

from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Wiener(Generator):
    r"""Implement a sequence generator of Wiener processes.

    Each feature is an independent process that starts at 0.

    Args:
        std: The standard deviation of each increment.

    Raises:
        TypeError: if ``std`` is not a number.
        ValueError: if ``std`` is negative or not finite.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Wiener
    >>> generator = Wiener()
    >>> generator
    Wiener(std=1.0)
    >>> generator.generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(self, std: float = 1.0) -> None:
        super().__init__()
        validate_finite(std, name="std")
        validate_ge(std, 0, name="std")
        self._std = float(std)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        increments = torch.randn(size, generator=stream.torch(device), device=device)
        increments = increments.mul(self._std)
        increments[:, :1] = 0
        return increments.cumsum(dim=1)
