r"""Contain the tensor generator of the Poisson distribution."""

from __future__ import annotations

__all__ = ["Poisson"]

from typing import TYPE_CHECKING

from startorch.core.domain import resolve
from startorch.core.field import Field
from startorch.core.generator import Generator
from startorch.random import kernels
from startorch.random.domains import DOMAINS
from startorch.tensor.base import sample_checked_parameters

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Poisson(Generator):
    r"""Implement a tensor generator that samples values from a Poisson
    distribution.

    Args:
        rate: The rate, greater than 0. It is a number, a tensor
            generator or the configuration of a tensor generator.

    Raises:
        TypeError: if ``rate`` does not give a tensor generator.
        ValueError: if ``rate`` is not finite or not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Poisson
    >>> generator = Poisson(rate=2.0)
    >>> generator
    Poisson(rate=2.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    spec = Field("float", ())

    def __init__(self, rate: Generator | dict | float = 1.0) -> None:
        super().__init__()
        self._rate = resolve(rate, "rate", DOMAINS["poisson"]["rate"])

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        (rate,), values = sample_checked_parameters(
            size, stream, device, "poisson", {"rate": self._rate}
        )
        return kernels.poisson(size, rate, rng=values.torch(device))
