r"""Contain the tensor generator of the Beta distribution."""

from __future__ import annotations

__all__ = ["Beta"]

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


class Beta(Generator):
    r"""Implement a tensor generator that samples values from a Beta
    distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The values are in ``[0, 1]``.

    Args:
        alpha: The first concentration, greater than 0.
        beta: The second concentration, greater than 0.

    Raises:
        TypeError: if ``alpha`` or ``beta`` does not give a tensor
            generator.
        ValueError: if a constant parameter is not finite or not greater
            than 0.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Beta
    >>> generator = Beta(alpha=2.0, beta=5.0)
    >>> generator
    Beta(alpha=2.0, beta=5.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    spec = Field("float", ())

    def __init__(
        self,
        alpha: Generator | dict | float = 1.0,
        beta: Generator | dict | float = 1.0,
    ) -> None:
        super().__init__()
        self._alpha = resolve(alpha, "alpha", DOMAINS["beta"]["alpha"])
        self._beta = resolve(beta, "beta", DOMAINS["beta"]["beta"])

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        (alpha, beta), values = sample_checked_parameters(
            size, stream, device, "beta", {"alpha": self._alpha, "beta": self._beta}
        )
        return kernels.beta(size, alpha, beta, rng=values.torch(device))
