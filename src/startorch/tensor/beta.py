r"""Contain the tensor generator of the Beta distribution."""

from __future__ import annotations

__all__ = ["Beta"]

from typing import TYPE_CHECKING

from startorch import random
from startorch.tensor.base import TensorGenerator, resolve_parameter, sample_float

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Beta(TensorGenerator):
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

    def __init__(
        self,
        alpha: TensorGenerator | dict | float = 1.0,
        beta: TensorGenerator | dict | float = 1.0,
    ) -> None:
        super().__init__()
        self._alpha = resolve_parameter(alpha, "alpha", positive=True)
        self._beta = resolve_parameter(beta, "beta", positive=True)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        alpha = sample_float(self._alpha, size, rng)
        beta = sample_float(self._beta, size, rng)
        return random.beta(alpha, beta, rng=rng)
