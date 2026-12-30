r"""Contain the tensor generator of the Bernoulli distribution."""

from __future__ import annotations

__all__ = ["Bernoulli"]

from typing import TYPE_CHECKING

from startorch.random import bernoulli
from startorch.tensor.base import TensorGenerator, resolve_probability, sample_float

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Bernoulli(TensorGenerator):
    r"""Implement a tensor generator that samples values from a
    Bernoulli distribution.

    The values are 0 and 1 with the default floating data type.

    Args:
        prob: The probability of 1, in ``[0, 1]``. It is a number, a
            tensor generator or the configuration of a tensor generator.

    Raises:
        ValueError: if ``prob`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Bernoulli
    >>> generator = Bernoulli(prob=0.2)
    >>> generator
    Bernoulli(prob=0.2)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(self, prob: TensorGenerator | dict | float = 0.5) -> None:
        super().__init__()
        self._prob = resolve_probability(prob, "prob")

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        return bernoulli(sample_float(self._prob, size, rng), rng=rng)
