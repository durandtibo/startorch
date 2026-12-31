r"""Contain the generator of cumulative sums over time."""

from __future__ import annotations

__all__ = ["Cumsum"]

from typing import TYPE_CHECKING

from startorch.sequence.base import SequenceGenerator
from startorch.tensor.base import TensorGenerator

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Cumsum(SequenceGenerator):
    r"""Implement a sequence generator that computes the cumulative sum
    over time of the values of a generator.

    Args:
        generator: A tensor generator or its configuration.

    Raises:
        TypeError: if ``generator`` does not give a tensor generator.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Cumsum
    >>> generator = Cumsum(1.0)
    >>> generator.generate((2, 4))
    tensor([[1., 2., 3., 4.],
            [1., 2., 3., 4.]])

    ```
    """

    def __init__(self, generator: TensorGenerator | dict | float) -> None:
        super().__init__()
        self._generator = TensorGenerator.resolve(generator)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        return self._generator.generate(size, rng=rng).cumsum(dim=1)
