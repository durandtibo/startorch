r"""Contain the generator of linear sequences."""

from __future__ import annotations

__all__ = ["Linear"]

from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator
from startorch.utils.tensor import linear

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Linear(TensorGenerator):
    r"""Implement a tensor generator that computes ``slope * value +
    intercept`` elementwise.

    Args:
        value: A tensor generator or its configuration.
        slope: A tensor generator or its configuration.
        intercept: A tensor generator or its configuration.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Arange
    >>> from startorch.tensor import Linear
    >>> generator = Linear(value=Arange(), slope=2.0, intercept=1.0)
    >>> generator.generate((2, 4))
    tensor([[1., 3., 5., 7.],
            [1., 3., 5., 7.]])

    ```
    """

    def __init__(
        self,
        value: TensorGenerator | dict | float,
        slope: TensorGenerator | dict | float,
        intercept: TensorGenerator | dict | float,
    ) -> None:
        super().__init__()
        self._value = TensorGenerator.resolve(value)
        self._slope = TensorGenerator.resolve(slope)
        self._intercept = TensorGenerator.resolve(intercept)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        value = self._value.generate(size, rng=rng)
        slope = self._slope.generate(size, rng=rng)
        return linear(value, slope, self._intercept.generate(size, rng=rng))
