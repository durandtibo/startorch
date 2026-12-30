r"""Contain the tensor generator that transforms the output of a tensor
generator."""

from __future__ import annotations

__all__ = ["Transform"]

from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator
from startorch.tensor.transformer.base import BaseTensorTransformer

if TYPE_CHECKING:
    import torch


class Transform(TensorGenerator):
    r"""Implement a tensor generator that applies a tensor transformer
    to the output of a tensor generator.

    Args:
        generator: A tensor generator or its configuration.
        transformer: A tensor transformer or its configuration.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Full, Transform
    >>> from startorch.tensor.transformer import Abs
    >>> generator = Transform(generator=Full(-1.0), transformer=Abs())
    >>> generator.generate((2, 3))
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    def __init__(
        self,
        generator: TensorGenerator | dict | float,
        transformer: BaseTensorTransformer | dict,
    ) -> None:
        super().__init__()
        self._generator = TensorGenerator.resolve(generator)
        self._transformer = BaseTensorTransformer.resolve(transformer)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        return self._transformer.transform(self._generator.generate(size, rng=rng), rng=rng)
