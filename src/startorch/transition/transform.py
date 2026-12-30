r"""Contain the implementation of transition matrix generator that
normalizes a transition matrix."""

from __future__ import annotations

__all__ = ["TransformTransitionGenerator"]


from typing import TYPE_CHECKING

from startorch.tensor.transformer import (
    BaseTensorTransformer,
)
from startorch.transition.base import (
    BaseTransitionGenerator,
)

if TYPE_CHECKING:
    import torch


class TransformTransitionGenerator(BaseTransitionGenerator):
    r"""Implement a transition matrix generator that transform a
    transition matrix.

    Args:
        generator: The transition generator or its configuration.
        transformer: The tensor transformer or its configuration.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transition import Transform, Diagonal
    >>> from startorch.tensor.transformer import Clamp
    >>> generator = Transform(generator=Diagonal(), transformer=Clamp(min=0.0, max=0.5))
    >>> generator
    TransformTransitionGenerator(
      (generator): DiagonalTransitionGenerator()
      (transformer): ClampTensorTransformer(min=0.0, max=0.5)
    )
    >>> generator.generate(n=4)
    tensor([[0.5000, 0.0000, 0.0000, 0.0000],
            [0.0000, 0.5000, 0.0000, 0.0000],
            [0.0000, 0.0000, 0.5000, 0.0000],
            [0.0000, 0.0000, 0.0000, 0.5000]])

    ```
    """

    def __init__(
        self,
        *,
        generator: BaseTransitionGenerator | dict,
        transformer: BaseTensorTransformer | dict,
    ) -> None:
        super().__init__()
        self._generator = BaseTransitionGenerator.resolve(generator)
        self._transformer = BaseTensorTransformer.resolve(transformer)

    def generate(
        self,
        n: int,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        matrix = self._generator.generate(n=n, rng=rng)
        return self._transformer.transform(matrix, rng=rng)
