r"""Contain the implementation of a transformer that sequentially
computes tensor transformations."""

from __future__ import annotations

__all__ = ["SequentialTensorTransformer"]

import logging
from typing import TYPE_CHECKING

from startorch.tensor.transformer.base import (
    BaseTensorTransformer,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

logger = logging.getLogger(__name__)


class SequentialTensorTransformer(BaseTensorTransformer):
    r"""Implement a transformer that sequentially computes tensor
    transformations.

    Args:
        transformers: The sequence of tensor transformers or their
            configurations.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor.transformer import Sequential, Abs, Clamp
    >>> transformer = Sequential([Abs(), Clamp(min=-1, max=2)])
    >>> transformer
    SequentialTensorTransformer(
      (transformers): (
          (0): AbsTensorTransformer()
          (1): ClampTensorTransformer(min=-1, max=2)
        )
    )
    >>> out = transformer.transform(torch.tensor([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]]))
    >>> out
    tensor([[1., 2., 2.], [2., 2., 2.]])

    ```
    """

    def __init__(self, transformers: Sequence[BaseTensorTransformer | dict]) -> None:
        super().__init__()
        self._transformers = [
            BaseTensorTransformer.resolve(transformer) for transformer in transformers
        ]

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        for transformer in self._transformers:
            tensor = transformer.transform(tensor, rng=rng)
        return tensor
