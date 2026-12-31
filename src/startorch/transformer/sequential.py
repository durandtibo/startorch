r"""Contain the sequential tensor transformer."""

from __future__ import annotations

__all__ = ["Sequential"]

from typing import TYPE_CHECKING

from coola.validation import validate_not_empty

from startorch.core.rng import split
from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class Sequential(TensorTransformer):
    r"""Implement a tensor transformer that applies transformers in order.

    Args:
        transformers: The tensor transformers or their configurations.

    Raises:
        TypeError: if a transformer is not a tensor transformer.
        ValueError: if there is no transformer.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Sequential, Unary
    >>> transformer = Sequential([Unary("abs"), Unary("sqrt")])
    >>> transformer.transform(torch.tensor([-4.0, 9.0]))
    tensor([2., 3.])

    ```
    """

    def __init__(self, transformers: Sequence[TensorTransformer | dict]) -> None:
        super().__init__()
        validate_not_empty(transformers, name="transformers")
        self._transformers = [TensorTransformer.resolve(item) for item in transformers]

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        streams = split(rng, [str(i) for i in range(len(self._transformers))])
        for i, transformer in enumerate(self._transformers):
            tensor = transformer.transform(tensor, rng=streams[str(i)])
        return tensor
