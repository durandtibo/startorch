r"""Contain the transformers that sample values from rates."""

from __future__ import annotations

__all__ = ["Exponential", "Poisson"]

from typing import TYPE_CHECKING

from startorch import random
from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    import torch


class Exponential(TensorTransformer):
    r"""Implement a tensor transformer that samples values from
    exponential distributions whose rates are the input values.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Exponential
    >>> Exponential().transform(torch.tensor([1.0, 2.0]))
    tensor([...])

    ```
    """

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        return random.exponential(tensor, rng=rng)


class Poisson(TensorTransformer):
    r"""Implement a tensor transformer that samples values from Poisson
    distributions whose rates are the input values.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Poisson
    >>> Poisson().transform(torch.tensor([1.0, 2.0]))
    tensor([...])

    ```
    """

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        return random.poisson(tensor, rng=rng)
