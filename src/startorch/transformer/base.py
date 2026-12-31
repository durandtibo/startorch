r"""Contain the base classes of the transformers."""

from __future__ import annotations

__all__ = ["TensorTransformer"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from startorch.core.component import Component

if TYPE_CHECKING:
    import torch


class TensorTransformer(Component, ABC):
    r"""Define the base class to transform a tensor.

    A child class has to implement the ``transform`` method. The input
    is never modified.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Unary
    >>> Unary("abs").transform(torch.tensor([-1.0, 2.0]))
    tensor([1., 2.])

    ```
    """

    @abstractmethod
    def transform(
        self, tensor: torch.Tensor, *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        r"""Transform a tensor.

        Args:
            tensor: The tensor to transform.
            rng: An optional random number generator.

        Returns:
            The transformed tensor.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.transformer import Unary
        >>> Unary("neg").transform(torch.tensor([-1.0, 2.0]))
        tensor([ 1., -2.])

        ```
        """
