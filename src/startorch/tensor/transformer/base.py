r"""Contain the base class to implement a tensor transformer."""

from __future__ import annotations

__all__ = [
    "BaseTensorTransformer",
]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    import torch


class BaseTensorTransformer(Configurable):
    r"""Define the base class to transform a tensor.

    A child class has to implement the ``transform`` method.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor.transformer import Identity
    >>> transformer = Identity()
    >>> transformer
    IdentityTensorTransformer(copy=True)
    >>> out = transformer.transform(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    >>> out
    tensor([[1., 2., 3.], [4., 5., 6.]])

    ```
    """

    @abstractmethod
    def transform(
        self, tensor: torch.Tensor, *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        r"""Transform the input tensor.

        Args:
            tensor: The tensor to transform.
            rng: An optional random number transformer.

        Returns:
            The transformed tensor.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.tensor.transformer import Identity
        >>> transformer = Identity()
        >>> transformer
        IdentityTensorTransformer(copy=True)
        >>> out = transformer.transform(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        >>> out
        tensor([[1., 2., 3.], [4., 5., 6.]])

        ```
        """
