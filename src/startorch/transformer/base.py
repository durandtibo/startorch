r"""Contain the base classes of the transformers."""

from __future__ import annotations

__all__ = ["ExampleTransformer", "TensorTransformer"]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch


class TensorTransformer(Configurable):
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


class ExampleTransformer(Configurable):
    r"""Define the base class to transform a batch of examples.

    A child class has to implement the ``transform`` method. The input
    is never modified.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Select
    >>> Select(["a"]).transform({"a": torch.ones(2), "b": torch.zeros(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    @abstractmethod
    def transform(
        self, data: dict[Hashable, torch.Tensor], *, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        r"""Transform a batch of examples.

        Args:
            data: The data to transform.
            rng: An optional random number generator.

        Returns:
            The transformed data.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.transformer.example import Remove
        >>> Remove(["b"]).transform({"a": torch.ones(2), "b": torch.zeros(2)})
        {'a': tensor([1., 1.])}

        ```
        """
