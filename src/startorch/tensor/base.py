r"""Contain the base class to implement a tensor generator."""

from __future__ import annotations

__all__ = [
    "BaseTensorGenerator",
]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    import torch


class BaseTensorGenerator(Configurable):
    r"""Define the base class to generate tensor.

    A child class has to implement the ``generate`` method.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor import RandUniform
    >>> generator = RandUniform()
    >>> generator
    RandUniformTensorGenerator(low=0.0, high=1.0)
    >>> generator.generate(size=(4, 12))
    tensor([[...]])

    ```
    """

    @abstractmethod
    def generate(self, size: tuple[int, ...], rng: torch.Generator | None = None) -> torch.Tensor:
        r"""Generate a tensor.

        Args:
            size: The size of the tensor to generate.
            rng: An optional random number generator.

        Returns:
            The generated tensor with the specified size.

        Example usage:

        ```pycon
        >>> import torch
        >>> from startorch.tensor import RandUniform
        >>> generator = RandUniform()
        >>> generator.generate(size=(4, 12))
        tensor([[...]])

        ```
        """
