r"""Contain the base class of the transformers of batches of
examples."""

from __future__ import annotations

__all__ = ["ExampleTransformer"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    import torch


class ExampleTransformer(Configurable, ABC):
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
        self, data: dict[str, torch.Tensor], *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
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
