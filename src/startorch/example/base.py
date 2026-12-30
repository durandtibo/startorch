r"""Contain the base class to implement an example generator."""

from __future__ import annotations

__all__ = [
    "BaseExampleGenerator",
]

from abc import abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

from startorch.base import Configurable

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch

T = TypeVar("T")


class BaseExampleGenerator(Configurable, Generic[T]):
    r"""Define the base class to generate examples.

    Example usage:

    ```pycon

    >>> from startorch.example import HypercubeClassification
    >>> generator = HypercubeClassification(num_classes=5, feature_size=6)
    >>> generator
    HypercubeClassificationExampleGenerator(num_classes=5, feature_size=6, noise_std=0.2)
    >>> batch = generator.generate(batch_size=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    @abstractmethod
    def generate(
        self, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        r"""Generate a batch of examples.

        Args:
            batch_size: The batch size.
            rng: An optional random number generator.

        Returns:
            A batch of examples.

        Example usage:

        ```pycon
        >>> from startorch.example import HypercubeClassification
        >>> generator = HypercubeClassification(num_classes=5, feature_size=6)
        >>> batch = generator.generate(batch_size=10)
        >>> batch
        {'target': tensor([...]), 'feature': tensor([[...]])}

        ```
        """
