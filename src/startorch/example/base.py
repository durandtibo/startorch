r"""Contain the base class to implement an example generator."""

from __future__ import annotations

__all__ = [
    "ExampleGenerator",
]

from abc import abstractmethod
from typing import TYPE_CHECKING

from startorch.base import Configurable

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class ExampleGenerator(Configurable):
    r"""Define the base class to generate examples.

    Example usage:

    ```pycon

    >>> from startorch.example import HypercubeClassification
    >>> generator = HypercubeClassification(num_classes=5, feature_size=6)
    >>> generator
    HypercubeClassification(
      (num_classes): 5
      (feature_size): 6
      (noise_std): 0.2
    )
    >>> generator.generate((10,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    @abstractmethod
    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        r"""Generate a batch of examples.

        Args:
            size: The leading dimensions of every value:
                ``(batch_size,)`` for tabular examples,
                ``(batch_size, seq_len)`` for time series.
            rng: An optional random number generator.

        Returns:
            A batch of examples.

        Example usage:

        ```pycon

        >>> from startorch.example import HypercubeClassification
        >>> generator = HypercubeClassification(num_classes=5, feature_size=6)
        >>> batch = generator.generate((10,))
        >>> batch
        {'target': tensor([...]), 'feature': tensor([[...]])}

        ```
        """
