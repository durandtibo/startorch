r"""Contain the base class to implement an example generator."""

from __future__ import annotations

__all__ = ["ExampleGenerator", "FlatExampleGenerator"]

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from startorch.base import Configurable
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class ExampleGenerator(Configurable, ABC):
    r"""Define the base class to generate examples.

    A child class implements ``_generate``. ``generate`` checks the
    size first, so a child receives a tuple of non-negative integers
    with at least ``_min_ndim`` dimensions.

    Example usage:

    ```pycon

    >>> from startorch.example import HypercubeClassification
    >>> generator = HypercubeClassification(num_classes=5, feature_size=6)
    >>> generator
    HypercubeClassification(num_classes=5, feature_size=6, noise_std=0.2)
    >>> generator.generate((10,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    _min_ndim: ClassVar[int] = 0
    r"""The minimum number of dimensions of ``size``."""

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

        Raises:
            TypeError: if ``size`` is not a tuple or a list of
                integers.
            ValueError: if a dimension is negative or ``size`` has not
                enough dimensions.

        Example usage:

        ```pycon

        >>> from startorch.example import HypercubeClassification
        >>> generator = HypercubeClassification(num_classes=5, feature_size=6)
        >>> batch = generator.generate((10,))
        >>> batch
        {'target': tensor([...]), 'feature': tensor([[...]])}

        ```
        """
        return self._generate(validate_size(size, min_ndim=self._min_ndim), rng=rng)

    @abstractmethod
    def _generate(self, size: Size, *, rng: torch.Generator | None) -> dict[str, torch.Tensor]:
        r"""Generate a batch of examples of a checked size.

        Args:
            size: The leading dimensions of every value.
            rng: An optional random number generator.

        Returns:
            A batch of examples.
        """


class FlatExampleGenerator(ExampleGenerator):
    r"""Define the base class of the generators of independent examples.

    A child class implements ``_generate_flat``, which creates a flat
    batch. ``generate`` gives it the shape ``size``, which can have any number
    of dimensions, including dimensions of length 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.example import FlatExampleGenerator
    >>> class Count(FlatExampleGenerator):
    ...     def _generate_flat(self, num_examples, *, rng):
    ...         return {"value": torch.arange(num_examples)}
    ...
    >>> Count().generate((2, 3))
    {'value': tensor([[0, 1, 2],
            [3, 4, 5]])}

    ```
    """

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> dict[str, torch.Tensor]:
        data = self._generate_flat(math.prod(size), rng=rng)
        return {key: value.reshape(*size, *value.shape[1:]) for key, value in data.items()}

    @abstractmethod
    def _generate_flat(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        r"""Generate a flat batch of examples.

        Args:
            num_examples: The number of examples. It can be 0.
            rng: An optional random number generator.

        Returns:
            The examples. Each value starts with the dimension
                ``num_examples``.
        """
