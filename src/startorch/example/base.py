r"""Contain the base class to implement an example generator."""

from __future__ import annotations

__all__ = ["ExampleGenerator", "FlatExampleGenerator", "NoisyRegression"]

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.base import Configurable
from startorch.core.rng import split
from startorch.utils.tensor import add_gaussian_noise
from startorch.utils.validation import validate_noise_std, validate_size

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
    HypercubeClassification(num_classes=5, feature_size=6, noise_std=0.0)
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


class NoisyRegression(FlatExampleGenerator, ABC):
    r"""Define the base class of the regression generators that add
    Gaussian noise to the targets.

    A child class implements ``_make_data``, which creates the features
    and the targets without noise.

    Args:
        feature_size: The number of features.
        noise_std: The standard deviation of the noise of the targets.
        min_feature_size: The minimum number of features.

    Raises:
        TypeError: if ``feature_size`` or ``noise_std`` has not the
            right type.
        ValueError: if ``feature_size`` is lower than
            ``min_feature_size`` or ``noise_std`` is negative or not
            finite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.example.base import NoisyRegression
    >>> class Sum(NoisyRegression):
    ...     def _make_data(self, num_examples, *, rng):
    ...         features = torch.ones(num_examples, self._feature_size)
    ...         return features, features.sum(dim=1)
    ...
    >>> Sum(feature_size=3, noise_std=0.0, min_feature_size=1).generate((2,))
    {'target': tensor([3., 3.]), 'feature': tensor([[1., 1., 1.],
            [1., 1., 1.]])}

    ```
    """

    def __init__(self, *, feature_size: int, noise_std: float, min_feature_size: int) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, min_feature_size, name="feature_size")
        self._feature_size = int(feature_size)
        self._noise_std = validate_noise_std(noise_std)

    def _generate_flat(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        streams = split(rng, ["features", "noise"])
        features, targets = self._make_data(num_examples, rng=streams["features"])
        targets = add_gaussian_noise(targets, self._noise_std, rng=streams["noise"])
        return {ct.TARGET: targets, ct.FEATURE: features}

    @abstractmethod
    def _make_data(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Create the features and the targets, without noise.

        Args:
            num_examples: The number of examples. It can be 0.
            rng: An optional random number generator.

        Returns:
            The features, of shape ``(num_examples, feature_size)``,
                and the targets, of shape ``(num_examples,)``.
        """
