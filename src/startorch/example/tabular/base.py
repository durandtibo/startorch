r"""Contain the base classes of the generators of independent
examples."""

from __future__ import annotations

__all__ = ["FlatExampleGenerator", "NoisyRegression"]

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.generator import Generator
from startorch.utils.tensor import add_gaussian_noise
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class FlatExampleGenerator(Generator):
    r"""Define the base class of the generators of independent examples.

    A child class implements ``_generate_flat``, which creates a flat
    batch, and describes its keys in ``spec``. ``generate`` gives it the
    shape ``size``, which can have any number of dimensions, including
    dimensions of length 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Field
    >>> from startorch.example.tabular import FlatExampleGenerator
    >>> class Count(FlatExampleGenerator):
    ...     def __init__(self):
    ...         super().__init__()
    ...         self.spec = {"value": Field("int", (), time=False)}
    ...
    ...     def _generate_flat(self, num_examples, *, stream, device):
    ...         return {"value": torch.arange(num_examples)}
    ...
    >>> Count().generate((2, 3))
    {'value': tensor([[0, 1, 2],
            [3, 4, 5]])}

    ```
    """

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        data = self._generate_flat(math.prod(size), stream=stream, device=device)
        return {key: value.reshape(*size, *value.shape[1:]) for key, value in data.items()}

    @abstractmethod
    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        r"""Generate a flat batch of examples.

        Args:
            num_examples: The number of examples. It can be 0.
            stream: The random stream of the generator.
            device: The device of the values.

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
    >>> from startorch.example.tabular.base import NoisyRegression
    >>> class Sum(NoisyRegression):
    ...     def _make_data(self, num_examples, *, stream, device):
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
        self.spec = {
            ct.TARGET: Field("float", (), time=False),
            ct.FEATURE: Field("float", (self._feature_size,), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        features, targets = self._make_data(
            num_examples, stream=stream.child("features"), device=device
        )
        targets = add_gaussian_noise(
            targets, self._noise_std, rng=stream.child("noise").torch(device)
        )
        return {ct.TARGET: targets, ct.FEATURE: features}

    @abstractmethod
    def _make_data(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Create the features and the targets, without noise.

        Args:
            num_examples: The number of examples. It can be 0.
            stream: The random stream of the generator.
            device: The device of the values.

        Returns:
            The features, of shape ``(num_examples, feature_size)``,
                and the targets, of shape ``(num_examples,)``.
        """
