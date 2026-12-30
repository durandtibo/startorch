r"""Contain example generators to generate regression data using the
Friedman patterns."""

from __future__ import annotations

from coola.validation import validate_finite, validate_ge, validate_int

from startorch.utils.seed import get_generator_device

__all__ = [
    "Friedman1Regression",
    "Friedman2Regression",
    "Friedman3Regression",
]

import math

import torch

from startorch import constants as ct
from startorch.example.base import FlatExampleGenerator


class Friedman1Regression(FlatExampleGenerator):
    r"""Implement the "Friedman #1" regression example generator.

    The implementation is based on
    [`sklearn.datasets.make_friedman1`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html).

    Args:
        feature_size: The feature size. The feature size has
            to be greater than or equal to 5. Out of all features,
            only 5 are actually used to compute the targets.
            The remaining features are independent of targets.
        noise_std: The standard deviation of the Gaussian
            noise.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import Friedman1Regression
    >>> generator = Friedman1Regression(feature_size=6)
    >>> generator
    Friedman1Regression(
      (feature_size): 6
      (noise_std): 0.0
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, feature_size: int = 10, noise_std: float = 0.0) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 5, name="feature_size")
        self._feature_size = int(feature_size)

        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

    def _generate(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_generator_device(rng)
        features = torch.rand(num_examples, self._feature_size, generator=rng, device=device)
        targets = (
            10 * torch.sin(math.pi * features[:, 0] * features[:, 1])
            + 20 * (features[:, 2] - 0.5) ** 2
            + 10 * features[:, 3]
            + 5 * features[:, 4]
        )
        if self._noise_std > 0.0:
            targets += self._noise_std * torch.randn(num_examples, generator=rng, device=device)
        return {ct.TARGET: targets, ct.FEATURE: features}


class Friedman2Regression(FlatExampleGenerator):
    r"""Implement the "Friedman #2" regression example generator.

    The implementation is based on
    [`sklearn.datasets.make_friedman2`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman2.html).

    Args:
        feature_size: The feature size.
            The feature size has to be greater than or equal to 4.
            Out of all features, only 4 are actually used to compute
            the targets. The remaining features are independent of
            targets.
        noise_std: The standard deviation of the Gaussian
            noise.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import Friedman2Regression
    >>> generator = Friedman2Regression(feature_size=6)
    >>> generator
    Friedman2Regression(
      (feature_size): 6
      (noise_std): 0.0
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, feature_size: int = 4, noise_std: float = 0.0) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 4, name="feature_size")
        self._feature_size = int(feature_size)

        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

    def _generate(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_generator_device(rng)
        features = torch.rand(num_examples, self._feature_size, generator=rng, device=device)
        features[:, 0] *= 100
        features[:, 1] *= 520 * math.pi
        features[:, 1] += 40 * math.pi
        features[:, 3] *= 10
        features[:, 3] += 1

        targets = (
            features[:, 0] ** 2
            + (features[:, 1] * features[:, 2] - 1 / (features[:, 1] * features[:, 3])) ** 2
        ) ** 0.5
        if self._noise_std > 0.0:
            targets += self._noise_std * torch.randn(num_examples, generator=rng, device=device)
        return {ct.TARGET: targets, ct.FEATURE: features}


class Friedman3Regression(FlatExampleGenerator):
    r"""Implement the "Friedman #3" regression example generator.

    The implementation is based on
    [`sklearn.datasets.make_friedman3`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman3.html).

    Args:
        feature_size: The feature size.
            The feature size has to be greater than or equal to 4.
            Out of all features, only 4 are actually used to compute
            the targets. The remaining features are independent of
            targets.
        noise_std: The standard deviation of the Gaussian
            noise.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import Friedman3Regression
    >>> generator = Friedman3Regression(feature_size=6)
    >>> generator
    Friedman3Regression(
      (feature_size): 6
      (noise_std): 0.0
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, feature_size: int = 4, noise_std: float = 0.0) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 4, name="feature_size")
        self._feature_size = int(feature_size)

        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

    def _generate(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_generator_device(rng)
        features = torch.rand(num_examples, self._feature_size, generator=rng, device=device)
        features[:, 0] *= 100
        features[:, 1] *= 520 * math.pi
        features[:, 1] += 40 * math.pi
        features[:, 3] *= 10
        features[:, 3] += 1

        targets = torch.atan(
            (features[:, 1] * features[:, 2] - 1 / (features[:, 1] * features[:, 3]))
            / features[:, 0].clamp(min=torch.finfo(features.dtype).tiny)
        )
        if self._noise_std > 0.0:
            targets += self._noise_std * torch.randn(num_examples, generator=rng, device=device)
        return {ct.TARGET: targets, ct.FEATURE: features}
