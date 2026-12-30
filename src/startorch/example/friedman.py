r"""Contain example generators to generate regression data using the
Friedman patterns."""

from __future__ import annotations

from coola.validation import validate_ge, validate_int

from startorch.utils.device import get_device
from startorch.utils.tensor import add_gaussian_noise

__all__ = [
    "Friedman1Regression",
    "Friedman2Regression",
    "Friedman3Regression",
]

import math

import torch

from startorch import constants as ct
from startorch.example.base import FlatExampleGenerator
from startorch.utils.validation import validate_noise_std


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
    Friedman1Regression(feature_size=6, noise_std=0.0)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, feature_size: int = 10, noise_std: float = 0.0) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 5, name="feature_size")
        self._feature_size = int(feature_size)

        self._noise_std = validate_noise_std(noise_std)

    def _generate_flat(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_device(rng)
        features = torch.rand(num_examples, self._feature_size, generator=rng, device=device)
        targets = (
            10 * torch.sin(math.pi * features[:, 0] * features[:, 1])
            + 20 * (features[:, 2] - 0.5) ** 2
            + 10 * features[:, 3]
            + 5 * features[:, 4]
        )
        targets = add_gaussian_noise(targets, self._noise_std, rng=rng)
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
    Friedman2Regression(feature_size=6, noise_std=0.0)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, feature_size: int = 4, noise_std: float = 0.0) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 4, name="feature_size")
        self._feature_size = int(feature_size)

        self._noise_std = validate_noise_std(noise_std)

    def _generate_flat(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        features = _make_features(num_examples, self._feature_size, rng=rng)

        targets = (
            features[:, 0] ** 2
            + (features[:, 1] * features[:, 2] - 1 / (features[:, 1] * features[:, 3])) ** 2
        ) ** 0.5
        targets = add_gaussian_noise(targets, self._noise_std, rng=rng)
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
    Friedman3Regression(feature_size=6, noise_std=0.0)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, feature_size: int = 4, noise_std: float = 0.0) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 4, name="feature_size")
        self._feature_size = int(feature_size)

        self._noise_std = validate_noise_std(noise_std)

    def _generate_flat(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        features = _make_features(num_examples, self._feature_size, rng=rng)

        targets = torch.atan(
            (features[:, 1] * features[:, 2] - 1 / (features[:, 1] * features[:, 3]))
            / features[:, 0].clamp(min=torch.finfo(features.dtype).tiny)
        )
        targets = add_gaussian_noise(targets, self._noise_std, rng=rng)
        return {ct.TARGET: targets, ct.FEATURE: features}


def _make_features(
    num_examples: int, feature_size: int, *, rng: torch.Generator | None
) -> torch.Tensor:
    r"""Create the features of the Friedman #2 and #3 problems.

    The features are uniform in ``[0, 1)``, except the features 0, 1
    and 3 that are uniform in ``[0, 100)``, ``[40 * pi, 560 * pi)`` and
    ``[1, 11)``.

    Args:
        num_examples: The number of examples.
        feature_size: The feature size, at least 4.
        rng: An optional random number generator.

    Returns:
        The features of shape ``(num_examples, feature_size)``.
    """
    features = torch.rand(num_examples, feature_size, generator=rng, device=get_device(rng))
    features[:, 0] *= 100
    features[:, 1] *= 520 * math.pi
    features[:, 1] += 40 * math.pi
    features[:, 3] *= 10
    features[:, 3] += 1
    return features
