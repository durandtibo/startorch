r"""Contain example generators to generate regression data using the
Friedman patterns."""

from __future__ import annotations

from typing import TYPE_CHECKING

from startorch.utils.device import get_device

__all__ = [
    "Friedman1Regression",
    "Friedman2Regression",
    "Friedman3Regression",
]

import math

import torch

from startorch.example.tabular.base import NoisyRegression

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class Friedman1Regression(NoisyRegression):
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
        TypeError: if ``feature_size`` is not an integer or ``noise_std`` is
            not a number.
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import Friedman1Regression
    >>> generator = Friedman1Regression(feature_size=6)
    >>> generator
    Friedman1Regression(feature_size=6, noise_std=0.0)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, feature_size: int = 10, noise_std: float = 0.0) -> None:
        super().__init__(feature_size=feature_size, noise_std=noise_std, min_feature_size=5)

    def _make_data(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.rand(
            num_examples, self._feature_size, generator=stream.torch(device), device=device
        )
        targets = (
            10 * torch.sin(math.pi * features[:, 0] * features[:, 1])
            + 20 * (features[:, 2] - 0.5) ** 2
            + 10 * features[:, 3]
            + 5 * features[:, 4]
        )
        return features, targets


class Friedman2Regression(NoisyRegression):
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
        TypeError: if ``feature_size`` is not an integer or ``noise_std`` is
            not a number.
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import Friedman2Regression
    >>> generator = Friedman2Regression(feature_size=6)
    >>> generator
    Friedman2Regression(feature_size=6, noise_std=0.0)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, feature_size: int = 4, noise_std: float = 0.0) -> None:
        super().__init__(feature_size=feature_size, noise_std=noise_std, min_feature_size=4)

    def _make_data(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = _make_features(num_examples, self._feature_size, rng=stream.torch(device))

        targets = (
            features[:, 0] ** 2
            + (features[:, 1] * features[:, 2] - 1 / (features[:, 1] * features[:, 3])) ** 2
        ) ** 0.5
        return features, targets


class Friedman3Regression(NoisyRegression):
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
        TypeError: if ``feature_size`` is not an integer or ``noise_std`` is
            not a number.
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import Friedman3Regression
    >>> generator = Friedman3Regression(feature_size=6)
    >>> generator
    Friedman3Regression(feature_size=6, noise_std=0.0)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, feature_size: int = 4, noise_std: float = 0.0) -> None:
        super().__init__(feature_size=feature_size, noise_std=noise_std, min_feature_size=4)

    def _make_data(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = _make_features(num_examples, self._feature_size, rng=stream.torch(device))

        targets = torch.atan(
            (features[:, 1] * features[:, 2] - 1 / (features[:, 1] * features[:, 3]))
            / features[:, 0].clamp(min=torch.finfo(features.dtype).tiny)
        )
        return features, targets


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
