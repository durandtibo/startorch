r"""Contain example generators to generate regression data using the
Friedman patterns."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge, validate_int

__all__ = [
    "Friedman1Regression",
    "Friedman2Regression",
    "Friedman3Regression",
    "make_friedman1_regression",
    "make_friedman2_regression",
    "make_friedman3_regression",
]

import math

import torch

from startorch import constants as ct
from startorch.example.base import ExampleGenerator
from startorch.example.utils import make_examples

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class Friedman1Regression(ExampleGenerator):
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

    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        return make_examples(
            lambda num_examples: make_friedman1_regression(
                num_examples=num_examples,
                feature_size=self._feature_size,
                noise_std=self._noise_std,
                rng=rng,
            ),
            size,
        )


class Friedman2Regression(ExampleGenerator):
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

    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        return make_examples(
            lambda num_examples: make_friedman2_regression(
                num_examples=num_examples,
                feature_size=self._feature_size,
                noise_std=self._noise_std,
                rng=rng,
            ),
            size,
        )


class Friedman3Regression(ExampleGenerator):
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

    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        return make_examples(
            lambda num_examples: make_friedman3_regression(
                num_examples=num_examples,
                feature_size=self._feature_size,
                noise_std=self._noise_std,
                rng=rng,
            ),
            size,
        )


def make_friedman1_regression(
    *,
    num_examples: int = 100,
    feature_size: int = 10,
    noise_std: float = 0.0,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate the "Friedman #1" regression data.

    The implementation is based on
    [`sklearn.datasets.make_friedman1`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman1.html).

    Args:
        num_examples: The number of examples.
        feature_size: The feature size. The feature size has
            to be greater than or equal to 5. Out of all features,
            only 5 are actually used to compute the targets.
            The remaining features are independent of targets.
        noise_std: The standard deviation of the Gaussian
            noise.
        rng: An optional random number generator.

    Returns:
        A dictionary with two items:
            - ``'input'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples, feature_size)``. This
                tensor represents the input features.
            - ``'target'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples,)``. This tensor represents
                the targets.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import make_friedman1_regression
    >>> batch = make_friedman1_regression(num_examples=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 5, name="feature_size")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")

    features = torch.rand(num_examples, feature_size, generator=rng)
    targets = (
        10 * torch.sin(math.pi * features[:, 0] * features[:, 1])
        + 20 * (features[:, 2] - 0.5) ** 2
        + 10 * features[:, 3]
        + 5 * features[:, 4]
    )
    if noise_std > 0.0:
        targets += noise_std * torch.randn(num_examples, generator=rng)
    return {ct.TARGET: targets, ct.FEATURE: features}


def make_friedman2_regression(
    *,
    num_examples: int = 100,
    feature_size: int = 4,
    noise_std: float = 0.0,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate the "Friedman #2" regression data.

    The implementation is based on
    [`sklearn.datasets.make_friedman2`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman2.html).

    Args:
        num_examples: The number of examples.
        feature_size: The feature size.
            The feature size has to be greater than or equal to 4.
            Out of all features, only 4 are actually used to compute
            the targets. The remaining features are independent of
            targets.
        noise_std: The standard deviation
            of the Gaussian noise.
        rng: An optional random number generator.

    Returns:
        A dictionary with two items:
            - ``'input'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples, feature_size)``. This
                tensor represents the input features.
            - ``'target'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples,)``. This tensor represents
                the targets.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import make_friedman2_regression
    >>> batch = make_friedman2_regression(num_examples=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 4, name="feature_size")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")

    features = torch.rand(num_examples, feature_size, generator=rng)
    features[:, 0] *= 100
    features[:, 1] *= 520 * math.pi
    features[:, 1] += 40 * math.pi
    features[:, 3] *= 10
    features[:, 3] += 1

    targets = (
        features[:, 0] ** 2
        + (features[:, 1] * features[:, 2] - 1 / (features[:, 1] * features[:, 3])) ** 2
    ) ** 0.5
    if noise_std > 0.0:
        targets += noise_std * torch.randn(num_examples, generator=rng)
    return {ct.TARGET: targets, ct.FEATURE: features}


def make_friedman3_regression(
    *,
    num_examples: int = 100,
    feature_size: int = 4,
    noise_std: float = 0.0,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate the "Friedman #3" regression problem.

    The implementation is based on
    [`sklearn.datasets.make_friedman3`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman3.html).

    Args:
        num_examples: The number of examples.
        feature_size: The feature size.
            The feature size has to be greater than or equal to 4.
            Out of all features, only 4 are actually used to compute
            the targets. The remaining features are independent of
            targets.
        noise_std: The standard deviation of the Gaussian
            noise.
        rng: An optional random number generator.

    Returns:
        A dictionary with two items:
            - ``'input'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples, feature_size)``. This
                tensor represents the input features.
            - ``'target'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples,)``. This tensor represents
                the targets.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import make_friedman3_regression
    >>> batch = make_friedman3_regression(num_examples=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 4, name="feature_size")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")

    features = torch.rand(num_examples, feature_size, generator=rng)
    features[:, 0] *= 100
    features[:, 1] *= 520 * math.pi
    features[:, 1] += 40 * math.pi
    features[:, 3] *= 10
    features[:, 3] += 1

    targets = torch.atan(
        (features[:, 1] * features[:, 2] - 1 / (features[:, 1] * features[:, 3]))
        / features[:, 0].clamp(min=torch.finfo(features.dtype).tiny)
    )
    if noise_std > 0.0:
        targets += noise_std * torch.randn(num_examples, generator=rng)
    return {ct.TARGET: targets, ct.FEATURE: features}
