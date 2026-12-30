r"""Contain an example generator to generate data using the sparse
uncorrelated features."""

from __future__ import annotations

from coola.utils.tensor import to_tensor
from coola.validation import validate_finite, validate_ge

__all__ = [
    "LinearRegression",
]

from typing import TYPE_CHECKING

import torch

from startorch import constants as ct
from startorch.example.base import FlatExampleGenerator
from startorch.utils.seed import get_generator_device, get_torch_generator

if TYPE_CHECKING:
    from collections.abc import Sequence


class LinearRegression(FlatExampleGenerator):
    r"""Implement a regression example generator where the data are
    generated with an underlying linear model.

    The implementation is based on
    [`sklearn.datasets.make_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_regression.html).

    Args:
        weights: The linear weights in the underlying linear
            model. It must be a float tensor of shape
            ``(feature_size,)``.
        bias: The bias term in the underlying linear model.
        noise_std: The standard deviation of the Gaussian
            noise.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import LinearRegression
    >>> generator = LinearRegression.create_uniform_weights()
    >>> generator
    LinearRegression(
      (weights): tensor([75.6938,  0.0000,  0.0000,  0.0000, 75.8978,  0.0000,  0.0000,  0.0000,
                74.9089,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  5.9617,
                 0.0000, 64.7928,  0.0000,  0.0000,  0.0000, 27.8551,  0.0000,  0.0000,
                 5.1133,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000, 69.2682,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000, 61.0736,  0.0000, 13.6213,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000])
      (bias): 0.0
      (noise_std): 0.0
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        weights: torch.Tensor | Sequence[float],
        bias: float = 0.0,
        noise_std: float = 0.0,
    ) -> None:
        super().__init__()
        self._weights = to_tensor(weights).clone()
        validate_finite(bias, name="bias")
        self._bias = bias

        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

    def _generate(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_generator_device(rng)
        feature_size = self._weights.shape[0]
        features = torch.randn(num_examples, feature_size, generator=rng, device=device)
        weights = self._weights.to(device=device, dtype=features.dtype)
        targets = torch.mm(features, weights.view(feature_size, 1)) + self._bias
        targets = targets.flatten()
        if self._noise_std > 0.0:
            targets += self._noise_std * torch.randn(num_examples, generator=rng, device=device)
        return {ct.TARGET: targets, ct.FEATURE: features}

    @classmethod
    def create_uniform_weights(
        cls,
        *,
        feature_size: int = 100,
        informative_feature_size: int = 10,
        bias: float = 0.0,
        noise_std: float = 0.0,
        random_seed: int = ct.DEFAULT_SEED,
    ) -> LinearRegression:
        r"""Create a linear regression generator with uniform weights.

        Args:
            feature_size: The number of features.
            informative_feature_size: The number of features with a
                non-zero weight.
            bias: The bias of the linear model.
            noise_std: The standard deviation of the noise of the
                targets.
            random_seed: The seed used to sample the weights.

        Returns:
            The example generator.

        Example usage:

        ```pycon

        >>> from startorch.example import LinearRegression
        >>> generator = LinearRegression.create_uniform_weights(feature_size=8)
        >>> generator.generate((4,))
        {'target': tensor([...]), 'feature': tensor([[...]])}

        ```
        """
        return cls(
            weights=_get_uniform_weights(
                feature_size=feature_size,
                informative_feature_size=informative_feature_size,
                rng=get_torch_generator(random_seed),
            ),
            bias=bias,
            noise_std=noise_std,
        )


def _get_uniform_weights(
    feature_size: int,
    informative_feature_size: int,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate the weights of the linear combination used to generate
    the targets from the features.

    The weights of the informative features are sampled from a uniform
    distribution. The other weights are set to 0.
    This function is used by ``LinearRegression.create_uniform_weights``.

    Args:
        feature_size: The feature size i.e. the number of
            features.
        informative_feature_size: The number of informative
            features.
        rng: An optional random generator.

    Returns:
        The generated weights as a float tensor of shape
            ``(feature_size,)``.

    Example usage:

    ```pycon

    >>> from startorch.example.regression import _get_uniform_weights
    >>> weights = _get_uniform_weights(feature_size=10, informative_feature_size=5)
    >>> weights
    tensor([...])

    ```
    """
    informative_feature_size = min(feature_size, informative_feature_size)
    device = get_generator_device(rng)
    weights = torch.zeros(feature_size, device=device)
    weights[:informative_feature_size] = 100 * torch.rand(
        informative_feature_size, generator=rng, device=device
    )
    permutation = torch.randperm(feature_size, generator=rng, device=device)
    return weights[permutation]
