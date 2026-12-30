r"""Contain an example generator to generate data using the sparse
uncorrelated features."""

from __future__ import annotations

from coola.validation import validate_finite, validate_ge, validate_int

__all__ = [
    "LinearRegression",
    "get_uniform_weights",
    "make_linear_regression",
]

from typing import TYPE_CHECKING

import torch

from startorch import constants as ct
from startorch.example.base import ExampleGenerator
from startorch.example.utils import make_examples
from startorch.utils.conversion import to_tensor
from startorch.utils.seed import get_torch_generator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.utils.typing import Size


class LinearRegression(ExampleGenerator):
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
        self._weights = to_tensor(weights)
        validate_finite(bias, name="bias")
        self._bias = bias

        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        return make_examples(
            lambda num_examples: make_linear_regression(
                num_examples=num_examples,
                weights=self._weights,
                bias=self._bias,
                noise_std=self._noise_std,
                rng=rng,
            ),
            size,
        )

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
            weights=get_uniform_weights(
                feature_size=feature_size,
                informative_feature_size=informative_feature_size,
                rng=get_torch_generator(random_seed),
            ),
            bias=bias,
            noise_std=noise_std,
        )


def make_linear_regression(
    weights: torch.Tensor,
    *,
    bias: float = 0.0,
    num_examples: int = 100,
    noise_std: float = 0.0,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate a regression dataset where the data are generated with
    an underlying linear model.

    The features are sampled from a Normal distribution.
    Then, the targets are generated by applying a random linear
    regression model.

    Args:
        weights: The linear weights in the underlying linear
            model. It must be a float tensor of shape
            ``(feature_size,)``.
        bias: The bias term in the underlying linear model.
        num_examples: The number of examples to generate.
        noise_std: The standard deviation of the Gaussian
            noise.
        rng: An optional random generator.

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

    >>> from startorch.example import make_linear_regression
    >>> batch = make_linear_regression(weights=torch.rand(10), num_examples=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")
    feature_size = weights.shape[0]
    features = torch.randn(num_examples, feature_size, generator=rng)
    targets = torch.mm(features, weights.view(feature_size, 1)) + bias
    targets = targets.flatten()
    if noise_std > 0.0:
        targets += noise_std * torch.randn(num_examples, generator=rng)
    return {ct.TARGET: targets, ct.FEATURE: features}


def get_uniform_weights(
    feature_size: int,
    informative_feature_size: int,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate the weights of the linear combination used to generate
    the targets from the features.

    The weights of the informative features are sampled from a uniform
    distribution. The other weights are set to 0.
    This function was designed to be used with
    ``make_normal_regression``.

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

    >>> from startorch.example.regression import get_uniform_weights
    >>> weights = get_uniform_weights(feature_size=10, informative_feature_size=5)
    >>> weights
    tensor([...])

    ```
    """
    informative_feature_size = min(feature_size, informative_feature_size)
    weights = torch.zeros(feature_size)
    weights[:informative_feature_size] = 100 * torch.rand(informative_feature_size, generator=rng)
    permutation = torch.randperm(feature_size, generator=rng)
    return weights[permutation]
