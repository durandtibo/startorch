r"""Contain an example generator to generate data using the sparse
uncorrelated features."""

from __future__ import annotations

from coola.validation import validate_finite, validate_ge, validate_int, validate_range

__all__ = ["LinearRegression", "make_uniform_linear_regression"]

from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.stream import Stream
from startorch.example.tabular.base import FlatExampleGenerator
from startorch.utils.device import get_device
from startorch.utils.number import to_python_number
from startorch.utils.tensor import add_gaussian_noise, to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim, validate_noise_std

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
        TypeError: if ``bias`` or ``noise_std`` is not a number.
        ValueError: if ``weights`` is not a 1D tensor of finite values,
            or if ``bias`` or ``noise_std`` is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import make_uniform_linear_regression
    >>> generator = make_uniform_linear_regression(random_seed=1)
    >>> generator
    LinearRegression(
      (weights): tensor([ 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000, 26.2614,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000, 81.1376, 84.7829,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000, 95.0819, 25.8974,
                32.9949,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000, 55.0132,  0.0000,  0.0000,
                 0.0000, 75.6972,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
                 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000, 20.8935,  0.0000,
                 0.0000,  0.0000,  0.0000, 76.9771])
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
        self._weights = to_data_tensor(weights).clone()
        validate_ndim(self._weights, 1, "weights")
        validate_all_finite(self._weights, "weights")
        validate_finite(bias, name="bias")
        self._bias = to_python_number(bias)

        self._noise_std = validate_noise_std(noise_std)
        self.spec = {
            ct.TARGET: Field("float", (), time=False),
            ct.FEATURE: Field("float", (self._weights.shape[0],), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        feature_size = self._weights.shape[0]
        features = torch.randn(
            num_examples,
            feature_size,
            generator=stream.child("features").torch(device),
            device=device,
        )
        weights = self._weights.to(device=device, dtype=features.dtype)
        targets = torch.mm(features, weights.view(feature_size, 1)) + self._bias
        targets = targets.flatten()
        targets = add_gaussian_noise(
            targets, self._noise_std, rng=stream.child("noise").torch(device)
        )
        return {ct.TARGET: targets, ct.FEATURE: features}


def make_uniform_linear_regression(
    *,
    feature_size: int = 100,
    informative_feature_size: int | None = None,
    bias: float = 0.0,
    noise_std: float = 0.0,
    random_seed: int,
) -> LinearRegression:
    r"""Create a linear regression generator with uniform weights.

    Args:
        feature_size: The number of features.
        informative_feature_size: The number of features with a
            non-zero weight, at most ``feature_size``. ``None`` means
            ``min(10, feature_size)``.
        bias: The bias of the linear model.
        noise_std: The standard deviation of the noise of the
            targets.
        random_seed: The seed used to sample the weights.

    Returns:
        The example generator.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is negative or
            ``informative_feature_size`` is greater than
            ``feature_size``.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import make_uniform_linear_regression
    >>> generator = make_uniform_linear_regression(feature_size=8, random_seed=1)
    >>> generator.generate((4,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 0, name="feature_size")
    if informative_feature_size is None:
        informative_feature_size = min(10, feature_size)
    validate_int(informative_feature_size, name="informative_feature_size")
    validate_range(informative_feature_size, 0, feature_size, name="informative_feature_size")
    return LinearRegression(
        weights=_get_uniform_weights(
            feature_size=feature_size,
            informative_feature_size=informative_feature_size,
            rng=make_torch_generator(random_seed),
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
    This function is used by ``make_uniform_linear_regression``.

    Args:
        feature_size: The feature size i.e. the number of
            features.
        informative_feature_size: The number of informative
            features, at most ``feature_size``.
        rng: An optional random generator.

    Returns:
        The generated weights as a float tensor of shape
            ``(feature_size,)``.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular.regression import _get_uniform_weights
    >>> weights = _get_uniform_weights(feature_size=10, informative_feature_size=5)
    >>> weights
    tensor([...])

    ```
    """
    stream = Stream.from_rng(rng)
    device = get_device(rng)
    weights = torch.zeros(feature_size, device=device)
    weights[:informative_feature_size] = 100 * torch.rand(
        informative_feature_size, generator=stream.child("weights").torch(device), device=device
    )
    permutation = torch.randperm(
        feature_size, generator=stream.child("permutation").torch(device), device=device
    )
    return weights[permutation]
