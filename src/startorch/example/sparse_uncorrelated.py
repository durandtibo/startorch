r"""Contain an example generator to generate regression data using the
sparse uncorrelated features."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge, validate_int

__all__ = ["SparseUncorrelated", "make_sparse_uncorrelated_regression"]


import torch

from startorch import constants as ct
from startorch.example.base import ExampleGenerator
from startorch.example.utils import make_examples

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class SparseUncorrelated(ExampleGenerator):
    r"""Implement the sparse uncorrelated regression dataset.

    Args:
        feature_size: The number of features, at least 4.
        noise_std: The standard deviation of the noise of the targets.

    Raises:
        ValueError: if ``noise_std`` is negative or ``feature_size``
            is lower than 4.

    Example usage:

    ```pycon

    >>> from startorch.example import SparseUncorrelated
    >>> generator = SparseUncorrelated(feature_size=5)
    >>> generator
    SparseUncorrelated(
      (feature_size): 5
      (noise_std): 0.0
    )
    >>> generator.generate((10,))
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
            lambda num_examples: make_sparse_uncorrelated_regression(
                num_examples=num_examples,
                feature_size=self._feature_size,
                noise_std=self._noise_std,
                rng=rng,
            ),
            size,
        )


def make_sparse_uncorrelated_regression(
    *,
    num_examples: int = 100,
    feature_size: int = 4,
    noise_std: float = 0.0,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate a random regression problem with sparse uncorrelated
    design.

    The implementation is based on
    [`sklearn.datasets.make_sparse_uncorrelated`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_sparse_uncorrelated.html).

    Args:
        num_examples: The number of examples.
        feature_size: The feature size. The feature size has
            to be greater than or equal to 4. Out of all features,
            only 4 are actually used to compute the targets.
            The remaining features are independent of targets.
        noise_std: The standard deviation of the Gaussian
            noise added to the targets. If ``0``, the targets are
            noise free.
        rng: An optional random generator.

    Returns:
        A batch with two items:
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

    >>> from startorch.example import make_sparse_uncorrelated_regression
    >>> data = make_sparse_uncorrelated_regression(num_examples=10)
    >>> data
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 4, name="feature_size")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")

    features = torch.randn(num_examples, feature_size, generator=rng)
    targets = features[:, 0] + 2 * features[:, 1] - 2 * features[:, 2] - 1.5 * features[:, 3]
    if noise_std > 0.0:
        targets += noise_std * torch.randn(num_examples, generator=rng)
    return {ct.TARGET: targets, ct.FEATURE: features}
