r"""Contain the tensor generators of the multivariate laws.

The last dimension of ``size`` is the dimension of the vectors. The
parameters of a law are drawn once per call and shared by the batch.
"""

from __future__ import annotations

__all__ = ["MultivariateNormal"]

from typing import TYPE_CHECKING, ClassVar

import torch

from startorch.random import multivariate_normal
from startorch.tensor.base import TensorGenerator, resolve_data, resolve_parameter
from startorch.utils.tensor import compute_cholesky
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.utils.typing import Size


class MultivariateNormal(TensorGenerator):
    r"""Implement a tensor generator that samples vectors from a
    multivariate Normal distribution.

    The last dimension of ``size`` is the dimension ``d`` of the
    vectors. The mean and the covariance are drawn once per call and
    shared by all the vectors.

    Args:
        mean: The mean: a number, a tensor of shape ``(d,)`` (or a
            list), a tensor generator or its configuration. A generator
            is called with the size ``(d,)``.
        covariance: The covariance matrix: a tensor of shape ``(d, d)``
            (or nested lists), a tensor generator or its
            configuration, which is called with the size ``(d, d)``.
            ``None`` means the identity matrix.

    Raises:
        ValueError: if the data of ``mean`` are not a finite vector, or
            the data of ``covariance`` are not a symmetric positive
            definite matrix, or their sizes differ. At generation, if
            the size of the data or of the generated values does not
            match ``d``, or if a generated covariance is not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import MultivariateNormal
    >>> generator = MultivariateNormal(mean=[0.0, 1.0], covariance=[[1.0, 0.8], [0.8, 1.0]])
    >>> generator.generate((4, 2))
    tensor([[...]])

    ```
    """

    _min_ndim: ClassVar[int] = 1

    def __init__(
        self,
        mean: torch.Tensor | Sequence | TensorGenerator | dict | float = 0.0,
        covariance: torch.Tensor | Sequence | TensorGenerator | dict | None = None,
    ) -> None:
        super().__init__()
        self._mean = _resolve_mean(mean)
        self._covariance = None
        if covariance is not None:
            self._covariance = resolve_data(covariance)
            if isinstance(self._covariance, TensorGenerator):
                resolve_parameter(self._covariance, "covariance")
            else:
                size = compute_cholesky(self._covariance).shape[0]
                if isinstance(self._mean, torch.Tensor) and self._mean.shape != (size,):
                    msg = (
                        f"`mean` (shape: {tuple(self._mean.shape)}) and `covariance` "
                        f"({size} x {size}) have different sizes"
                    )
                    raise ValueError(msg)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        num_features = size[-1]
        mean = _sample_mean(self._mean, num_features, rng)
        covariance = self._covariance
        if covariance is None:
            covariance = torch.eye(num_features)
        elif isinstance(covariance, TensorGenerator):
            covariance = covariance.generate((num_features, num_features), rng=rng)
        return multivariate_normal(mean.expand(size), covariance, rng=rng)


def _resolve_mean(
    mean: torch.Tensor | Sequence | TensorGenerator | dict | float,
) -> torch.Tensor | TensorGenerator:
    r"""Get the mean vector of a multivariate law.

    Args:
        mean: A number, a vector, a tensor generator or its
            configuration.

    Returns:
        The vector, or the tensor generator.

    Raises:
        TypeError: if the value does not give data or a generator.
        ValueError: if the data are not a finite vector.
    """
    value = resolve_data(mean)
    if isinstance(value, TensorGenerator):
        return resolve_parameter(value, "mean")
    validate_ndim(value, 1, "mean")
    validate_all_finite(value, "mean")
    return value


def _sample_mean(
    mean: torch.Tensor | TensorGenerator, num_features: int, rng: torch.Generator | None
) -> torch.Tensor:
    r"""Get the mean vector of one call.

    Args:
        mean: The vector, or its generator.
        num_features: The expected number of features.
        rng: An optional random number generator.

    Returns:
        The vector, of shape ``(num_features,)``.

    Raises:
        ValueError: if the stored vector does not have
            ``num_features`` values.
    """
    if isinstance(mean, TensorGenerator):
        return mean.generate((num_features,), rng=rng)
    if mean.shape != (num_features,):
        msg = f"`mean` has {mean.numel()} values but `size` asks for {num_features} features"
        raise ValueError(msg)
    return mean
