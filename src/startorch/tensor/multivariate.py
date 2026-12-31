r"""Contain the tensor generators of the multivariate laws.

The last dimension of ``size`` is the dimension of the vectors. The
parameters of a law are drawn once per call and shared by the batch.
"""

from __future__ import annotations

__all__ = ["Dirichlet", "LowRank", "MultivariateNormal"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int

from startorch.core.domain import resolve
from startorch.core.field import Field
from startorch.core.generator import Generator, generate_tensor
from startorch.random import dirichlet, kernels, multivariate_normal
from startorch.random.domains import DOMAINS
from startorch.tensor.base import resolve_data
from startorch.utils.domain import REAL
from startorch.utils.tensor import add_gaussian_noise, compute_cholesky
from startorch.utils.validation import (
    validate_ndim,
    validate_noise_std,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Dirichlet(Generator):
    r"""Implement a tensor generator that samples vectors from a
    Dirichlet distribution.

    The last dimension of ``size`` is the dimension ``d`` of the
    vectors. Their values are non-negative and sum to 1. The
    concentrations are drawn once per call and shared by all the
    vectors.

    Args:
        concentration: The concentrations: a number (the same for all
            the values), a tensor of shape ``(d,)`` (or a list), a
            tensor generator or its configuration. A generator is
            called with the size ``(d,)``.

    Raises:
        TypeError: if ``concentration`` is not data and does not give a
            tensor generator.
        ValueError: if the data or a constant ``concentration`` are not
            a finite vector of values greater than 0. At generation, if
            the number of stored values is not ``d``, or if a generated
            value is not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Dirichlet
    >>> generator = Dirichlet(concentration=[1.0, 2.0, 3.0])
    >>> generator.generate((4, 3))
    tensor([[...]])

    ```
    """

    spec = Field("float", ())

    min_ndim = 1

    def __init__(
        self,
        concentration: torch.Tensor | Sequence | Generator | dict | float = 1.0,
    ) -> None:
        super().__init__()
        self._concentration = resolve_data(concentration)
        if isinstance(self._concentration, Generator):
            resolve(self._concentration, "concentration", DOMAINS["dirichlet"]["concentration"])
        else:
            validate_ndim(self._concentration, 1, "concentration")
            DOMAINS["dirichlet"]["concentration"].check(self._concentration, "concentration")

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        num_features = size[-1]
        concentration = self._concentration
        if isinstance(concentration, Generator):
            concentration = generate_tensor(
                concentration, (num_features,), rng=stream.child("concentration"), device=device
            )
        elif concentration.shape != (num_features,):
            msg = (
                f"`concentration` has {concentration.numel()} values but `size` asks for "
                f"{num_features} features"
            )
            raise ValueError(msg)
        values = concentration.expand(size)
        if isinstance(self._concentration, Generator):
            return dirichlet(values, rng=stream.child("values").torch(device))
        # stored concentrations were checked at construction
        values = values.to(device=device, dtype=torch.get_default_dtype())
        return kernels.dirichlet(size, values, rng=stream.child("values").torch(device))


class LowRank(Generator):
    r"""Implement a tensor generator of vectors that lie close to a
    subspace of low dimension.

    A vector is ``factor @ z + mean + noise``, where ``z`` has ``rank``
    independent standard Normal values and ``noise`` independent Normal
    values of standard deviation ``noise_std``. Its law is a
    multivariate Normal of covariance
    ``factor @ factor.T + noise_std ** 2 * I``. The last dimension of
    ``size`` is the dimension ``d`` of the vectors. The factor and the
    mean are drawn once per call and shared by all the vectors.

    Args:
        factor: The factor loadings: a tensor of shape ``(d, rank)``
            (or nested lists), a tensor generator or its
            configuration, which is called with the size
            ``(d, rank)``.
        mean: The mean: a number, a tensor of shape ``(d,)`` (or a
            list), a tensor generator or its configuration, which is
            called with the size ``(d,)``.
        noise_std: The standard deviation of the noise, greater or
            equal to 0.
        rank: The number of latent values, at least 1. It can be
            omitted if ``factor`` is data.

    Raises:
        TypeError: if ``rank`` or ``noise_std`` has not the right type.
        ValueError: if ``rank`` is missing, lower than 1 or contradicts
            the factor, if the data of ``factor`` are not a finite
            matrix or those of ``mean`` not a finite vector, or if
            ``noise_std`` is negative or not finite. At generation, if
            the size of the data does not match ``d``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import LowRank, Normal
    >>> generator = LowRank(Normal(), rank=2, noise_std=0.1)
    >>> generator.generate((8, 5))
    tensor([[...]])

    ```
    """

    spec = Field("float", ())

    min_ndim = 1

    def __init__(
        self,
        factor: torch.Tensor | Sequence | Generator | dict | float,
        *,
        mean: torch.Tensor | Sequence | Generator | dict | float = 0.0,
        noise_std: float = 0.0,
        rank: int | None = None,
    ) -> None:
        super().__init__()
        self._factor = resolve_data(factor)
        self._mean = _resolve_mean(mean)
        self._noise_std = validate_noise_std(noise_std)
        if isinstance(self._factor, Generator):
            resolve(self._factor, "factor", REAL)
            if rank is None:
                msg = "`rank` is required if `factor` is not a tensor"
                raise ValueError(msg)
        else:
            validate_ndim(self._factor, 2, "factor")
            REAL.check(self._factor, "factor")
            if rank is None:
                rank = self._factor.shape[1]
        validate_int(rank, name="rank")
        validate_ge(rank, 1, name="rank")
        if isinstance(self._factor, torch.Tensor) and self._factor.shape[1] != rank:
            msg = (
                f"`factor` (shape: {tuple(self._factor.shape)}) does not have `rank`={rank} columns"
            )
            raise ValueError(msg)
        self._rank = int(rank)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        num_features = size[-1]
        factor = self._factor
        if isinstance(factor, Generator):
            factor = generate_tensor(
                factor, (num_features, self._rank), rng=stream.child("factor"), device=device
            )
        elif factor.shape[0] != num_features:
            msg = f"`factor` has {factor.shape[0]} rows but `size` asks for {num_features} features"
            raise ValueError(msg)
        mean = _sample_mean(self._mean, num_features, stream.child("mean"), device)
        dtype = torch.get_default_dtype()
        latent = torch.randn(
            (*size[:-1], factor.shape[1]),
            generator=stream.child("values").torch(device),
            device=device,
        )
        values = latent @ factor.to(device=device, dtype=dtype).T + mean.to(
            device=device, dtype=dtype
        )
        return add_gaussian_noise(values, self._noise_std, rng=stream.child("noise").torch(device))


class MultivariateNormal(Generator):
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
        TypeError: if ``mean`` or ``covariance`` is not data and does not
            give a tensor generator.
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

    spec = Field("float", ())

    min_ndim = 1

    def __init__(
        self,
        mean: torch.Tensor | Sequence | Generator | dict | float = 0.0,
        covariance: torch.Tensor | Sequence | Generator | dict | None = None,
    ) -> None:
        super().__init__()
        self._mean = _resolve_mean(mean)
        self._covariance = None
        if covariance is not None:
            self._covariance = resolve_data(covariance)
            if isinstance(self._covariance, Generator):
                resolve(
                    self._covariance, "covariance", DOMAINS["multivariate_normal"]["covariance"]
                )
            else:
                size = compute_cholesky(self._covariance).shape[0]
                if isinstance(self._mean, torch.Tensor) and self._mean.shape != (size,):
                    msg = (
                        f"`mean` (shape: {tuple(self._mean.shape)}) and `covariance` "
                        f"({size} x {size}) have different sizes"
                    )
                    raise ValueError(msg)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        num_features = size[-1]
        mean = _sample_mean(self._mean, num_features, stream.child("mean"), device)
        covariance = self._covariance
        if covariance is None:
            covariance = torch.eye(num_features, device="cpu")
        elif isinstance(covariance, Generator):
            covariance = generate_tensor(
                covariance,
                (num_features, num_features),
                rng=stream.child("covariance"),
                device=device,
            )
        if isinstance(self._mean, Generator) or isinstance(self._covariance, Generator):
            return multivariate_normal(
                mean.expand(size), covariance, rng=stream.child("values").torch(device)
            )
        # stored parameters were checked at construction
        mean = mean.to(device=device, dtype=torch.get_default_dtype())
        factor = compute_cholesky(covariance)
        return kernels.multivariate_normal(
            mean.expand(size), factor, rng=stream.child("values").torch(device)
        )


def _resolve_mean(
    mean: torch.Tensor | Sequence | Generator | dict | float,
) -> torch.Tensor | Generator:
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
    if isinstance(value, Generator):
        return resolve(value, "mean", DOMAINS["multivariate_normal"]["mean"])
    validate_ndim(value, 1, "mean")
    DOMAINS["multivariate_normal"]["mean"].check(value, "mean")
    return value


def _sample_mean(
    mean: torch.Tensor | Generator, num_features: int, stream: Stream, device: torch.device
) -> torch.Tensor:
    r"""Get the mean vector of one call.

    Args:
        mean: The vector, or its generator.
        num_features: The expected number of features.
        stream: The random stream of the mean.
        device: The device of the values.

    Returns:
        The vector, of shape ``(num_features,)``.

    Raises:
        ValueError: if the stored vector does not have
            ``num_features`` values.
    """
    if isinstance(mean, Generator):
        return generate_tensor(mean, (num_features,), rng=stream, device=device)
    if mean.shape != (num_features,):
        msg = f"`mean` has {mean.numel()} values but `size` asks for {num_features} features"
        raise ValueError(msg)
    return mean
