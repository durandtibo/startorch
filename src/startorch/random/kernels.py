r"""Contain the sampling kernels of the laws, which do not check their
parameters.

A kernel fills a tensor of shape ``size`` with values of a law. Each
parameter is a number or a tensor of shape ``size`` on the device of
``rng``, with the default floating data type. A number has to be exactly
representable in this data type, so it gives the same values as a tensor
filled with it. The caller has to check the parameters: the functions of
``startorch.random`` and the tensor generators do.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from startorch.utils.device import get_device
from startorch.utils.validation import validate_all_finite

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = [
    "asinh_uniform",
    "bernoulli",
    "beta",
    "binomial",
    "cauchy",
    "dirichlet",
    "exponential",
    "gamma",
    "half_cauchy",
    "half_normal",
    "laplace",
    "log_normal",
    "log_uniform",
    "multivariate_normal",
    "negative_binomial",
    "normal",
    "pareto",
    "poisson",
    "student_t",
    "uniform",
    "weibull",
]


def asinh_uniform(
    size: Sequence[int],
    low: float | torch.Tensor,
    high: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from an asinh-uniform distribution.

    Args:
        size: The shape of the values.
        low: The parameter ``low`` of the law.
        high: The parameter ``high`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import asinh_uniform
    >>> asinh_uniform((2, 3), -1.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    asinh_low = _transform(torch.asinh, low)
    width = _transform(torch.asinh, high) - asinh_low
    values = _rand(size, rng).mul(width).add(asinh_low).sinh()
    return _clamp(values, low, high)


def bernoulli(
    size: Sequence[int],
    prob: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Bernoulli distribution.

    Args:
        size: The shape of the values.
        prob: The parameter ``prob`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import bernoulli
    >>> bernoulli((2, 3), 0.5).shape
    torch.Size([2, 3])

    ```
    """
    return torch.bernoulli(_expand(prob, size, rng), generator=rng)


def beta(
    size: Sequence[int],
    alpha: float | torch.Tensor,
    beta: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Beta distribution.

    Args:
        size: The shape of the values.
        alpha: The parameter ``alpha`` of the law.
        beta: The parameter ``beta`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import beta
    >>> beta((2, 3), 1.0, 2.0).shape
    torch.Size([2, 3])

    ```
    """
    concentration = torch.stack([_expand(alpha, size, rng), _expand(beta, size, rng)], dim=-1)
    return torch._sample_dirichlet(concentration, generator=rng)[..., 0]


def binomial(
    size: Sequence[int],
    num_trials: float | torch.Tensor,
    prob: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a binomial distribution.

    Args:
        size: The shape of the values.
        num_trials: The parameter ``num_trials`` of the law.
        prob: The parameter ``prob`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import binomial
    >>> binomial((2, 3), 10.0, 0.5).shape
    torch.Size([2, 3])

    ```
    """
    return torch.binomial(_expand(num_trials, size, rng), _expand(prob, size, rng), generator=rng)


def cauchy(
    size: Sequence[int],
    loc: float | torch.Tensor,
    scale: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Cauchy distribution.

    Args:
        size: The shape of the values.
        loc: The parameter ``loc`` of the law.
        scale: The parameter ``scale`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import cauchy
    >>> cauchy((2, 3), 0.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    values = torch.empty(size, device=get_device(rng))
    return values.cauchy_(generator=rng).mul(scale).add(loc)


def dirichlet(
    size: Sequence[int],
    concentration: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Dirichlet distribution over the last dimension.

    Args:
        size: The shape of the values.
        concentration: The parameter ``concentration`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import dirichlet
    >>> dirichlet((2, 3), 1.0).shape
    torch.Size([2, 3])

    ```
    """
    return torch._sample_dirichlet(_expand(concentration, size, rng), generator=rng)


def exponential(
    size: Sequence[int],
    rate: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from an exponential distribution.

    Args:
        size: The shape of the values.
        rate: The parameter ``rate`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import exponential
    >>> exponential((2, 3), 1.0).shape
    torch.Size([2, 3])

    ```
    """
    values = torch.empty(size, device=get_device(rng))
    return values.exponential_(generator=rng) / rate


def gamma(
    size: Sequence[int],
    concentration: float | torch.Tensor,
    rate: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Gamma distribution.

    Args:
        size: The shape of the values.
        concentration: The parameter ``concentration`` of the law.
        rate: The parameter ``rate`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import gamma
    >>> gamma((2, 3), 1.0, 2.0).shape
    torch.Size([2, 3])

    ```
    """
    return torch._standard_gamma(_expand(concentration, size, rng), generator=rng) / rate


def half_cauchy(
    size: Sequence[int],
    scale: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a half-Cauchy distribution.

    Args:
        size: The shape of the values.
        scale: The parameter ``scale`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import half_cauchy
    >>> half_cauchy((2, 3), 1.0).shape
    torch.Size([2, 3])

    ```
    """
    return cauchy(size, 0.0, scale, rng=rng).abs()


def half_normal(
    size: Sequence[int],
    std: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a half-Normal distribution.

    Args:
        size: The shape of the values.
        std: The parameter ``std`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import half_normal
    >>> half_normal((2, 3), 1.0).shape
    torch.Size([2, 3])

    ```
    """
    return normal(size, 0.0, std, rng=rng).abs()


def laplace(
    size: Sequence[int],
    loc: float | torch.Tensor,
    scale: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Laplace distribution.

    Args:
        size: The shape of the values.
        loc: The parameter ``loc`` of the law.
        scale: The parameter ``scale`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import laplace
    >>> laplace((2, 3), 0.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    first = torch.empty(size, device=get_device(rng)).exponential_(generator=rng)
    second = torch.empty(size, device=get_device(rng)).exponential_(generator=rng)
    return (first - second).mul(scale).add(loc)


def log_normal(
    size: Sequence[int],
    mean: float | torch.Tensor,
    std: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a log-Normal distribution.

    Args:
        size: The shape of the values.
        mean: The parameter ``mean`` of the law.
        std: The parameter ``std`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import log_normal
    >>> log_normal((2, 3), 0.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    return normal(size, mean, std, rng=rng).exp()


def log_uniform(
    size: Sequence[int],
    low: float | torch.Tensor,
    high: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a log-uniform distribution.

    Args:
        size: The shape of the values.
        low: The parameter ``low`` of the law.
        high: The parameter ``high`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import log_uniform
    >>> log_uniform((2, 3), 0.1, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    log_low = _transform(torch.log, low)
    width = _transform(torch.log, high) - log_low
    values = _rand(size, rng).mul(width).add(log_low).exp()
    return _clamp(values, low, high)


def negative_binomial(
    size: Sequence[int],
    num_successes: float | torch.Tensor,
    prob: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a negative binomial distribution.

    Args:
        size: The shape of the values.
        num_successes: The parameter ``num_successes`` of the law.
        prob: The parameter ``prob`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import negative_binomial
    >>> negative_binomial((2, 3), 2.0, 0.5).shape
    torch.Size([2, 3])

    ```
    """
    gamma_values = torch._standard_gamma(_expand(num_successes, size, rng), generator=rng)
    rate = gamma_values * (1 - prob) / prob
    # a rate can overflow for a small ``prob``
    validate_all_finite(rate, "rate")
    return torch.poisson(rate, generator=rng)


def normal(
    size: Sequence[int],
    mean: float | torch.Tensor,
    std: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Normal distribution.

    Args:
        size: The shape of the values.
        mean: The parameter ``mean`` of the law.
        std: The parameter ``std`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import normal
    >>> normal((2, 3), 0.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    return _randn(size, rng).mul(std).add(mean)


def pareto(
    size: Sequence[int],
    concentration: float | torch.Tensor,
    scale: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Pareto distribution.

    Args:
        size: The shape of the values.
        concentration: The parameter ``concentration`` of the law.
        scale: The parameter ``scale`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import pareto
    >>> pareto((2, 3), 2.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    values = torch.empty(size, device=get_device(rng)).exponential_(generator=rng)
    return values.div(concentration).exp().mul(scale)


def poisson(
    size: Sequence[int],
    rate: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Poisson distribution.

    Args:
        size: The shape of the values.
        rate: The parameter ``rate`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import poisson
    >>> poisson((2, 3), 2.0).shape
    torch.Size([2, 3])

    ```
    """
    return torch.poisson(_expand(rate, size, rng), generator=rng)


def student_t(
    size: Sequence[int],
    df: float | torch.Tensor,
    loc: float | torch.Tensor,
    scale: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Student's t-distribution.

    Args:
        size: The shape of the values.
        df: The parameter ``df`` of the law.
        loc: The parameter ``loc`` of the law.
        scale: The parameter ``scale`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import student_t
    >>> student_t((2, 3), 3.0, 0.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    values = _randn(size, rng)
    df = _expand(df, size, rng)
    chi2 = 2.0 * torch._standard_gamma(df / 2.0, generator=rng)
    return values.mul((df / chi2).sqrt()).mul(scale).add(loc)


def uniform(
    size: Sequence[int],
    low: float | torch.Tensor,
    high: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a uniform distribution.

    Args:
        size: The shape of the values.
        low: The parameter ``low`` of the law.
        high: The parameter ``high`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import uniform
    >>> uniform((2, 3), -1.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    values = _rand(size, rng).mul(high - low).add(low)
    return _clamp(values, low, high)


def weibull(
    size: Sequence[int],
    concentration: float | torch.Tensor,
    scale: float | torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a Weibull distribution.

    Args:
        size: The shape of the values.
        concentration: The parameter ``concentration`` of the law.
        scale: The parameter ``scale`` of the law.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Example usage:

    ```pycon

    >>> from startorch.random.kernels import weibull
    >>> weibull((2, 3), 2.0, 1.0).shape
    torch.Size([2, 3])

    ```
    """
    values = torch.empty(size, device=get_device(rng)).exponential_(generator=rng)
    exponent = _transform(torch.reciprocal, concentration)
    return values.pow(exponent).mul(scale)


def multivariate_normal(
    mean: torch.Tensor, factor: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Sample vectors from a multivariate Normal distribution.

    Args:
        mean: The mean of each vector, of shape ``(*size, d)``, on the
            device of ``rng``.
        factor: The Cholesky factor of the covariance, of shape
            ``(d, d)``.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``(*size, d)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random.kernels import multivariate_normal
    >>> multivariate_normal(torch.zeros(2, 3), torch.eye(3)).shape
    torch.Size([2, 3])

    ```
    """
    noise = torch.randn(mean.shape, generator=rng, device=get_device(rng))
    return noise @ factor.to(mean).T + mean


def _rand(size: Sequence[int], rng: torch.Generator | None) -> torch.Tensor:
    r"""Sample uniform values in ``[0, 1)``.

    Args:
        size: The shape of the values.
        rng: An optional random number generator.

    Returns:
        The values, on the device of ``rng``.
    """
    return torch.rand(tuple(size), generator=rng, device=get_device(rng))


def _randn(size: Sequence[int], rng: torch.Generator | None) -> torch.Tensor:
    r"""Sample standard Normal values.

    Args:
        size: The shape of the values.
        rng: An optional random number generator.

    Returns:
        The values, on the device of ``rng``.
    """
    return torch.randn(tuple(size), generator=rng, device=get_device(rng))


def _expand(
    value: float | torch.Tensor, size: Sequence[int], rng: torch.Generator | None
) -> torch.Tensor:
    r"""Get the tensor of a parameter that has to be a tensor.

    Args:
        value: A number or a tensor.
        size: The shape of the tensor of a number.
        rng: An optional random number generator.

    Returns:
        ``value`` if it is a tensor, otherwise a tensor filled with it on
            the device of ``rng``.
    """
    if isinstance(value, torch.Tensor):
        return value
    return torch.full(tuple(size), value, device=get_device(rng))


def _transform(
    function: Callable[[torch.Tensor], torch.Tensor], value: float | torch.Tensor
) -> float | torch.Tensor:
    r"""Apply a ``torch`` function to a parameter.

    Args:
        function: The function.
        value: A number or a tensor.

    Returns:
        The result for a tensor. For a number, the number computed on the
            CPU with the default floating data type, so it is the same as
            for a tensor.
    """
    if isinstance(value, torch.Tensor):
        return function(value)
    return function(torch.tensor(value, dtype=torch.get_default_dtype(), device="cpu")).item()


def _clamp(
    values: torch.Tensor, low: float | torch.Tensor, high: float | torch.Tensor
) -> torch.Tensor:
    r"""Clamp values to bounds that are numbers or tensors.

    Args:
        values: The values.
        low: The minimum values.
        high: The maximum values.

    Returns:
        The clamped values.
    """
    if not isinstance(low, torch.Tensor) and not isinstance(high, torch.Tensor):
        return values.clamp(low, high)
    low, high = (
        bound if isinstance(bound, torch.Tensor) else values.new_full((), bound)
        for bound in (low, high)
    )
    return values.clamp(low, high)
