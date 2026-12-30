r"""Contain the functions that sample tensors from the laws, one function
per law.

Every function returns values of the default floating data type, on the
device of ``rng`` (the default device of torch if ``rng`` is ``None``),
whatever the data type and the device of its parameters.
"""

from __future__ import annotations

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

import math

import torch

from startorch.random.laws import (
    CAUCHY,
    EXPONENTIAL,
    HALF_CAUCHY,
    HALF_NORMAL,
    LAPLACE,
    NORMAL,
    sample_between,
    sample_truncated,
)
from startorch.utils.device import get_device
from startorch.utils.tensor import compute_cholesky
from startorch.utils.validation import (
    validate_all_finite,
    validate_finite_width,
    validate_integer,
    validate_ordered,
    validate_positive,
    validate_probability,
    validate_same_shape,
)


def student_t(
    df: torch.Tensor,
    loc: torch.Tensor,
    scale: torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Student's t
    distribution.

    Args:
        df: The degrees of freedom, greater than 0.
        loc: The location, with the same shape as ``df``.
        scale: The scale, greater than 0, with the same shape as
            ``df``.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the shapes differ, if a parameter is not finite
            or if ``df`` or ``scale`` is not greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import student_t
    >>> student_t(torch.full((3,), 5.0), torch.zeros(3), torch.ones(3))
    tensor([...])

    ```
    """
    df, loc, scale = _prepare(rng, df=df, loc=loc, scale=scale)
    validate_positive(df, "df")
    validate_positive(scale, "scale")
    values = torch.randn(df.shape, generator=rng, device=get_device(rng))
    # a chi-squared value with ``df`` degrees of freedom is 2 * Gamma(df / 2)
    chi2 = 2.0 * torch._standard_gamma(df / 2.0, generator=rng)
    return values.mul((df / chi2).sqrt()).mul(scale).add(loc)


def uniform(
    low: torch.Tensor, high: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a uniform
    distribution.

    This function allows to sample values
    from different uniform distributions at the same time.
    The shape of the ``low`` and ``high`` tensors are used to infer
    the output size.

    Args:
        low: The minimum values (inclusive). It must be a
            float tensor of shape ``(d0, d1, ..., dn)``.
        high: The maximum values (exclusive). It must be a
            float tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of the default floating data type and shape
            ``(d0, d1, ..., dn)``, on the device of ``rng``, filled with values
            sampled from a uniform distribution where the minimum and
            maximum values are given as input.

    Raises:
        ValueError: if the input tensor shapes do not match, if a
            value is not finite, if at
            least one value in ``low`` tensor is higher than its
            associated high value in ``high``, or if ``high - low``
            overflows the data type.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import uniform
    >>> uniform(low=torch.tensor([-1.0, 0.0, 1.0]), high=torch.tensor([1.0, 3.0, 5.0]))
    tensor([...])

    ```
    """
    low, high = _prepare(rng, low=low, high=high)
    validate_ordered(low, high, "low", "high")
    validate_finite_width(low, high, "low", "high")
    values = torch.rand(size=high.shape, generator=rng, device=get_device(rng))
    return values.mul(high - low).add(low).clamp(min=low, max=high)


def log_uniform(
    low: torch.Tensor, high: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a uniform
    distribution in the log space.

    Args:
        low: The minimum values (inclusive). It must be a
            float tensor of shape ``(d0, d1, ..., dn)`` with
            positive values.
        high: The maximum values (exclusive). It must be a
            float tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of the default floating data type and shape
            ``(d0, d1, ..., dn)``, on the device of ``rng``, filled with values
            sampled from a uniform distribution in the log space where
            the minimum and maximum values are given as input.

    Raises:
        ValueError: if the shapes of ``low`` and ``high`` are
            different, if a value is not finite, if a value of ``low`` is not greater than 0 or
            if a value of ``high`` is lower than the associated value
            of ``low``.

    Example usage:

    ```pycon

    >>> from startorch.random import log_uniform
    >>> log_uniform(low=torch.tensor([0.01, 0.1, 1.0]), high=torch.tensor([1.0, 10.0, 100.0]))
    tensor([...])

    ```
    """
    low, high = _prepare(rng, low=low, high=high)
    validate_positive(low, "low")
    validate_ordered(low, high, "low", "high")
    values = torch.rand(size=high.shape, generator=rng, device=get_device(rng))
    log_low = low.log()
    return values.mul(high.log() - log_low).add(log_low).exp().clamp(min=low, max=high)


def asinh_uniform(
    low: torch.Tensor, high: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a uniform
    distribution in the inverse hyperbolic sine space.

    Args:
        low: The minimum values (inclusive). It must be a
            float tensor of shape ``(d0, d1, ..., dn)``.
        high: The maximum values (exclusive). It must be a
            float tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of the default floating data type and shape
            ``(d0, d1, ..., dn)``, on the device of ``rng``, filled with values
            sampled from a uniform distribution in the inverse
            hyperbolic sine space where the minimum and maximum values
            are given as input.

    Raises:
        ValueError: if the ``low`` and  ``high`` parameters  are not
            valid.

    Example usage:

    ```pycon

    >>> from startorch.random import asinh_uniform
    >>> asinh_uniform(
    ...     low=torch.tensor([-10.0, 0.0, 1.0]),
    ...     high=torch.tensor([1.0, 10.0, 100.0]),
    ... )
    tensor([...])

    ```
    """
    low, high = _prepare(rng, low=low, high=high)
    validate_ordered(low, high, "low", "high")
    values = torch.rand(size=high.shape, generator=rng, device=get_device(rng))
    asinh_low = low.asinh()
    return values.mul(high.asinh() - asinh_low).add(asinh_low).sinh().clamp(min=low, max=high)


def bernoulli(prob: torch.Tensor, *, rng: torch.Generator | None = None) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Bernoulli
    distribution.

    Args:
        prob: The probability of 1, in ``[0, 1]``.
        rng: An optional random number generator.

    Returns:
        A tensor of 0 and 1 of the default floating data type, with the
            shape of ``prob``, on the device of ``rng``.

    Raises:
        ValueError: if a value of ``prob`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import bernoulli
    >>> bernoulli(torch.tensor([0.0, 1.0]))
    tensor([0., 1.])

    ```
    """
    (prob,) = _prepare(rng, prob=prob)
    validate_probability(prob, "prob")
    return torch.bernoulli(prob, generator=rng)


def beta(
    alpha: torch.Tensor, beta: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Beta
    distribution.

    Args:
        alpha: The first concentration, greater than 0.
        beta: The second concentration, greater than 0, with the same
            shape as ``alpha``.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type in ``[0, 1]``, with
            the shape of the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the shapes differ or if a parameter is not
            greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import beta
    >>> beta(torch.ones(3), torch.ones(3))
    tensor([...])

    ```
    """
    alpha, beta = _prepare(rng, alpha=alpha, beta=beta)
    validate_positive(alpha, "alpha")
    validate_positive(beta, "beta")
    concentration = torch.stack([alpha, beta], dim=-1)
    return torch._sample_dirichlet(concentration, generator=rng)[..., 0]


def binomial(
    num_trials: torch.Tensor, prob: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Binomial
    distribution.

    Each value is the number of successes of ``num_trials`` independent
    trials.

    Args:
        num_trials: The number of trials, a non-negative integer.
        prob: The probability of success of a trial, in ``[0, 1]``,
            with the same shape as ``num_trials``.
        rng: An optional random number generator.

    Returns:
        A tensor of integers with the default floating data type, with
            the shape of the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the shapes differ, if a value of ``num_trials``
            is not a non-negative integer or if a value of ``prob`` is
            not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import binomial
    >>> binomial(torch.tensor([5.0, 3.0]), torch.tensor([1.0, 0.0]))
    tensor([5., 0.])

    ```
    """
    num_trials, prob = _prepare(rng, num_trials=num_trials, prob=prob)
    validate_integer(num_trials, "num_trials", low=0)
    validate_probability(prob, "prob")
    return torch.binomial(num_trials, prob, generator=rng)


def cauchy(
    loc: torch.Tensor,
    scale: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Cauchy
    distribution.

    Args:
        loc: The location of the distribution.
        scale: The scale, greater than 0. It has the same shape
            as ``loc``.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import cauchy
    >>> cauchy(torch.zeros(3), torch.ones(3))
    tensor([...])

    ```
    """
    loc, scale = _prepare(rng, loc=loc, scale=scale)
    validate_positive(scale, "scale")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        values = torch.empty(loc.shape, device=get_device(rng))
        return values.cauchy_(generator=rng).mul(scale).add(loc)
    return sample_between(CAUCHY, loc, scale, min_value=min_value, max_value=max_value, rng=rng)


def multivariate_normal(
    mean: torch.Tensor, covariance: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with vectors sampled from a multivariate
    Normal distribution.

    Args:
        mean: The means, a tensor of shape ``(*batch, d)``.
        covariance: The covariance matrix shared by all the vectors, of
            shape ``(d, d)``, symmetric and positive definite.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            ``mean``, on the device of ``rng``.

    Raises:
        ValueError: if ``mean`` has no dimension or is not finite, or if
            ``covariance`` is not a valid ``(d, d)`` covariance matrix.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import multivariate_normal
    >>> multivariate_normal(torch.zeros(4, 2), torch.tensor([[1.0, 0.5], [0.5, 1.0]]))
    tensor([[...]])

    ```
    """
    (mean,) = _prepare(rng, mean=mean)
    factor = compute_cholesky(covariance)
    if mean.shape[-1:] != factor.shape[:1]:
        msg = (
            f"The last dimension of `mean` (shape: {tuple(mean.shape)}) has to be the size of "
            f"`covariance` (shape: {tuple(factor.shape)})"
        )
        raise ValueError(msg)
    noise = torch.randn(mean.shape, generator=rng, device=get_device(rng))
    return noise @ factor.to(mean).T + mean


def negative_binomial(
    num_successes: torch.Tensor, prob: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a negative
    Binomial distribution.

    Each value is the number of failures before ``num_successes``
    successes, so the mean is ``num_successes * (1 - prob) / prob``.
    ``num_successes`` does not have to be an integer. The values are
    sampled from a Poisson distribution whose rate follows a Gamma
    distribution.

    Args:
        num_successes: The number of successes, greater than 0.
        prob: The probability of success of a trial, in ``(0, 1]``,
            with the same shape as ``num_successes``.
        rng: An optional random number generator.

    Returns:
        A tensor of integers with the default floating data type, with
            the shape of the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the shapes differ, if a value of
            ``num_successes`` is not greater than 0, if a value of
            ``prob`` is not in ``(0, 1]`` or if a sampled rate
            overflows the data type.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import negative_binomial
    >>> negative_binomial(torch.tensor([5.0, 3.0]), torch.tensor([1.0, 1.0]))
    tensor([0., 0.])

    ```
    """
    num_successes, prob = _prepare(rng, num_successes=num_successes, prob=prob)
    validate_positive(num_successes, "num_successes")
    validate_positive(prob, "prob")
    validate_probability(prob, "prob")
    rate = torch._standard_gamma(num_successes, generator=rng) * (1 - prob) / prob
    # ``torch.poisson`` returns a meaningless value for an infinite rate
    validate_all_finite(rate, "rate")
    return torch.poisson(rate, generator=rng)


def normal(
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Normal
    distribution.

    Args:
        mean: The mean of the distribution.
        std: The standard deviation, greater than 0. It has the
            same shape as ``mean``.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import normal
    >>> normal(torch.zeros(3), torch.ones(3))
    tensor([...])

    ```
    """
    mean, std = _prepare(rng, mean=mean, std=std)
    validate_positive(std, "std")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        values = torch.randn(mean.shape, generator=rng, device=get_device(rng))
        return values.mul(std).add(mean)
    return sample_between(NORMAL, mean, std, min_value=min_value, max_value=max_value, rng=rng)


def dirichlet(concentration: torch.Tensor, *, rng: torch.Generator | None = None) -> torch.Tensor:
    r"""Create a tensor filled with vectors sampled from a Dirichlet
    distribution.

    Each vector has non-negative values whose sum is 1.

    Args:
        concentration: The concentrations, greater than 0, of shape
            ``(*batch, d)``.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            ``concentration``, on the device of ``rng``.

    Raises:
        ValueError: if ``concentration`` has no dimension or if a value
            is not finite or not greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import dirichlet
    >>> dirichlet(torch.ones(2, 3))
    tensor([[...]])

    ```
    """
    (concentration,) = _prepare(rng, concentration=concentration)
    if concentration.ndim == 0:
        msg = "`concentration` has to have at least 1 dimension"
        raise ValueError(msg)
    validate_positive(concentration, "concentration")
    return torch._sample_dirichlet(concentration, generator=rng)


def exponential(
    rate: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from an Exponential
    distribution.

    Args:
        rate: The rate, greater than 0.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import exponential
    >>> exponential(torch.ones(3))
    tensor([...])

    ```
    """
    (rate,) = _prepare(rng, rate=rate)
    validate_positive(rate, "rate")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        values = torch.empty(rate.shape, device=get_device(rng))
        return values.exponential_(generator=rng) / rate
    if max_value is not None:
        validate_positive(max_value, "max_value")
    return sample_between(
        EXPONENTIAL,
        torch.zeros_like(rate),
        rate.double().reciprocal(),
        min_value=min_value,
        max_value=max_value,
        rng=rng,
    )


def gamma(
    concentration: torch.Tensor, rate: torch.Tensor, *, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Gamma
    distribution.

    The mean is ``concentration / rate``.

    Args:
        concentration: The concentration (shape), greater than 0.
        rate: The rate (inverse scale), greater than 0, with the same
            shape as ``concentration``.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the shapes differ or if a parameter is not
            greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import gamma
    >>> gamma(torch.ones(3), torch.ones(3))
    tensor([...])

    ```
    """
    concentration, rate = _prepare(rng, concentration=concentration, rate=rate)
    validate_positive(concentration, "concentration")
    validate_positive(rate, "rate")
    return torch._standard_gamma(concentration, generator=rng) / rate


def half_cauchy(
    scale: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Cauchy
    distribution.

    Args:
        scale: The scale, greater than 0.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import half_cauchy
    >>> half_cauchy(torch.ones(3))
    tensor([...])

    ```
    """
    (scale,) = _prepare(rng, scale=scale)
    validate_positive(scale, "scale")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        return cauchy(torch.zeros_like(scale), scale, rng=rng).abs()
    if max_value is not None:
        validate_positive(max_value, "max_value")
    loc = torch.zeros_like(scale)
    return sample_between(
        HALF_CAUCHY, loc, scale, min_value=min_value, max_value=max_value, rng=rng
    )


def half_normal(
    std: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Normal
    distribution.

    Args:
        std: The standard deviation of the underlying Normal
            distribution, greater than 0.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import half_normal
    >>> half_normal(torch.ones(3))
    tensor([...])

    ```
    """
    (std,) = _prepare(rng, std=std)
    validate_positive(std, "std")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        return normal(torch.zeros_like(std), std, rng=rng).abs()
    if max_value is not None:
        validate_positive(max_value, "max_value")
    loc = torch.zeros_like(std)
    return sample_between(HALF_NORMAL, loc, std, min_value=min_value, max_value=max_value, rng=rng)


def laplace(
    loc: torch.Tensor,
    scale: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Laplace
    distribution.

    Args:
        loc: The location of the distribution.
        scale: The scale, greater than 0. It has the same shape
            as ``loc``.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import laplace
    >>> laplace(torch.zeros(3), torch.ones(3))
    tensor([...])

    ```
    """
    loc, scale = _prepare(rng, loc=loc, scale=scale)
    validate_positive(scale, "scale")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        # the difference of two Exponential values follows a Laplace law
        first = torch.empty(loc.shape, device=get_device(rng)).exponential_(generator=rng)
        second = torch.empty(loc.shape, device=get_device(rng)).exponential_(generator=rng)
        return (first - second).mul(scale).add(loc)
    return sample_between(LAPLACE, loc, scale, min_value=min_value, max_value=max_value, rng=rng)


def log_normal(
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a log-Normal
    distribution.

    Args:
        mean: The mean of the underlying Normal distribution.
        std: The standard deviation of the underlying Normal
            distribution, greater than 0.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import log_normal
    >>> log_normal(torch.zeros(3), torch.ones(3))
    tensor([...])

    ```
    """
    mean, std = _prepare(rng, mean=mean, std=std)
    validate_positive(std, "std")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        return normal(mean, std, rng=rng).exp()
    if max_value is not None:
        validate_positive(max_value, "max_value")
    low, high = _fill_bounds(mean, min_value, max_value)
    return _sample_truncated_log_normal(
        mean=mean, std=std, min_value=low, max_value=high, size=mean.shape, rng=rng
    )


def pareto(
    concentration: torch.Tensor,
    scale: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Pareto
    distribution.

    The values are greater or equal to ``scale``. A value is
    ``scale * exp(e / concentration)``, where ``e`` follows an
    Exponential distribution of rate 1.

    Args:
        concentration: The concentration (tail index), greater than 0.
        scale: The scale (the minimum value of the law), greater than 0,
            with the same shape as ``concentration``.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape, greater or equal to ``scale``.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid, or if ``max_value``
            is lower than ``scale``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import pareto
    >>> pareto(torch.full((3,), 2.0), torch.ones(3))
    tensor([...])

    ```
    """
    concentration, scale = _prepare(rng, concentration=concentration, scale=scale)
    validate_positive(concentration, "concentration")
    validate_positive(scale, "scale")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        values = torch.empty(scale.shape, device=get_device(rng)).exponential_(generator=rng)
        return values.div(concentration).exp().mul(scale)
    low, high = _fill_bounds(scale, min_value, max_value)
    validate_ordered(scale, high, "scale", "max_value")
    k, s = concentration.double(), scale.double()
    low, high = torch.maximum(low.double(), s), high.double()
    values = sample_truncated(
        EXPONENTIAL,
        loc=0.0,
        scale=1.0,
        min_value=(low / s).log() * k,
        max_value=(high / s).log() * k,
        size=scale.shape,
        rng=rng,
        dtype=torch.float64,
    )
    return values.div(k).exp().mul(s).clamp(min=low, max=high).to(scale.dtype)


def poisson(rate: torch.Tensor, *, rng: torch.Generator | None = None) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Poisson
    distribution.

    Args:
        rate: The rate of the Poisson distribution. All the values
            have to be greater than 0.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if at least one value of ``rate`` is not finite or not
            greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import poisson
    >>> poisson(torch.tensor([1.0, 2.0, 3.0]))
    tensor([...])

    ```
    """
    (rate,) = _prepare(rng, rate=rate)
    validate_positive(rate, "rate")
    return torch.poisson(rate, generator=rng)


def weibull(
    concentration: torch.Tensor,
    scale: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Weibull
    distribution.

    A value is ``scale * e ** (1 / concentration)``, where ``e`` follows
    an Exponential distribution of rate 1.

    Args:
        concentration: The concentration (shape), greater than 0.
        scale: The scale, greater than 0, with the same shape as
            ``concentration``.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor of the default floating data type, with the shape of
            the parameters, on the device of ``rng``.

    Raises:
        ValueError: if the parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import weibull
    >>> weibull(torch.full((3,), 2.0), torch.ones(3))
    tensor([...])

    ```
    """
    concentration, scale = _prepare(rng, concentration=concentration, scale=scale)
    validate_positive(concentration, "concentration")
    validate_positive(scale, "scale")
    min_value, max_value = _move_bounds(rng, min_value, max_value)
    if min_value is None and max_value is None:
        values = torch.empty(scale.shape, device=get_device(rng)).exponential_(generator=rng)
        return values.pow(concentration.reciprocal()).mul(scale)
    if max_value is not None:
        validate_positive(max_value, "max_value")
    low, high = _fill_bounds(scale, min_value, max_value)
    low, high = low.double().clamp(min=0), high.double()
    k, s = concentration.double(), scale.double()
    values = sample_truncated(
        EXPONENTIAL,
        loc=0.0,
        scale=1.0,
        min_value=(low / s).pow(k),
        max_value=(high / s).pow(k),
        size=scale.shape,
        rng=rng,
        dtype=torch.float64,
    )
    return values.pow(k.reciprocal()).mul(s).clamp(min=low, max=high).to(scale.dtype)


def _prepare(rng: torch.Generator | None, **parameters: torch.Tensor) -> list[torch.Tensor]:
    r"""Prepare the parameters of a law.

    The parameters are moved to the device of ``rng`` with the default
    floating data type, then checked.

    Args:
        rng: An optional random number generator.
        **parameters: The parameters, by name.

    Returns:
        The parameters, in the order of the arguments.

    Raises:
        ValueError: if the shapes are not all equal, or if a value is
            not finite in the default floating data type.
    """
    validate_same_shape(**parameters)
    device, dtype = get_device(rng), torch.get_default_dtype()
    prepared = []
    for name, parameter in parameters.items():
        value = parameter.to(device=device, dtype=dtype)
        validate_all_finite(value, name)
        prepared.append(value)
    return prepared


def _move_bounds(
    rng: torch.Generator | None, *bounds: torch.Tensor | None
) -> list[torch.Tensor | None]:
    r"""Move the optional bounds of a law to the device of ``rng``.

    Their data type is kept, and they can be infinite.

    Args:
        rng: An optional random number generator.
        *bounds: The bounds, or ``None``.

    Returns:
        The bounds on the device of ``rng``.
    """
    device = get_device(rng)
    return [None if bound is None else bound.to(device) for bound in bounds]


def _fill_bounds(
    like: torch.Tensor, min_value: torch.Tensor | None, max_value: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Replace the missing bounds of a law of positive values, then
    check the bounds.

    Args:
        like: A tensor with the shape, the device and the data type of
            the parameters.
        min_value: The minimum value, or ``None`` for 0.
        max_value: The maximum value, or ``None`` for infinity.

    Returns:
        The minimum and maximum values.

    Raises:
        ValueError: if the shapes differ or if ``min_value`` is higher
            than ``max_value``.
    """
    low = torch.zeros_like(like) if min_value is None else min_value
    high = torch.full_like(like, math.inf) if max_value is None else max_value
    validate_same_shape(parameters=like, min_value=low, max_value=high)
    validate_ordered(low, high, "min_value", "max_value")
    return low, high


def _sample_truncated_log_normal(
    *,
    mean: float | torch.Tensor,
    std: float | torch.Tensor,
    min_value: float | torch.Tensor,
    max_value: float | torch.Tensor,
    size: list[int] | tuple[int, ...],
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a truncated log-Normal distribution.

    Args:
        mean: The mean of the underlying Normal distribution.
        std: The standard deviation of the underlying Normal
            distribution.
        min_value: The minimum value. A value lower or equal to 0
            means that there is no lower bound.
        max_value: The maximum value.
        size: The shape of the output.
        rng: An optional random number generator.

    Returns:
        A tensor of shape ``size``.

    Raises:
        ValueError: if ``max_value`` is not greater than 0 or if the
            interval has no representable probability mass.
    """
    min_value = torch.as_tensor(min_value, dtype=torch.float64)
    max_value = torch.as_tensor(max_value, dtype=torch.float64)
    validate_positive(max_value, "max_value")
    values = sample_truncated(
        NORMAL,
        loc=mean,
        scale=std,
        min_value=min_value.clamp(min=0).log(),
        max_value=max_value.log(),
        size=size,
        rng=rng,
    ).exp()
    return values.clamp(min=min_value.to(values), max=max_value.to(values))
