r"""Contain functions to sample values from continuous uni-variate
distribution supported on a bounded interval."""

from __future__ import annotations

__all__ = [
    "asinh_uniform",
    "log_uniform",
    "rand_asinh_uniform",
    "rand_log_uniform",
    "rand_trunc_cauchy",
    "rand_trunc_exponential",
    "rand_trunc_half_cauchy",
    "rand_trunc_half_normal",
    "rand_trunc_log_normal",
    "rand_trunc_normal",
    "rand_uniform",
    "trunc_cauchy",
    "trunc_exponential",
    "trunc_half_cauchy",
    "trunc_half_normal",
    "trunc_log_normal",
    "trunc_normal",
    "uniform",
]

import math

import torch

from startorch.random.laws import (
    CAUCHY,
    EXPONENTIAL,
    HALF_CAUCHY,
    HALF_NORMAL,
    NORMAL,
    sample_truncated,
)
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import check_ordered, check_positive, check_same_shape


def rand_trunc_cauchy(
    size: list[int] | tuple[int, ...],
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    min_value: float = -2.0,
    max_value: float = 2.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated
    Cauchy distribution.

    Args:
        size: The tensor shape.
        loc: The location of the Cauchy distribution.
        scale: The scale of the Cauchy distribution.
        min_value: The minimum value.
        max_value: The maximum value.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a truncated Cauchy
            distribution

    Raises:
        ValueError: if the ``max_value`` and ``min_value`` parameters
            are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_trunc_cauchy
    >>> rand_trunc_cauchy((2, 3), loc=1.0, scale=2.0, min_value=-3.0, max_value=3.0)
    tensor([[...]])

    ```
    """
    if scale <= 0:
        msg = f"scale has to be greater than 0 (received: {scale})"
        raise ValueError(msg)
    if max_value < min_value:
        msg = f"`max_value` ({max_value}) has to be greater or equal to `min_value` ({min_value})"
        raise ValueError(msg)
    return sample_truncated(
        CAUCHY,
        loc=loc,
        scale=scale,
        min_value=min_value,
        max_value=max_value,
        size=size,
        rng=rng,
    )


def trunc_cauchy(
    *,
    loc: torch.Tensor,
    scale: torch.Tensor,
    min_value: torch.Tensor,
    max_value: torch.Tensor,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated
    Cauchy distribution.

    Args:
        loc: The location/median of the Cauchy distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        scale: The scale of the Cauchy distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        min_value: The minimum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        max_value: The maximum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a truncated Cauchy distribution

    Raises:
        ValueError: if the ``loc``, ``scale``, ``max_value`` and
            ``min_value`` parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import trunc_cauchy
    >>> trunc_cauchy(
    ...     loc=torch.tensor([1.0, 0.0, -1.0]),
    ...     scale=torch.tensor([1.0, 3.0, 5.0]),
    ...     min_value=torch.tensor([-5.0, -10.0, -15.0]),
    ...     max_value=torch.tensor([5.0, 10.0, 15.0]),
    ... )
    tensor([...])

    ```
    """
    check_same_shape(loc=loc, scale=scale, min_value=min_value, max_value=max_value)
    check_positive(scale, "scale")
    check_ordered(min_value, max_value, "min_value", "max_value")
    return sample_truncated(
        CAUCHY,
        loc=loc,
        scale=scale,
        min_value=min_value,
        max_value=max_value,
        size=loc.shape,
        rng=rng,
    )


def rand_trunc_exponential(
    size: list[int] | tuple[int, ...],
    *,
    rate: float = 1.0,
    max_value: float = 5.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated
    Exponential distribution.

    Args:
        size: The tensor shape.
        rate: The rate of the Exponential distribution.
        max_value: The maximum value.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a truncated
            Exponential distribution

    Raises:
        ValueError: if the ``max_value`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_trunc_exponential
    >>> rand_trunc_exponential((2, 3), rate=1.0, max_value=3.0)
    tensor([[...]])

    ```
    """
    if rate <= 0:
        msg = f"rate has to be greater than 0 (received: {rate})"
        raise ValueError(msg)
    if max_value <= 0:
        msg = f"`max_value` has to be greater than 0 (received: {max_value})"
        raise ValueError(msg)
    return sample_truncated(
        EXPONENTIAL,
        loc=0.0,
        scale=1.0 / rate,
        min_value=0.0,
        max_value=max_value,
        size=size,
        rng=rng,
    )


def trunc_exponential(
    rate: torch.Tensor,
    max_value: torch.Tensor,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated
    Exponential distribution.

    Args:
        rate: The rate of the Exponential distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        max_value: The maximum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a truncated Exponential distribution.

    Raises:
        ValueError: if the ``rate`` and ``max_value`` parameter are not
            valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import trunc_exponential
    >>> trunc_exponential(
    ...     rate=torch.tensor([1.0, 3.0, 5.0]),
    ...     max_value=torch.tensor([5.0, 10.0, 15.0]),
    ... )
    tensor([...])

    ```
    """
    check_same_shape(rate=rate, max_value=max_value)
    check_positive(rate, "rate")
    check_positive(max_value, "max_value")
    return sample_truncated(
        EXPONENTIAL,
        loc=0.0,
        scale=rate.double().reciprocal(),
        min_value=0.0,
        max_value=max_value,
        size=rate.shape,
        rng=rng,
    )


def rand_trunc_half_cauchy(
    size: list[int] | tuple[int, ...],
    *,
    scale: float = 1.0,
    max_value: float = 4.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated half-
    Cauchy distribution.

    Args:
        size: The tensor shape.
        scale: The scale of the half-Cauchy distribution.
        max_value: The maximum value.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a truncated
            half-Cauchy distribution.

    Raises:
        ValueError: if the ``max_value`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_trunc_half_cauchy
    >>> rand_trunc_half_cauchy((2, 3), scale=1.0, max_value=3.0)
    tensor([[...]])

    ```
    """
    if scale <= 0:
        msg = f"scale has to be greater than 0 (received: {scale})"
        raise ValueError(msg)
    if max_value <= 0:
        msg = f"`max_value` has to be greater than 0 (received: {max_value})"
        raise ValueError(msg)
    return sample_truncated(
        HALF_CAUCHY,
        loc=0.0,
        scale=scale,
        min_value=0.0,
        max_value=max_value,
        size=size,
        rng=rng,
    )


def trunc_half_cauchy(
    scale: torch.Tensor,
    max_value: torch.Tensor,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated half-
    Cauchy distribution.

    Args:
        scale: The scale of the half-Cauchy distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        max_value: The maximum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a truncated Cauchy distribution.

    Raises:
        ValueError: if the ``scale`` and ``max_value`` parameter are
            not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import trunc_half_cauchy
    >>> trunc_half_cauchy(
    ...     scale=torch.tensor([1.0, 3.0, 5.0]),
    ...     max_value=torch.tensor([5.0, 10.0, 15.0]),
    ... )
    tensor([...])

    ```
    """
    check_same_shape(scale=scale, max_value=max_value)
    check_positive(scale, "scale")
    check_positive(max_value, "max_value")
    return sample_truncated(
        HALF_CAUCHY,
        loc=0.0,
        scale=scale,
        min_value=0.0,
        max_value=max_value,
        size=scale.shape,
        rng=rng,
    )


def rand_trunc_half_normal(
    size: list[int] | tuple[int, ...],
    *,
    std: float = 1.0,
    max_value: float = 5.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated half-
    Normal distribution.

    Args:
        size: The tensor shape.
        std: The standard deviation of the half-Normal
            distribution.
        max_value: The maximum value.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a truncated
            half-Normal distribution.

    Raises:
        ValueError: if the ``max_value`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_trunc_half_normal
    >>> rand_trunc_half_normal((2, 3), std=1.0, max_value=3.0)
    tensor([[...]])

    ```
    """
    if std <= 0:
        msg = f"std has to be greater than 0 (received: {std})"
        raise ValueError(msg)
    if max_value <= 0:
        msg = f"`max_value` has to be greater than 0 (received: {max_value})"
        raise ValueError(msg)
    return sample_truncated(
        HALF_NORMAL,
        loc=0.0,
        scale=std,
        min_value=0.0,
        max_value=max_value,
        size=size,
        rng=rng,
    )


def trunc_half_normal(
    std: torch.Tensor,
    max_value: torch.Tensor,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated half-
    Normal distribution.

    Args:
        std: The standard deviation of the half-Normal
            distribution. It must be a float tensor of shape
            ``(d0, d1, ..., dn)``.
        max_value: The maximum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a truncated half-Normal distribution.

    Raises:
        ValueError: if the ``std`` and ``max_value`` parameters are not
            valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import trunc_half_normal
    >>> trunc_half_normal(
    ...     std=torch.tensor([1.0, 3.0, 5.0]), max_value=torch.tensor([5.0, 10.0, 15.0])
    ... )
    tensor([...])

    ```
    """
    check_same_shape(std=std, max_value=max_value)
    check_positive(std, "std")
    check_positive(max_value, "max_value")
    return sample_truncated(
        HALF_NORMAL,
        loc=0.0,
        scale=std,
        min_value=0.0,
        max_value=max_value,
        size=std.shape,
        rng=rng,
    )


def rand_trunc_log_normal(
    size: list[int] | tuple[int, ...],
    *,
    mean: float = 0.0,
    std: float = 1.0,
    min_value: float = 0.0,
    max_value: float = 5.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated log-
    Normal distribution.

    Args:
        size: The tensor shape.
        mean: The mean of the underlying Normal distribution.
        std: The standard deviation of the underlying Normal
            distribution.
        min_value: The minimum value.
        max_value: The maximum value.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a truncated log-Normal
            distribution.

    Raises:
        ValueError: if the ``min_value`` and ``max_value`` parameters
            are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_trunc_log_normal
    >>> rand_trunc_log_normal((2, 3), mean=0.0, std=1.0, min_value=1.0, max_value=4.0)
    tensor([[...]])

    ```
    """
    if std <= 0:
        msg = f"std has to be greater than 0 (received: {std})"
        raise ValueError(msg)
    if max_value < min_value:
        msg = f"`max_value` ({max_value}) has to be greater or equal to `min_value` ({min_value})"
        raise ValueError(msg)
    return _sample_truncated_log_normal(
        mean=mean, std=std, min_value=min_value, max_value=max_value, size=size, rng=rng
    )


def trunc_log_normal(
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    min_value: torch.Tensor,
    max_value: torch.Tensor,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated log-
    Normal distribution.

    Args:
        mean: The mean of the underlying Normal distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        std: The standard deviation of the underlying Normal
            distribution. It must be a float tensor of shape
            ``(d0, d1, ..., dn)``.
        min_value: The minimum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        max_value: The maximum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a truncated log-Normal distribution.

    Raises:
        ValueError: if the ``mean``, ``std``, ``min_value`` and
            ``max_value`` parameters are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import trunc_log_normal
    >>> trunc_log_normal(
    ...     mean=torch.tensor([-1.0, 0.0, 1.0]),
    ...     std=torch.tensor([1.0, 3.0, 5.0]),
    ...     min_value=torch.tensor([0.0, 1.0, 2.0]),
    ...     max_value=torch.tensor([5.0, 10.0, 15.0]),
    ... )
    tensor([...])

    ```
    """
    check_same_shape(mean=mean, std=std, min_value=min_value, max_value=max_value)
    check_positive(std, "std")
    check_ordered(min_value, max_value, "min_value", "max_value")
    return _sample_truncated_log_normal(
        mean=mean, std=std, min_value=min_value, max_value=max_value, size=mean.shape, rng=rng
    )


def rand_trunc_normal(
    size: list[int] | tuple[int, ...],
    *,
    mean: float = 0.0,
    std: float = 1.0,
    min_value: float = -3.0,
    max_value: float = 3.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated
    Normal distribution.

    Args:
        size: The tensor shape.
        mean: The mean of the Normal distribution.
        std: The standard deviation of the Normal
            distribution.
        min_value: The minimum value.
        max_value: The maximum value.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a truncated Normal
            distribution.

    Raises:
        ValueError: if the ``min_value`` and  ``max_value`` parameters
            are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_trunc_normal
    >>> rand_trunc_normal((2, 3), mean=1.0, std=2.0, min_value=-5.0, max_value=5.0)
    tensor([[...]])

    ```
    """
    if std <= 0:
        msg = f"std has to be greater than 0 (received: {std})"
        raise ValueError(msg)
    if max_value < min_value:
        msg = f"`max_value` ({max_value}) has to be greater or equal to `min_value` ({min_value})"
        raise ValueError(msg)
    return sample_truncated(
        NORMAL,
        loc=mean,
        scale=std,
        min_value=min_value,
        max_value=max_value,
        size=size,
        rng=rng,
    )


def trunc_normal(
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    min_value: torch.Tensor,
    max_value: torch.Tensor,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a truncated
    Normal distribution.

    Args:
        mean: The mean of the Normal distribution.
            It must be a float tensor of shape ``(d0, d1, ..., dn)``.
        std: The standard deviation of the Normal
            distribution. It must be a float tensor of shape
            ``(d0, d1, ..., dn)``.
        min_value: The minimum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        max_value: The maximum value. It must be a float
            tensor of shape ``(d0, d1, ..., dn)``.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a truncated Normal distribution.

    Raises:
        ValueError: if the ``min_value`` and  ``max_value`` parameters
            are not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import trunc_normal
    >>> trunc_normal(
    ...     mean=torch.tensor([1.0, 0.0, -1.0]),
    ...     std=torch.tensor([1.0, 3.0, 5.0]),
    ...     min_value=torch.tensor([-5.0, -10.0, -15.0]),
    ...     max_value=torch.tensor([5.0, 10.0, 15.0]),
    ... )
    tensor([...])

    ```
    """
    check_same_shape(mean=mean, std=std, min_value=min_value, max_value=max_value)
    check_positive(std, "std")
    check_ordered(min_value, max_value, "min_value", "max_value")
    return sample_truncated(
        NORMAL,
        loc=mean,
        scale=std,
        min_value=min_value,
        max_value=max_value,
        size=mean.shape,
        rng=rng,
    )


def rand_uniform(
    size: list[int] | tuple[int, ...],
    *,
    low: float = 0.0,
    high: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a uniform
    distribution.

    Args:
        size: The tensor shape.
        low: The minimum value (inclusive).
        high: The maximum value (exclusive).
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a uniform
            distribution.

    Raises:
        ValueError: if the ``low`` and  ``high`` parameters  are not
            valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_uniform
    >>> rand_uniform((2, 3), low=-1.0, high=2.0)
    tensor([[...]])

    ```
    """
    if high < low:
        msg = f"`high` ({high}) has to be greater or equal to `low` ({low})"
        raise ValueError(msg)
    values = torch.rand(size=size, generator=rng, device=get_generator_device(rng))
    return values.mul(high - low).add(low).clamp(min=low, max=high)


def uniform(
    low: torch.Tensor, high: torch.Tensor, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a uniform
    distribution.

    Unlike ``rand_uniform``, this function allows to sample values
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
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a uniform distribution where the minimum and
            maximum values are given as input.

    Raises:
        ValueError: if the input tensor shapes do not match or if at
            least one value in ``low`` tensor is higher than its
            associated high value in ``high``

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import uniform
    >>> uniform(low=torch.tensor([-1.0, 0.0, 1.0]), high=torch.tensor([1.0, 3.0, 5.0]))
    tensor([...])

    ```
    """
    check_same_shape(low=low, high=high)
    check_ordered(low, high, "low", "high")
    values = torch.rand(size=high.shape, generator=rng, device=get_generator_device(rng))
    return values.mul(high - low).add(low).clamp(min=low, max=high)


def rand_log_uniform(
    size: list[int] | tuple[int, ...],
    *,
    low: float,
    high: float,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a uniform
    distribution in the log space.

    Args:
        size: The tensor shape.
        low: The minimum value (inclusive).
            This value needs to be positive.
        high: The maximum value (exclusive).
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a uniform distribution
            in the log space.

    Raises:
        ValueError: if ``low`` is not greater than 0 or if ``high``
            is lower than ``low``.

    Example usage:

    ```pycon

    >>> from startorch.random import rand_log_uniform
    >>> rand_log_uniform((2, 3), low=0.1, high=1000.0)
    tensor([[...]])

    ```
    """
    if low <= 0:
        msg = f"`low` ({low}) has to be greater than 0"
        raise ValueError(msg)
    if high < low:
        msg = f"`high` ({high}) has to be greater or equal to `low` ({low})"
        raise ValueError(msg)
    log_low = math.log(low)
    values = torch.rand(size=size, generator=rng, device=get_generator_device(rng))
    return values.mul(math.log(high) - log_low).add(log_low).exp().clamp(min=low, max=high)


def log_uniform(
    low: torch.Tensor, high: torch.Tensor, rng: torch.Generator | None = None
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
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a uniform distribution in the log space where
            the minimum and maximum values are given as input.

    Raises:
        ValueError: if the shapes of ``low`` and ``high`` are
            different, if a value of ``low`` is not greater than 0 or
            if a value of ``high`` is lower than the associated value
            of ``low``.

    Example usage:

    ```pycon

    >>> from startorch.random import log_uniform
    >>> log_uniform(low=torch.tensor([0.01, 0.1, 1.0]), high=torch.tensor([1.0, 10.0, 100.0]))
    tensor([...])

    ```
    """
    check_same_shape(low=low, high=high)
    check_positive(low, "low")
    check_ordered(low, high, "low", "high")
    values = torch.rand(size=high.shape, generator=rng, device=get_generator_device(rng))
    log_low = low.log()
    return values.mul(high.log() - log_low).add(log_low).exp().clamp(min=low, max=high)


def rand_asinh_uniform(
    size: list[int] | tuple[int, ...],
    *,
    low: float,
    high: float,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a uniform
    distribution in the inverse hyperbolic sine space.

    Args:
        size: The tensor shape.
        low: The minimum value (inclusive).
            This value needs to be positive.
        high: The maximum value (exclusive).
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a uniform distribution
            in the inverse hyperbolic sine space.

    Raises:
        ValueError: if the ``low`` and  ``high`` parameters  are not
            valid.

    Example usage:

    ```pycon

    >>> from startorch.random import rand_asinh_uniform
    >>> rand_asinh_uniform((2, 3), low=-1000.0, high=1000.0)
    tensor([[...]])

    ```
    """
    if high < low:
        msg = f"`high` ({high}) has to be greater or equal to `low` ({low})"
        raise ValueError(msg)
    asinh_low = math.asinh(low)
    values = torch.rand(size=size, generator=rng, device=get_generator_device(rng))
    return values.mul(math.asinh(high) - asinh_low).add(asinh_low).sinh().clamp(min=low, max=high)


def asinh_uniform(
    low: torch.Tensor, high: torch.Tensor, rng: torch.Generator | None = None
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
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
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
    check_same_shape(low=low, high=high)
    check_ordered(low, high, "low", "high")
    values = torch.rand(size=high.shape, generator=rng, device=get_generator_device(rng))
    asinh_low = low.asinh()
    return values.mul(high.asinh() - asinh_low).add(asinh_low).sinh().clamp(min=low, max=high)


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
    check_positive(max_value, "max_value")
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
