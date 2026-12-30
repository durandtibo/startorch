r"""Contain functions to sample values from continuous uni-variate
distributions with semi-infinite support."""

from __future__ import annotations

__all__ = [
    "exponential",
    "half_cauchy",
    "half_normal",
    "log_normal",
    "rand_exponential",
    "rand_half_cauchy",
    "rand_half_normal",
    "rand_log_normal",
]


import math

import torch

from startorch.random import cauchy, normal, rand_cauchy, rand_normal
from startorch.random.bounded import _sample_truncated_log_normal
from startorch.random.laws import EXPONENTIAL, HALF_CAUCHY, HALF_NORMAL, sample_between
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import check_ordered, check_positive, check_same_shape


def rand_exponential(
    size: list[int] | tuple[int, ...],
    rate: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from an Exponential
    distribution.

    Args:
        size: The tensor shape.
        rate: The rate of the Exponential distribution.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from an Exponential
            distribution.

    Raises:
        ValueError: if the ``rate`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_exponential
    >>> rand_exponential((2, 3), rate=1.0)
    tensor([[...]])

    ```
    """
    if rate <= 0:
        msg = f"rate has to be greater than 0 (received: {rate})"
        raise ValueError(msg)
    values = torch.empty(*size, device=get_generator_device(rng))
    values.exponential_(rate, generator=rng)
    return values


def exponential(
    rate: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from an Exponential distribution.

    Args:
        rate: The rate, greater than 0.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor with the same shape as the parameters.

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
    check_positive(rate, "rate")
    if min_value is None and max_value is None:
        values = torch.empty_like(rate, dtype=torch.get_default_dtype())
        return values.exponential_(generator=rng) / rate
    if max_value is not None:
        check_positive(max_value, "max_value")
    return sample_between(
        EXPONENTIAL,
        torch.zeros_like(rate),
        rate.double().reciprocal(),
        min_value=min_value,
        max_value=max_value,
        rng=rng,
    )


def rand_half_cauchy(
    size: list[int] | tuple[int, ...],
    scale: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Cauchy
    distribution.

    Args:
        size: The tensor shape.
        scale: The scale of the half-Cauchy distribution.
            This value has to be greater than 0.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a half-Cauchy
            distribution.

    Raises:
        ValueError: if the ``scale`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_half_cauchy
    >>> rand_half_cauchy((2, 3), scale=1.0)
    tensor([[...]])

    ```
    """
    return rand_cauchy(size=size, loc=0.0, scale=scale, rng=rng).abs()


def half_cauchy(
    scale: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Cauchy distribution.

    Args:
        scale: The scale, greater than 0.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor with the same shape as the parameters.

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
    check_positive(scale, "scale")
    if min_value is None and max_value is None:
        return cauchy(torch.zeros_like(scale), scale, rng=rng).abs()
    if max_value is not None:
        check_positive(max_value, "max_value")
    loc = torch.zeros_like(scale)
    return sample_between(
        HALF_CAUCHY, loc, scale, min_value=min_value, max_value=max_value, rng=rng
    )


def rand_half_normal(
    size: list[int] | tuple[int, ...],
    std: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Normal
    distribution.

    Args:
        size: The tensor shape.
        std: The standard deviation of the half-Normal
            distribution.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a half-Normal
            distribution.

    Raises:
        ValueError: if the ``std`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_half_normal
    >>> rand_half_normal((2, 3), std=1.0)
    tensor([[...]])

    ```
    """
    if std <= 0:
        msg = f"std has to be greater than 0 (received: {std})"
        raise ValueError(msg)
    return rand_normal(size=size, mean=0.0, std=std, rng=rng).abs()


def half_normal(
    std: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a half-Normal distribution.

    Args:
        std: The standard deviation of the underlying Normal
            distribution, greater than 0.
        min_value: The optional minimum value, a tensor with the
            same shape.
        max_value: The optional maximum value, a tensor with the
            same shape.
        rng: An optional random number generator.

    Returns:
        A tensor with the same shape as the parameters.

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
    check_positive(std, "std")
    if min_value is None and max_value is None:
        return normal(torch.zeros_like(std), std, rng=rng).abs()
    if max_value is not None:
        check_positive(max_value, "max_value")
    loc = torch.zeros_like(std)
    return sample_between(HALF_NORMAL, loc, std, min_value=min_value, max_value=max_value, rng=rng)


def rand_log_normal(
    size: list[int] | tuple[int, ...],
    mean: float = 0.0,
    std: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a log-Normal
    distribution.

    Args:
        size: The tensor shape.
        mean: The mean of the underlying Normal distribution.
        std: The standard deviation of the underlying
            Normal distribution.
        rng: An optional random generator.

    Returns:
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a log-Normal distribution.

    Raises:
        ValueError: if the ``mean`` and ``std`` parametera are not
            valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_log_normal
    >>> rand_log_normal((2, 3), mean=1.0, std=2.0)
    tensor([[...]])

    ```
    """
    if std <= 0:
        msg = f"std has to be greater than 0 (received: {std})"
        raise ValueError(msg)
    values = torch.empty(*size, device=get_generator_device(rng))
    values.log_normal_(mean=mean, std=std, generator=rng)
    return values


def log_normal(
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a log-Normal distribution.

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
        A tensor with the same shape as the parameters.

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
    check_same_shape(mean=mean, std=std)
    check_positive(std, "std")
    if min_value is None and max_value is None:
        return normal(mean, std, rng=rng).exp()
    low = torch.zeros_like(mean) if min_value is None else min_value
    high = torch.full_like(mean, math.inf) if max_value is None else max_value
    check_same_shape(mean=mean, min_value=low, max_value=high)
    check_ordered(low, high, "min_value", "max_value")
    return _sample_truncated_log_normal(
        mean=mean, std=std, min_value=low, max_value=high, size=mean.shape, rng=rng
    )
