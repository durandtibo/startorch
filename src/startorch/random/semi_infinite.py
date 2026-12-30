r"""Contain functions to sample values from continuous uni-variate
distributions with semi-infinite support."""

from __future__ import annotations

__all__ = [
    "exponential",
    "half_cauchy",
    "half_normal",
    "log_normal",
]


import math

import torch

from startorch.random import cauchy, normal
from startorch.random.bounded import _sample_truncated_log_normal
from startorch.random.laws import EXPONENTIAL, HALF_CAUCHY, HALF_NORMAL, sample_between
from startorch.utils.validation import (
    validate_all_finite,
    validate_ordered,
    validate_positive,
    validate_same_shape,
)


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
    validate_positive(rate, "rate")
    validate_all_finite(rate, "rate")
    if min_value is None and max_value is None:
        values = torch.empty_like(rate, dtype=torch.get_default_dtype())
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
    validate_positive(scale, "scale")
    validate_all_finite(scale, "scale")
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
    validate_positive(std, "std")
    validate_all_finite(std, "std")
    if min_value is None and max_value is None:
        return normal(torch.zeros_like(std), std, rng=rng).abs()
    if max_value is not None:
        validate_positive(max_value, "max_value")
    loc = torch.zeros_like(std)
    return sample_between(HALF_NORMAL, loc, std, min_value=min_value, max_value=max_value, rng=rng)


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
    validate_same_shape(mean=mean, std=std)
    validate_positive(std, "std")
    validate_all_finite(mean, "mean")
    validate_all_finite(std, "std")
    if min_value is None and max_value is None:
        return normal(mean, std, rng=rng).exp()
    low = torch.zeros_like(mean) if min_value is None else min_value
    high = torch.full_like(mean, math.inf) if max_value is None else max_value
    validate_same_shape(mean=mean, min_value=low, max_value=high)
    validate_ordered(low, high, "min_value", "max_value")
    return _sample_truncated_log_normal(
        mean=mean, std=std, min_value=low, max_value=high, size=mean.shape, rng=rng
    )
