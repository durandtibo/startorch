r"""Contain functions to sample values from continuous uni-variate
distribution supported on a bounded interval."""

from __future__ import annotations

__all__ = [
    "asinh_uniform",
    "log_uniform",
    "uniform",
]


import torch

from startorch.random.laws import (
    NORMAL,
    sample_truncated,
)
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import (
    validate_all_finite,
    validate_ordered,
    validate_positive,
    validate_same_shape,
)


def uniform(
    low: torch.Tensor, high: torch.Tensor, rng: torch.Generator | None = None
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
        A tensor of shape ``(d0, d1, ..., dn)`` filled with values
            sampled from a uniform distribution where the minimum and
            maximum values are given as input.

    Raises:
        ValueError: if the input tensor shapes do not match, if a
            value is not finite or if at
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
    validate_same_shape(low=low, high=high)
    validate_all_finite(low, "low")
    validate_all_finite(high, "high")
    validate_ordered(low, high, "low", "high")
    values = torch.rand(size=high.shape, generator=rng, device=get_generator_device(rng))
    return values.mul(high - low).add(low).clamp(min=low, max=high)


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
    validate_same_shape(low=low, high=high)
    validate_all_finite(low, "low")
    validate_all_finite(high, "high")
    validate_positive(low, "low")
    validate_ordered(low, high, "low", "high")
    values = torch.rand(size=high.shape, generator=rng, device=get_generator_device(rng))
    log_low = low.log()
    return values.mul(high.log() - log_low).add(log_low).exp().clamp(min=low, max=high)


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
    validate_same_shape(low=low, high=high)
    validate_all_finite(low, "low")
    validate_all_finite(high, "high")
    validate_ordered(low, high, "low", "high")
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
