r"""Contain functions to sample values from continuous uni-variate
distributions with infinite support."""

from __future__ import annotations

__all__ = ["cauchy", "normal"]


import torch

from startorch.random.laws import CAUCHY, NORMAL, sample_between
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import validate_all_finite, validate_positive, validate_same_shape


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
        A tensor with the same shape as the parameters.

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
    validate_same_shape(loc=loc, scale=scale)
    validate_positive(scale, "scale")
    validate_all_finite(loc, "loc")
    validate_all_finite(scale, "scale")
    if min_value is None and max_value is None:
        values = torch.empty(loc.shape, device=get_generator_device(rng))
        return values.cauchy_(generator=rng).mul(scale).add(loc)
    return sample_between(CAUCHY, loc, scale, min_value=min_value, max_value=max_value, rng=rng)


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
        A tensor with the same shape as the parameters.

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
    validate_same_shape(mean=mean, std=std)
    validate_positive(std, "std")
    validate_all_finite(mean, "mean")
    validate_all_finite(std, "std")
    if min_value is None and max_value is None:
        values = torch.randn(mean.shape, generator=rng, device=get_generator_device(rng))
        return values.mul(std).add(mean)
    return sample_between(NORMAL, mean, std, min_value=min_value, max_value=max_value, rng=rng)
