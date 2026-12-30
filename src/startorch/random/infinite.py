r"""Contain functions to sample values from continuous uni-variate
distributions with infinite support."""

from __future__ import annotations

__all__ = ["cauchy", "normal", "rand_cauchy", "rand_normal"]


import torch

from startorch.random.laws import CAUCHY, NORMAL, sample_between
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import check_positive, check_same_shape


def rand_cauchy(
    size: list[int] | tuple[int, ...],
    loc: float = 0.0,
    scale: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a sequence of continuous variables sampled from a Cauchy
    distribution.

    Args:
        size: The tensor shape.
        loc: The location/median of the Cauchy distribution.
        scale: The scale of the Cauchy distribution.
            This value has to be greater than 0.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a Cauchy distribution.

    Raises:
        ValueError: if the ``scale`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_cauchy
    >>> rand_cauchy((2, 3), loc=1.0, scale=2.0)
    tensor([[...]])

    ```
    """
    if scale <= 0:
        msg = f"scale has to be greater than 0 (received: {scale})"
        raise ValueError(msg)
    values = torch.empty(*size, device=get_generator_device(rng))
    values.cauchy_(median=loc, sigma=scale, generator=rng)
    return values


def cauchy(
    loc: torch.Tensor,
    scale: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Cauchy distribution.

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
    check_same_shape(loc=loc, scale=scale)
    check_positive(scale, "scale")
    if min_value is None and max_value is None:
        return rand_cauchy(loc.shape, rng=rng).mul(scale).add(loc)
    return sample_between(CAUCHY, loc, scale, min_value=min_value, max_value=max_value, rng=rng)


def rand_normal(
    size: list[int] | tuple[int, ...],
    mean: float = 0.0,
    std: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Normal
    distribution.

    Args:
        size: The tensor shape.
        mean: The mean of the Normal distribution.
        std: The standard deviation of the Normal
            distribution.
        rng: An optional random generator.

    Returns:
        A tensor filled with values sampled from a Normal distribution.

    Raises:
        ValueError: if the ``std`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_normal
    >>> rand_normal((2, 3), mean=1.0, std=2.0)
    tensor([[...]])

    ```
    """
    if std <= 0:
        msg = f"std has to be greater than 0 (received: {std})"
        raise ValueError(msg)
    return torch.randn(size, generator=rng, device=get_generator_device(rng)).mul(std).add(mean)


def normal(
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Normal distribution.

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
    check_same_shape(mean=mean, std=std)
    check_positive(std, "std")
    if min_value is None and max_value is None:
        return rand_normal(mean.shape, rng=rng).mul(std).add(mean)
    return sample_between(NORMAL, mean, std, min_value=min_value, max_value=max_value, rng=rng)
