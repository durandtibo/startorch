r"""Contain functions to sample values from discrete uni-variate
distributions supported on a bounded interval."""

from __future__ import annotations

__all__ = ["poisson", "rand_poisson"]


import torch

from startorch.utils.seed import get_generator_device
from startorch.utils.validation import check_positive


def rand_poisson(
    size: list[int] | tuple[int, ...],
    rate: float = 1.0,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Poisson
    distribution.

    Args:
        size: The tensor shape.
        rate: The rate of the Poisson distribution.
            This value has to be greater than 0.
        rng: An optional random generator.

    Returns:
        ``torch.Tensor`` of type float: A tensor filled with values
            sampled from a Poisson distribution.

    Raises:
        ValueError: if the ``rate`` parameter is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import rand_poisson
    >>> rand_poisson(size=(2, 3), rate=2.0)
    tensor([...])

    ```
    """
    if rate <= 0:
        msg = f"rate has to be greater than 0 (received: {rate})"
        raise ValueError(msg)
    rates = torch.full(size, rate, device=get_generator_device(rng))
    return torch.poisson(rates, generator=rng)


def poisson(rate: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
    r"""Create a tensor filled with values sampled from a Poisson
    distribution.

    Args:
        rate: The rate of the Poisson distribution. All the values
            have to be greater than 0.
        rng: An optional random number generator.

    Returns:
        A tensor with the same shape as ``rate``.

    Raises:
        ValueError: if at least one value of ``rate`` is not greater
            than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random import poisson
    >>> poisson(torch.tensor([1.0, 2.0, 3.0]))
    tensor([...])

    ```
    """
    check_positive(rate, "rate")
    return torch.poisson(rate.to(torch.get_default_dtype()), generator=rng)
