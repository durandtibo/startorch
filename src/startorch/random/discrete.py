r"""Contain functions to sample values from discrete uni-variate
distributions supported on a bounded interval."""

from __future__ import annotations

__all__ = ["poisson"]


import torch

from startorch.utils.validation import check_positive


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
