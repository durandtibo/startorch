r"""Contain the helpers of the datasets."""

from __future__ import annotations

__all__ = ["add_noise"]

from typing import TYPE_CHECKING

from startorch.laws import Normal

if TYPE_CHECKING:
    from startorch.core.expr import Expr


def add_noise(value: Expr, noise_std: float, shape: tuple[int, ...] = ()) -> Expr:
    r"""Add a Gaussian noise to a value.

    Args:
        value: The expression of the value.
        noise_std: The standard deviation of the noise, non-negative.
        shape: The event shape of the value.

    Returns:
        The expression of the noisy value, ``value`` itself if
            ``noise_std`` is 0.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import Ref
    >>> from startorch.datasets.base import add_noise
    >>> add_noise(Ref("x"), 0.0)
    Ref(name='x')

    ```
    """
    if noise_std == 0:
        return value
    # a law, so that the model has a density
    return Normal(mean=value, std=float(noise_std), shape=shape)
