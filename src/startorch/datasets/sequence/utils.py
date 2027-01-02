r"""Contain the functions shared by the datasets of sequence tasks."""

from __future__ import annotations

__all__ = ["check_length", "draw_lengths"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def check_length(length: int, required: int) -> None:
    r"""Check the number of time steps of a task.

    Args:
        length: The number of time steps.
        required: The smallest number of time steps.

    Raises:
        ValueError: if ``length`` is lower than ``required``.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence.utils import check_length
    >>> check_length(5, 3)

    ```
    """
    if length < required:
        msg = f"`length` has to be at least {required} (received {length})"
        raise ValueError(msg)


def draw_lengths(fraction: torch.Tensor, low: int, high: int) -> torch.Tensor:
    r"""Make integers uniform in ``[low, high]`` from values uniform in
    ``[0, 1)``.

    Args:
        fraction: The uniform values.
        low: The smallest integer.
        high: The largest integer, at least ``low``.

    Returns:
        The integers, of the shape of ``fraction``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.utils import draw_lengths
    >>> draw_lengths(torch.tensor([0.0, 0.5, 0.99]), 2, 3)
    tensor([2, 3, 3])

    ```
    """
    # the clamp guards against a value rounded up to 1
    return (low + (fraction * (high - low + 1)).long()).clamp(max=high)
