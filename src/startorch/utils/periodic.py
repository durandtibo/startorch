r"""Contain the function that makes a tensor periodic."""

from __future__ import annotations

__all__ = ["repeat_to_length"]

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def repeat_to_length(period: torch.Tensor, length: int) -> torch.Tensor:
    r"""Repeat one period along the dimension 1 up to a given length.

    Args:
        period: One period, of shape ``(batch_size, period_length, *)``
            with ``period_length`` greater than 0.
        length: The length of the output. The last period is cut.

    Returns:
        A new tensor of shape ``(batch_size, length, *)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.periodic import repeat_to_length
    >>> repeat_to_length(torch.tensor([[1, 2]]), 5)
    tensor([[1, 2, 1, 2, 1]])

    ```
    """
    repeats = (1, math.ceil(length / period.shape[1]), *(1,) * (period.ndim - 2))
    return period.repeat(repeats)[:, :length]
