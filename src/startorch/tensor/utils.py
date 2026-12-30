r"""Contain utility functions of the tensor generators."""

from __future__ import annotations

__all__ = ["check_constant_bounds"]

from typing import TYPE_CHECKING

import torch

from startorch.tensor.base import Full
from startorch.utils.validation import check_ordered

if TYPE_CHECKING:
    from startorch.tensor.base import TensorGenerator


def check_constant_bounds(
    min_value: TensorGenerator | None, max_value: TensorGenerator | None
) -> None:
    r"""Check the order of two constant bounds.

    Bounds that are not constant are checked when they are sampled.

    Args:
        min_value: The generator of the minimum value, or ``None``.
        max_value: The generator of the maximum value, or ``None``.

    Raises:
        ValueError: if both bounds are constant and the minimum is
            higher than the maximum.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import Full
    >>> from startorch.tensor.utils import check_constant_bounds
    >>> check_constant_bounds(Full(0.0), Full(1.0))

    ```
    """
    if isinstance(min_value, Full) and isinstance(max_value, Full):
        check_ordered(
            torch.as_tensor(min_value._value),
            torch.as_tensor(max_value._value),
            "min_value",
            "max_value",
        )
