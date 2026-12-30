r"""Contain utility functions for the example generators."""

from __future__ import annotations

__all__ = ["make_examples"]

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from startorch.utils.typing import Size


def make_examples(
    make: Callable[[int], dict[str, torch.Tensor]], size: Size
) -> dict[str, torch.Tensor]:
    r"""Create a batch of examples of a given size from a function that
    creates a flat batch.

    Args:
        make: A function that receives a number of examples and returns
            the examples.
        size: The leading dimensions of the values, for example
            ``(batch_size,)``.

    Returns:
        The examples. Each value starts with ``size``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.example.utils import make_examples
    >>> make_examples(lambda n: {"value": torch.arange(n)}, size=(2, 3))
    {'value': tensor([[0, 1, 2],
            [3, 4, 5]])}

    ```
    """
    data = make(math.prod(size))
    return {key: value.reshape(*size, *value.shape[1:]) for key, value in data.items()}
