r"""Contain functions to process the data of the generators."""

from __future__ import annotations

__all__ = ["map_data"]

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.utils.typing import Data


def map_data(function: Callable[..., torch.Tensor], *data: Data) -> Data:
    r"""Apply a function to tensors, or to each value of batches.

    Args:
        function: A function that takes one tensor for each element of
            ``data`` and returns a tensor.
        *data: Tensors, or batches with the same keys.

    Returns:
        The result of the function for tensors, or a batch with the keys
            of the first batch whose values are the results of the
            function for the values of each key.

    Raises:
        TypeError: if a batch is followed by a tensor.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.data import map_data
    >>> map_data(torch.add, torch.tensor([1.0]), torch.tensor([2.0]))
    tensor([3.])
    >>> map_data(torch.add, {"a": torch.tensor([1.0])}, {"a": torch.tensor([2.0])})
    {'a': tensor([3.])}

    ```
    """
    if isinstance(data[0], torch.Tensor):
        return function(*data)
    batches = [item for item in data if isinstance(item, dict)]
    if len(batches) != len(data):
        msg = "`data` cannot mix tensors and batches"
        raise TypeError(msg)
    return {key: function(*(batch[key] for batch in batches)) for key in batches[0]}
