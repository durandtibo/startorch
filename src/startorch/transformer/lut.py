r"""Contain the lookup table tensor transformer."""

from __future__ import annotations

__all__ = ["Lut"]

from typing import TYPE_CHECKING

import torch
from coola.utils.tensor import to_tensor

from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    from collections.abc import Sequence


class Lut(TensorTransformer):
    r"""Implement a tensor transformer that reads values in a lookup
    table.

    The input contains the indices, and the output the values of the
    table at these indices.

    Args:
        weights: The lookup table.

    Raises:
        ValueError: if ``weights`` is a scalar, or at transformation
            if an index is not in ``[0, len(weights))``.
        TypeError: at transformation, if the indices are not integers.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Lut
    >>> transformer = Lut([5.0, 4.0, 3.0])
    >>> transformer.transform(torch.tensor([2, 0]))
    tensor([3., 5.])

    ```
    """

    def __init__(self, weights: torch.Tensor | Sequence[float]) -> None:
        super().__init__()
        self._weights = to_tensor(weights).clone()
        if self._weights.ndim == 0:
            msg = "`weights` has to be a tensor with at least 1 dimension (received a scalar)"
            raise ValueError(msg)

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
            msg = f"The indices have to be integers (received {tensor.dtype})"
            raise TypeError(msg)
        num_values = self._weights.shape[0]
        if torch.any((tensor < 0) | (tensor >= num_values)):
            msg = f"All the indices have to be in [0, {num_values})"
            raise ValueError(msg)
        # A 0-d index gives a view of the table, so the result is copied.
        return self._weights.to(tensor.device)[tensor.long()].clone()
