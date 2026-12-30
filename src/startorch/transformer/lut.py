r"""Contain the lookup table tensor transformer."""

from __future__ import annotations

__all__ = ["Lut"]

from typing import TYPE_CHECKING

from coola.utils.tensor import to_tensor

from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class Lut(TensorTransformer):
    r"""Implement a tensor transformer that reads values in a lookup
    table.

    The input contains the indices, and the output the values of the
    table at these indices.

    Args:
        weights: The lookup table.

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

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        # A 0-d index gives a view of the table, so the result is copied.
        return self._weights.to(tensor.device)[tensor].clone()
