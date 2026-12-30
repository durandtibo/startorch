r"""Contain the transformers of matrices."""

from __future__ import annotations

__all__ = ["MaskSquare", "Normalize"]

from typing import TYPE_CHECKING

from torch.nn import functional

from startorch.tensor.transformer.base import BaseTensorTransformer
from startorch.utils.mask import mask_square_matrix

if TYPE_CHECKING:
    import torch


class Normalize(BaseTensorTransformer):
    r"""Implement a tensor transformer that normalizes the vectors of a
    dimension.

    With ``p=1`` a matrix of positive values becomes a transition
    matrix.

    Args:
        p: The exponent of the norm.
        dim: The dimension to normalize.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor.transformer import Normalize
    >>> transformer = Normalize()
    >>> transformer
    Normalize(p=1.0, dim=-1)
    >>> transformer.transform(torch.tensor([[1.0, 3.0], [2.0, 2.0]]))
    tensor([[0.2500, 0.7500],
            [0.5000, 0.5000]])

    ```
    """

    def __init__(self, p: float = 1.0, dim: int = -1) -> None:
        super().__init__()
        self._p = p
        self._dim = dim

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        return functional.normalize(tensor, p=self._p, dim=self._dim)


class MaskSquare(BaseTensorTransformer):
    r"""Implement a tensor transformer that sets to 0 some values of each
    row and column of a square matrix.

    Args:
        num_mask: The number of values to mask in each row and column.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor.transformer import MaskSquare
    >>> transformer = MaskSquare(num_mask=1)
    >>> transformer.transform(torch.ones(3, 3))
    tensor([[...]])

    ```
    """

    def __init__(self, num_mask: int) -> None:
        super().__init__()
        self._num_mask = num_mask

    def transform(
        self, tensor: torch.Tensor, *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        return mask_square_matrix(tensor, n=self._num_mask, rng=rng)
