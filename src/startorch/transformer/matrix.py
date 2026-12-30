r"""Contain the transformers of matrices."""

from __future__ import annotations

from coola.validation import validate_ge, validate_gt, validate_int

__all__ = ["MaskSquare", "Normalize"]


import torch
from torch.nn import functional
from typing_extensions import override

from startorch.transformer.base import TensorTransformer


class Normalize(TensorTransformer):
    r"""Implement a tensor transformer that normalizes the vectors of a
    dimension.

    With ``p=1`` a matrix of positive values becomes a transition
    matrix.

    Args:
        p: The exponent of the norm.
        dim: The dimension to normalize.

    Raises:
        ValueError: if ``p`` is not greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Normalize
    >>> transformer = Normalize()
    >>> transformer.transform(torch.tensor([[1.0, 3.0], [2.0, 2.0]]))
    tensor([[0.2500, 0.7500],
            [0.5000, 0.5000]])

    ```
    """

    def __init__(self, p: float = 1.0, dim: int = -1) -> None:
        super().__init__()
        validate_gt(p, 0, name="p")
        validate_int(dim, name="dim")
        self._p = p
        self._dim = dim

    @override
    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        return functional.normalize(tensor, p=self._p, dim=self._dim)


class MaskSquare(TensorTransformer):
    r"""Implement a tensor transformer that sets to 0 some values of each
    row and column of a square matrix.

    Args:
        num_mask: The number of values to mask in each row and column.

    Raises:
        ValueError: if ``num_mask`` is negative.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import MaskSquare
    >>> MaskSquare(num_mask=1).transform(torch.ones(3, 3))
    tensor([[...]])

    ```
    """

    def __init__(self, num_mask: int) -> None:
        super().__init__()
        validate_int(num_mask, name="num_mask")
        validate_ge(num_mask, 0, name="num_mask")
        self._num_mask = num_mask

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        return _mask_square_matrix(tensor, n=self._num_mask, rng=rng)


def _circulant(vector: torch.Tensor) -> torch.Tensor:
    r"""Return a circulant matrix of shape ``(n, n)``.

    Args:
        vector: The base vector of shape ``(n,)`` used to generate
            the circulant matrix.

    Returns:
        A circulant matrix of shape ``(n, n)``.

    Raises:
        ValueError: if the input tensor is not a vector.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.matrix import _circulant
    >>> c = _circulant(torch.arange(5))
    >>> c
    tensor([[0, 1, 2, 3, 4],
            [4, 0, 1, 2, 3],
            [3, 4, 0, 1, 2],
            [2, 3, 4, 0, 1],
            [1, 2, 3, 4, 0]])
    >>> c = _circulant(torch.tensor([1, 2, 3, 0]))
    >>> c
    tensor([[1, 2, 3, 0],
            [0, 1, 2, 3],
            [3, 0, 1, 2],
            [2, 3, 0, 1]])

    ```
    """
    if vector.ndim != 1:
        msg = f"Expected a vector but received a {vector.ndim}-d tensor"
        raise ValueError(msg)
    n = vector.shape[0]
    if n == 0:
        return vector.new_empty((0, 0))
    return (
        torch.cat(
            [vector.flip((0,)), torch.narrow(vector.flip((0,)), dim=0, start=0, length=n - 1)],
            dim=0,
        )
        .unfold(0, n, 1)
        .flip((1,))
    )


def _mask_square_matrix(
    matrix: torch.Tensor, n: int, mask_value: float = 0.0, rng: torch.Generator | None = None
) -> torch.Tensor:
    r"""Mask some values of a square matrix.

    This function is designed to mask all the rows and columns
    with the same number.

    Args:
        matrix: The input tensor with the data to zero.
            This input must be a 2D tensor.
        n: The number of values to mask for each row.
        mask_value: The value used to mask.
        rng: An optional random number generator.

    Returns:
        The tensor with the masked values.

    Raises:
        ValueError: if the number of dimension is not 2.
        ValueError: if number of values to mask is incorrect.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.matrix import _mask_square_matrix
    >>> _mask_square_matrix(torch.ones(4, 4), n=2)
    tensor([[...]])

    ```
    """
    if matrix.ndim != 2:
        msg = f"Expected a 2D tensor but received a tensor with {matrix.ndim} dimensions"
        raise ValueError(msg)
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        msg = f"Expected a square matrix but received {matrix.shape}"
        raise ValueError(msg)
    if n < 0 or n > n_cols:
        msg = f"Incorrect number of values to mask: {n}"
        raise ValueError(msg)
    device = matrix.device if rng is None else rng.device
    mask = _circulant(torch.arange(n_rows, device=device)) < n
    # Shuffle rows and columns
    mask = mask[torch.randperm(n_rows, generator=rng, device=device)]
    mask = mask[:, torch.randperm(n_rows, generator=rng, device=device)].to(matrix.device)
    return matrix.masked_scatter(
        mask,
        torch.full(
            size=(n_rows, n_cols), fill_value=mask_value, dtype=matrix.dtype, device=matrix.device
        ),
    )
