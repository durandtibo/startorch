r"""Contain utility functions to mask values."""

from __future__ import annotations

__all__ = ["circulant", "mask_square_matrix"]

import torch

from startorch.utils.seed import get_generator_device


def circulant(vector: torch.Tensor) -> torch.Tensor:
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
    >>> from startorch.utils.mask import circulant
    >>> c = circulant(torch.arange(5))
    >>> c
    tensor([[0, 1, 2, 3, 4],
            [4, 0, 1, 2, 3],
            [3, 4, 0, 1, 2],
            [2, 3, 4, 0, 1],
            [1, 2, 3, 4, 0]])
    >>> c = circulant(torch.tensor([1, 2, 3, 0]))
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


def mask_square_matrix(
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
    >>> from startorch.utils.mask import mask_square_matrix
    >>> mask_square_matrix(torch.ones(4, 4), n=2)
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
    device = get_generator_device(rng)
    mask = circulant(torch.arange(n_rows, device=device)) < n
    # Shuffle rows and columns
    mask = mask[torch.randperm(n_rows, generator=rng, device=device)]
    mask = mask[:, torch.randperm(n_rows, generator=rng, device=device)].to(matrix.device)
    return matrix.masked_scatter(
        mask,
        torch.full(
            size=(n_rows, n_cols), fill_value=mask_value, dtype=matrix.dtype, device=matrix.device
        ),
    )
