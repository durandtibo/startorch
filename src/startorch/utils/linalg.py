r"""Contain the linear algebra functions."""

from __future__ import annotations

__all__ = ["cholesky_ex"]

import torch


def cholesky_ex(matrices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the Cholesky factors of symmetric matrices.

    The factors are computed on the CPU in ``float64``, which every
    device and data type supports.

    Args:
        matrices: The matrices, of shape ``(..., d, d)``.

    Returns:
        The lower triangular factors, on the CPU in ``float64``, and, for
            each matrix, an integer that is 0 if the matrix is positive
            definite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.linalg import cholesky_ex
    >>> factor, info = cholesky_ex(torch.tensor([[4.0, 0.0], [0.0, 9.0]]))
    >>> factor
    tensor([[2., 0.],
            [0., 3.]], dtype=torch.float64)

    ```
    """
    matrix = matrices.cpu().double()
    # a matrix that is repeated for each example is factorized once
    if matrix.ndim > 2 and matrices.stride(0) == 0 and matrices.shape[0] > 1:
        factor, info = torch.linalg.cholesky_ex(matrix[:1])
        return factor.expand(matrix.shape), info.expand(matrix.shape[:-2])
    factor, info = torch.linalg.cholesky_ex(matrix)
    return factor, info
