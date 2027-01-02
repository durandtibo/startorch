r"""Contain the linear algebra functions."""

from __future__ import annotations

__all__ = ["cholesky_ex", "covariance_relations"]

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


def covariance_relations(matrices: torch.Tensor, name: str) -> list[tuple[torch.Tensor, str]]:
    r"""Get the conditions for matrices to be covariance matrices.

    Args:
        matrices: The matrices, of shape ``(..., d, d)``.
        name: The name of the matrices in the error messages.

    Returns:
        A list of pairs: a boolean tensor with no dimension, on the
            device of ``matrices``, ``True`` if the condition holds, and
            the error message.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.linalg import covariance_relations
    >>> [bool(holds) for holds, _ in covariance_relations(torch.eye(2), "scale")]
    [True, True]

    ```
    """
    if matrices.shape[-2] != matrices.shape[-1]:
        square = torch.tensor(False, device=matrices.device)
        return [(square, f"`{name}` has to be square (size {tuple(matrices.shape[-2:])})")]
    symmetric = torch.isclose(matrices, matrices.mT).all()
    positive = (cholesky_ex(matrices)[1] == 0).all()
    return [
        (symmetric, f"`{name}` has to be symmetric"),
        (positive.to(matrices.device), f"`{name}` has to be positive definite"),
    ]
