from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.utils.linalg import cholesky_ex

#################################
#     Tests for cholesky_ex     #
#################################


def test_cholesky_ex() -> None:
    factor, _ = cholesky_ex(torch.tensor([[4.0, 2.0], [2.0, 2.0]]))
    assert objects_are_equal(factor, torch.tensor([[2.0, 0.0], [1.0, 1.0]], dtype=torch.float64))


def test_cholesky_ex_not_positive_definite() -> None:
    _, info = cholesky_ex(torch.tensor([[1.0, 2.0], [2.0, 1.0]]))
    assert info.item() == 2


def test_cholesky_ex_repeated_matrix() -> None:
    factor, info = cholesky_ex((4.0 * torch.eye(2)).expand(3, 2, 2))
    assert objects_are_equal(
        (factor, info),
        (
            2.0 * torch.eye(2, dtype=torch.float64).expand(3, 2, 2),
            torch.zeros(3, dtype=torch.int32),
        ),
    )


def test_cholesky_ex_batch() -> None:
    factor, _ = cholesky_ex(torch.stack([torch.eye(2), 4.0 * torch.eye(2)]))
    assert objects_are_equal(
        factor, torch.stack([torch.eye(2), 2.0 * torch.eye(2)]).to(torch.float64)
    )


def test_cholesky_ex_does_not_mutate() -> None:
    matrices = 4.0 * torch.eye(2)
    cholesky_ex(matrices)
    assert objects_are_equal(matrices, 4.0 * torch.eye(2))
