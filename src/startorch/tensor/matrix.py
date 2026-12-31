r"""Contain the tensor generators of square matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["Eye", "Permutation"]

import torch
from typing_extensions import override

from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Eye(Generator):
    r"""Implement a tensor generator of identity matrices.

    The size is ``(*, n, n)``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Eye
    >>> Eye().generate((3, 3))
    tensor([[1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.]])

    ```
    """

    spec = Field("float", ())

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        _validate_square_size(size)
        eye = torch.eye(size[-1], device=device)
        return eye.expand(size).clone()


class Permutation(Generator):
    r"""Implement a tensor generator of random permutation matrices.

    The size is ``(*, n, n)``; each matrix has its own permutation.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Permutation
    >>> Permutation().generate((3, 3))
    tensor([[...]])

    ```
    """

    spec = Field("float", ())

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        _validate_square_size(size)
        noise = torch.rand(size[:-1], generator=stream.torch(device), device=device)
        eye = torch.eye(size[-1], device=device)
        return eye[noise.argsort(dim=-1)].clone()


def _validate_square_size(size: Size) -> None:
    r"""Check that a size is the size of square matrices.

    Args:
        size: The size to check.

    Raises:
        ValueError: if ``size`` is not ``(*, n, n)``.
    """
    if len(size) < 2 or size[-1] != size[-2]:
        msg = f"size has to be (*, n, n) but received {tuple(size)}"
        raise ValueError(msg)
