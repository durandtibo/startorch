r"""Contain the Permutation law."""

from __future__ import annotations

__all__ = ["Permutation"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch.core.law import Law

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.var import Var
    from startorch.utils.domain import Domain


class Permutation(Law):
    r"""Implement the uniform law on the permutation matrices.

    Each value is a matrix of shape ``(size, size)`` with one 1 in each
    row and each column.

    Args:
        size: The number of rows, at least 1.
        shape: The event shape, before the matrix.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if ``size`` is not an integer.
        ValueError: if ``size`` is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.laws import Permutation
    >>> Permutation(size=3).sample(2, rng=1).sum(dim=1)
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {}

    def __init__(
        self, size: int, *, shape: tuple[int, ...] | None = None, time: bool = False
    ) -> None:
        validate_int(size, name="size")
        validate_ge(size, 1, name="size")
        self._size = int(size)
        super().__init__(shape=shape, time=time)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        return (self._size, self._size)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        # one value for each row
        return torch.rand(shape[:-1], generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(self._size, device=noise.device)
        return eye[noise.argsort(dim=-1)]
