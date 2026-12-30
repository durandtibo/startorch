r"""Contain the identity tensor transformer."""

from __future__ import annotations

__all__ = ["Identity"]

from typing import TYPE_CHECKING

from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    import torch


class Identity(TensorTransformer):
    r"""Implement a tensor transformer that returns its input.

    Args:
        copy: If ``True``, a copy of the input is returned.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Identity
    >>> transformer = Identity()
    >>> transformer.transform(torch.tensor([1.0, 2.0]))
    tensor([1., 2.])

    ```
    """

    def __init__(self, copy: bool = True) -> None:
        super().__init__()
        self._copy = copy

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        return tensor.clone() if self._copy else tensor
