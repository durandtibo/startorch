r"""Contain the identity tensor transformer."""

from __future__ import annotations

__all__ = ["Identity"]

from typing import TYPE_CHECKING

from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    import torch


class Identity(TensorTransformer):
    r"""Implement a tensor transformer that returns a copy
    of its input.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Identity
    >>> transformer = Identity()
    >>> transformer.transform(torch.tensor([1.0, 2.0]))
    tensor([1., 2.])

    ```
    """

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        return tensor.clone()
