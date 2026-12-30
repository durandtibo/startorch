r"""Contain the identity transformer."""

from __future__ import annotations

__all__ = ["Identity"]

import copy as cp
from typing import TYPE_CHECKING

from startorch.transformer.base import ExampleTransformer

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch


class Identity(ExampleTransformer):
    r"""Implement a transformer that returns its input.

    Args:
        copy: If ``True``, a deep copy of the input is returned.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Identity
    >>> transformer = Identity()
    >>> transformer.transform({"a": torch.ones(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    def __init__(self, copy: bool = True) -> None:
        super().__init__()
        self._copy = copy

    def transform(
        self,
        data: dict[Hashable, torch.Tensor],
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> dict[Hashable, torch.Tensor]:
        return cp.deepcopy(data) if self._copy else data
