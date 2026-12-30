r"""Contain the identity transformer."""

from __future__ import annotations

__all__ = ["Identity"]

from typing import TYPE_CHECKING

from startorch.transformer.base import ExampleTransformer

if TYPE_CHECKING:
    import torch


class Identity(ExampleTransformer):
    r"""Implement a transformer that returns its input.

    The output is a new dictionary that contains the tensors of the
    input, which are not copied.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Identity
    >>> transformer = Identity()
    >>> transformer.transform({"a": torch.ones(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        return data.copy()
