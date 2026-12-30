r"""Contain the sequential transformer."""

from __future__ import annotations

__all__ = ["Sequential"]

from typing import TYPE_CHECKING

from startorch.transformer.base import ExampleTransformer

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    import torch


class Sequential(ExampleTransformer):
    r"""Implement a transformer that applies transformers in order.

    Args:
        transformers: The transformers or their configurations.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Sequential
    >>> from startorch.transformer.example import Identity, Select
    >>> transformer = Sequential([Select(["a"]), Identity()])
    >>> transformer.transform({"a": torch.ones(2), "b": torch.ones(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    def __init__(self, transformers: Sequence[ExampleTransformer | dict]) -> None:
        super().__init__()
        self._transformers = [ExampleTransformer.resolve(item) for item in transformers]

    def transform(
        self,
        data: dict[Hashable, torch.Tensor],
        *,
        rng: torch.Generator | None = None,
    ) -> dict[Hashable, torch.Tensor]:
        for transformer in self._transformers:
            data = transformer.transform(data, rng=rng)
        return data
