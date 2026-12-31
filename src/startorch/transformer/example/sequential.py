r"""Contain the sequential transformer."""

from __future__ import annotations

__all__ = ["Sequential"]

from typing import TYPE_CHECKING

from coola.validation import validate_not_empty

from startorch.core.rng import split
from startorch.core.transformer import Transformer

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class Sequential(Transformer):
    r"""Implement a transformer that applies transformers in order.

    Args:
        transformers: The transformers or their configurations.

    Raises:
        TypeError: if a transformer is not an example transformer.
        ValueError: if there is no transformer.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Sequential
    >>> from startorch.transformer.example import Remove, Select
    >>> transformer = Sequential([Select(["a", "b"]), Remove(["b"])])
    >>> transformer.transform({"a": torch.ones(2), "b": torch.ones(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    def __init__(self, transformers: Sequence[Transformer | dict]) -> None:
        super().__init__()
        validate_not_empty(transformers, name="transformers")
        self._transformers = [Transformer.resolve(item) for item in transformers]

    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        streams = split(rng, [str(i) for i in range(len(self._transformers))])
        for i, transformer in enumerate(self._transformers):
            data = transformer.transform(data, rng=streams[str(i)])
        return data

    def out_keys(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        for transformer in self._transformers:
            keys = transformer.out_keys(keys)
        return keys
