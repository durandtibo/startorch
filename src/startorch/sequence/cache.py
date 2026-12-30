r"""Contain the sequence generator that caches a batch."""

from __future__ import annotations

__all__ = ["Cache"]

from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator
from startorch.utils.validation import validate_sequence_size

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Cache(TensorGenerator):
    r"""Implement a sequence generator that generates a batch once and
    returns copies of it, until another size is requested.

    The random number generator is used only on the first call for each
    size.

    Args:
        generator: A tensor generator or its configuration.

    Raises:
        ValueError: at generation, if ``size`` does not have at least a
            batch and a sequence dimension.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Arange, Cache
    >>> generator = Cache(Arange())
    >>> generator.generate((2, 4))
    tensor([[0, 1, 2, 3],
            [0, 1, 2, 3]])

    ```
    """

    def __init__(self, generator: TensorGenerator | dict) -> None:
        super().__init__()
        self._generator = TensorGenerator.resolve(generator)
        self._cache: torch.Tensor | None = None
        self._cache_size: Size | None = None

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        validate_sequence_size(size)
        if self._cache is None or self._cache_size != tuple(size):
            self._cache = self._generator.generate(size, rng=rng)
            self._cache_size = tuple(size)
        return self._cache.clone()
