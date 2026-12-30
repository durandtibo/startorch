r"""Contain the example generator that caches a batch."""

from __future__ import annotations

__all__ = ["Cache"]

from typing import TYPE_CHECKING

from startorch.example.base import ExampleGenerator

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Cache(ExampleGenerator):
    r"""Implement an example generator that generates a batch once and returns
    copies of it, until another size is requested.

    Args:
        generator: An example generator or its configuration.

    Example usage:

    ```pycon

    >>> from startorch.example import Cache, SwissRoll
    >>> generator = Cache(SwissRoll())
    >>> generator.generate((2,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, generator: ExampleGenerator | dict) -> None:
        super().__init__()
        self._generator = ExampleGenerator.resolve(generator)
        self._cache: dict[str, torch.Tensor] | None = None
        self._cache_size: Size | None = None

    def generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if self._cache is None or self._cache_size != tuple(size):
            self._cache = self._generator.generate(size, rng=rng)
            self._cache_size = tuple(size)
        return {key: value.clone() for key, value in self._cache.items()}
