r"""Contain a cache example generator that caches the last batch and
returns it every time a batch is generated."""

from __future__ import annotations

__all__ = ["CacheExampleGenerator"]

from typing import TYPE_CHECKING

from startorch.example.base import (
    BaseExampleGenerator,
)

if TYPE_CHECKING:
    from collections.abc import Hashable

    import torch


class CacheExampleGenerator(BaseExampleGenerator):
    r"""Implement an example generator that caches the last batch and
    returns it every time a batch is generated.

    A new batch is generated only if the batch size changes. Each call
    returns a copy of the cached batch, so the returned tensors can be
    modified in place. It is the only stateful generator.

    Args:
        generator: The example generator or its
            configuration.

    Example usage:

    ```pycon

    >>> from startorch.example import Cache, SwissRoll
    >>> generator = Cache(SwissRoll())
    >>> generator
    CacheExampleGenerator(
      (generator): SwissRollExampleGenerator(noise_std=0.0, spin=1.5, hole=False)
    )
    >>> batch = generator.generate(batch_size=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, generator: BaseExampleGenerator | dict) -> None:
        super().__init__()
        self._generator = BaseExampleGenerator.resolve(generator)

        # This variable is used to store the cached value.
        self._cache = None
        self._cache_batch_size = 0

    def generate(
        self, batch_size: int = 1, rng: torch.Generator | None = None
    ) -> dict[Hashable, torch.Tensor]:
        if self._cache is None or self._cache_batch_size != batch_size:
            self._cache = self._generator.generate(batch_size=batch_size, rng=rng)
        tensors = self._cache
        self._cache_batch_size = next(iter(tensors.values())).shape[0]
        return {key: value.clone() for key, value in tensors.items()}
