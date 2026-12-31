r"""Contain the example generator that merges the keys of several
generators."""

from __future__ import annotations

from coola.validation import validate_not_empty

__all__ = ["Union"]

from typing import TYPE_CHECKING

from startorch.core.rng import split
from startorch.example.base import ExampleGenerator

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.utils.typing import Size


class Union(ExampleGenerator):
    r"""Implement an example generator that merges the examples of several
    generators.

    Args:
        generators: The example generators or their configurations.

    Raises:
        TypeError: if a generator is not an example generator.
        ValueError: if there is no generator.
        KeyError: at generation, if two generators create the same key.

    Example usage:

    ```pycon

    >>> from startorch.example import Fields, Union
    >>> generator = Union([Fields({"a": 1.0}), Fields({"b": 2.0})])
    >>> generator.generate((2,))
    {'a': tensor([1., 1.]), 'b': tensor([2., 2.])}

    ```
    """

    def __init__(self, generators: Sequence[ExampleGenerator | dict]) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        self._generators = tuple(ExampleGenerator.resolve(generator) for generator in generators)

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        streams = split(rng, [str(i) for i in range(len(self._generators))])
        for i, generator in enumerate(self._generators):
            batch = generator.generate(size, rng=streams[str(i)])
            duplicated = out.keys() & batch.keys()
            if duplicated:
                msg = f"Duplicated keys: {sorted(duplicated)}"
                raise KeyError(msg)
            out.update(batch)
        return out
