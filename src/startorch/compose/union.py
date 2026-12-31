r"""Contain the generator that merges the keys of several generators."""

from __future__ import annotations

from coola.validation import validate_not_empty

__all__ = ["Union"]

from typing import TYPE_CHECKING

from startorch.core.field import as_fields
from startorch.core.generator import Generator, generate_batch

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Union(Generator):
    r"""Implement a generator of batches that merges the examples of several
    generators.

    Args:
        generators: The generators of batches or their configurations.

    Raises:
        TypeError: if a generator is not a generator of batches.
        ValueError: if there is no generator.
        KeyError: if two generators create the same key.

    Example usage:

    ```pycon

    >>> from startorch.compose import Union
    >>> from startorch.compose import Graph
    >>> generator = Union([Graph({"a": 1.0}), Graph({"b": 2.0})])
    >>> generator.generate((2,))
    {'a': tensor([1., 1.]), 'b': tensor([2., 2.])}

    ```
    """

    def __init__(self, generators: Sequence[Generator | dict]) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        self._generators = tuple(Generator.resolve_batch(generator) for generator in generators)
        keys: tuple[str, ...] = ()
        for generator in self._generators:
            duplicated = sorted(set(keys).intersection(generator.keys or ()))
            if duplicated:
                msg = f"Duplicated keys: {duplicated}"
                raise KeyError(msg)
            keys += generator.keys or ()
        self.spec = {
            key: field
            for generator in self._generators
            for key, field in as_fields(generator.spec).items()
        }

    def _generate(
        self,
        size: Size,
        *,
        stream: Stream,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for i, generator in enumerate(self._generators):
            batch = generate_batch(generator, size, rng=stream.child(str(i)), device=device)
            out.update(batch)
        return out
