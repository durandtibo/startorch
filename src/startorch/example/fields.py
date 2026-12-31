r"""Contain the example generator that generates one tensor per key."""

from __future__ import annotations

from coola.validation import validate_isinstance, validate_not_empty

__all__ = ["Fields"]

from collections.abc import Mapping
from typing import TYPE_CHECKING

from startorch.core.generator import Generator, generate_tensor
from startorch.core.rng import split

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Fields(Generator):
    r"""Implement an example generator that generates each value with a
    tensor generator.

    Args:
        generators: The tensor generators, or their configurations, for
            each key. Each one is called with ``size``: use
            ``startorch.tensor.Shaped`` to add feature dimensions.

    Raises:
        TypeError: if ``generators`` is not a mapping.
        ValueError: if there is no generator.

    Example usage:

    ```pycon

    >>> from startorch.example import Fields
    >>> from startorch.tensor import Shaped, Uniform
    >>> generator = Fields({"value": Shaped(Uniform(), 3), "time": Uniform()})
    >>> batch = generator.generate((4, 6))
    >>> {key: value.shape for key, value in batch.items()}
    {'value': torch.Size([4, 6, 3]), 'time': torch.Size([4, 6])}

    ```
    """

    def __init__(self, generators: Mapping[str, Generator | dict | float]) -> None:
        super().__init__()
        validate_isinstance(generators, Mapping, name="generators")
        validate_not_empty(generators, name="generators")
        self._generators = {
            key: Generator.resolve_tensor(generator) for key, generator in generators.items()
        }
        self.keys = tuple(self._generators)

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        streams = split(rng, list(self._generators))
        return {
            key: generate_tensor(generator, size, rng=streams[key])
            for key, generator in self._generators.items()
        }
