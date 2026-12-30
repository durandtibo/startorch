r"""Contain the example generator that generates one tensor per key."""

from __future__ import annotations

__all__ = ["Fields"]

from collections.abc import Mapping
from typing import TYPE_CHECKING

from startorch.example.base import ExampleGenerator
from startorch.tensor.base import TensorGenerator

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.utils.typing import Size


class Fields(ExampleGenerator):
    r"""Implement an example generator that generates each value with a
    tensor generator.

    Args:
        generators: The tensor generators, or their configurations, for
            each key.
        feature_size: The trailing dimensions of the values: a shape
            shared by all the keys, or a mapping key -> shape (the keys
            that are not in it have no feature dimension).

    Example usage:

    ```pycon

    >>> from startorch.example import Fields
    >>> from startorch.tensor import Uniform
    >>> generator = Fields({"value": Uniform(), "time": Uniform()}, feature_size={"value": (3,)})
    >>> batch = generator.generate((4, 6))
    >>> {key: value.shape for key, value in batch.items()}
    {'value': torch.Size([4, 6, 3]), 'time': torch.Size([4, 6])}

    ```
    """

    def __init__(
        self,
        generators: Mapping[str, TensorGenerator | dict | float],
        feature_size: Sequence[int] | Mapping[str, Sequence[int]] = (),
    ) -> None:
        super().__init__()
        self._generators = {
            key: TensorGenerator.resolve(generator) for key, generator in generators.items()
        }
        self._feature_size = feature_size

    def generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        sizes = self._feature_size
        out = {}
        for key, generator in self._generators.items():
            feature = sizes.get(key, ()) if isinstance(sizes, Mapping) else sizes
            out[key] = generator.generate((*size, *feature), rng=rng)
        return out
