r"""Contain the example generator that generates one tensor per key."""

from __future__ import annotations

import copy
import numbers

from coola.utils.selection import sort_items
from coola.validation import validate_not_empty

__all__ = ["Fields"]

from collections.abc import Mapping
from typing import TYPE_CHECKING

from startorch.example.base import ExampleGenerator
from startorch.tensor.base import TensorGenerator
from startorch.utils.validation import validate_size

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
            that are not in it have no feature dimension). A shape can
            be an integer.

    Raises:
        TypeError: if a shape of ``feature_size`` has a dimension that
            is not an integer.
        ValueError: if there is no generator, if a key of
            ``feature_size`` is not a key of ``generators``, or if a
            shape has a negative dimension.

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
        feature_size: int | Sequence[int] | Mapping[str, int | Sequence[int]] = (),
    ) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        self._generators = {
            key: TensorGenerator.resolve(generator) for key, generator in generators.items()
        }
        _validate_feature_size(feature_size, self._generators)
        self._feature_size = copy.deepcopy(feature_size)

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        sizes = self._feature_size
        out = {}
        for key, generator in self._generators.items():
            feature = sizes.get(key, ()) if isinstance(sizes, Mapping) else sizes
            out[key] = generator.generate((*size, *_to_shape(feature)), rng=rng)
        return out


def _validate_feature_size(feature_size: object, generators: Mapping[str, object]) -> None:
    r"""Check that the keys of a feature size are keys of the generators.

    Args:
        feature_size: The feature size, or a mapping key -> shape.
        generators: The generators, by key.

    Raises:
        TypeError: if a shape has a dimension that is not an integer.
        ValueError: if a key of ``feature_size`` is not a key of
            ``generators``, or if a shape has a negative dimension.
    """
    if not isinstance(feature_size, Mapping):
        _to_shape(feature_size)
        return
    unknown = feature_size.keys() - generators.keys()
    if unknown:
        msg = f"Unknown keys in feature_size: {sort_items(unknown)}"
        raise ValueError(msg)
    for feature in feature_size.values():
        _to_shape(feature)


def _to_shape(feature_size: object) -> tuple[int, ...]:
    r"""Convert the feature size of one key to a shape.

    Args:
        feature_size: A shape, or an integer for one dimension.

    Returns:
        The shape.

    Raises:
        TypeError: if a dimension is not an integer.
        ValueError: if a dimension is negative.
    """
    if isinstance(feature_size, numbers.Integral):
        feature_size = (feature_size,)
    return validate_size(feature_size, name="feature_size")
