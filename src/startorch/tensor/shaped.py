r"""Contain the tensor generator that adds a feature shape."""

from __future__ import annotations

import numbers

__all__ = ["Shaped"]

from dataclasses import replace
from typing import TYPE_CHECKING

from startorch.core.field import as_field
from startorch.core.generator import Generator, generate_tensor
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Shaped(Generator):
    r"""Implement a tensor generator that appends a feature shape to the
    size requested.

    Args:
        generator: A tensor generator or its configuration.
        feature_size: The shape appended to ``size``, or an integer
            for one dimension.

    Raises:
        TypeError: if ``feature_size`` has a dimension that is not an
            integer.
        ValueError: if ``feature_size`` has a negative dimension.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Shaped, Uniform
    >>> generator = Shaped(Uniform(), feature_size=3)
    >>> generator.generate((2, 6)).shape
    torch.Size([2, 6, 3])

    ```
    """

    def __init__(
        self,
        generator: Generator | dict | float,
        feature_size: Size | int,
    ) -> None:
        super().__init__()
        self._generator = Generator.resolve_tensor(generator)
        self._feature_size = validate_size(
            (feature_size,) if isinstance(feature_size, numbers.Integral) else feature_size,
            name="feature_size",
        )
        child = as_field(self._generator.spec)
        shape = None if child.shape is None else (*self._feature_size, *child.shape)
        self.spec = replace(child, shape=shape)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        return generate_tensor(
            self._generator, (*size, *self._feature_size), rng=stream, device=device
        )
