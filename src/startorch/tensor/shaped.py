r"""Contain the tensor generator that adds a feature shape."""

from __future__ import annotations

import numbers

__all__ = ["Shaped"]

from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Shaped(TensorGenerator):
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
        generator: TensorGenerator | dict | float,
        feature_size: Size | list[int] | int = (),
    ) -> None:
        super().__init__()
        self._generator = TensorGenerator.resolve(generator)
        self._feature_size = validate_size(
            (feature_size,) if isinstance(feature_size, numbers.Integral) else feature_size,
            name="feature_size",
        )

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        return self._generator.generate((*size, *self._feature_size), rng=rng)
