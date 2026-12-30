r"""Contain the tensor generator that adds a feature shape."""

from __future__ import annotations

__all__ = ["Shaped"]

from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Shaped(TensorGenerator):
    r"""Implement a tensor generator that appends a feature shape to the
    size requested.

    Args:
        generator: A tensor generator or its configuration.
        feature_size: The shape appended to ``size``.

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
        self._feature_size = (
            (feature_size,) if isinstance(feature_size, int) else tuple(feature_size)
        )

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        return self._generator.generate((*size, *self._feature_size), rng=rng)
