r"""Contain the generator of sequences sorted over time."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Sort"]

from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator
from startorch.utils.validation import validate_sequence_size

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Sort(TensorGenerator):
    r"""Implement a sequence generator that sorts over time the values of
    a generator.

    Args:
        generator: A tensor generator or its configuration.
        descending: If ``True``, the values are sorted in descending
            order.

    Raises:
        TypeError: if ``descending`` is not a ``bool``.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Sort
    >>> from startorch.tensor import Uniform
    >>> generator = Sort(Uniform())
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(self, generator: TensorGenerator | dict | float, descending: bool = False) -> None:
        super().__init__()
        self._generator = TensorGenerator.resolve(generator)
        validate_isinstance(descending, bool, name="descending")
        self._descending = descending

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        validate_sequence_size(size)
        values = self._generator.generate(size, rng=rng)
        return values.sort(dim=1, descending=self._descending).values
