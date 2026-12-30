r"""Contain the generator of sequences that are constant over time."""

from __future__ import annotations

__all__ = ["Constant"]

from typing import TYPE_CHECKING

from startorch.tensor.base import TensorGenerator
from startorch.utils.validation import validate_sequence_size

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Constant(TensorGenerator):
    r"""Implement a sequence generator whose values do not change over
    time.

    Args:
        generator: A tensor generator, or its configuration, that
            creates the value of each sequence. It is called with the
            size ``(batch_size, 1, *)``.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Constant
    >>> from startorch.tensor import Uniform
    >>> generator = Constant(Uniform())
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(self, generator: TensorGenerator | dict | float) -> None:
        super().__init__()
        self._generator = TensorGenerator.resolve(generator)

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        validate_sequence_size(size)
        values = self._generator.generate((size[0], 1, *size[2:]), rng=rng)
        return values.expand(size).clone()
