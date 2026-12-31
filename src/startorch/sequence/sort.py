r"""Contain the generator of sequences sorted over time."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Sort"]

from dataclasses import replace
from typing import TYPE_CHECKING

from startorch.core.field import as_field
from startorch.core.generator import Generator, generate_tensor

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Sort(Generator):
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

    min_ndim = 2

    def __init__(self, generator: Generator | dict | float, *, descending: bool = False) -> None:
        super().__init__()
        self._generator = Generator.resolve_tensor(generator)
        self.spec = replace(as_field(self._generator.spec), time=True)
        validate_isinstance(descending, bool, name="descending")
        self._descending = descending

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        values = generate_tensor(self._generator, size, rng=stream, device=device)
        return values.sort(dim=1, descending=self._descending).values
